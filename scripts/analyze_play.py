"""Standalone per-frame play-time recorder for regrasp-failure analysis.

Loads a trained rl_games checkpoint and rolls out the PLAY environment (full real
gravity, early-termination DISABLED -> every env runs the whole reference trajectory
synchronously). Records per-frame, per-env diagnostic tensors and dumps them to an
.npz for offline analysis. Does NOT modify any provided environment code.
"""

import argparse
import os
import os.path as osp
import sys

rl_games_path = osp.join(osp.dirname(__file__), "rl_games")
script_path = osp.dirname(rl_games_path)
project_root = osp.dirname(script_path)
data_path = osp.join(project_root, "data")
if data_path not in sys.path:
    sys.path.append(data_path)

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Per-frame play recorder for regrasp analysis.")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--task", type=str, default="Gr_shadow_play")
parser.add_argument("--agent", type=str, default="rl_games_cfg_entry_point")
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--num_frames", type=int, default=660)
parser.add_argument("--out", type=str, default="logs/analysis/play_metrics.npz")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math
import numpy as np
import torch
import gymnasium as gym

from rl_games.common import env_configurations, vecenv
from rl_games.common.player import BasePlayer
from rl_games.torch_runner import Runner

from isaaclab.envs import DirectRLEnvCfg, DirectMARLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rl_games import RlGamesGpuEnv, RlGamesVecEnvWrapper

from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import gr.tasks  # noqa: F401

from isaaclab.utils.math import quat_conjugate, quat_mul


def geodesic_deg(q, qref):
    dot = (q * qref).sum(dim=-1).abs().clamp(max=1.0)
    return torch.rad2deg(2.0 * torch.acos(dot))


def palm_normal(kpts):
    # kpts: (N, 21, 3) in MANO order (0=wrist, 5=index_mcp, 17=pinky_mcp).
    # Palm plane normal = (index_mcp - wrist) x (pinky_mcp - wrist).
    wrist = kpts[:, 0]
    idx_mcp = kpts[:, 5]
    pinky_mcp = kpts[:, 17]
    n = torch.cross(idx_mcp - wrist, pinky_mcp - wrist, dim=-1)
    return torch.nn.functional.normalize(n, dim=-1, eps=1e-8)


def palm_forward(kpts):
    # Wrist -> middle_mcp (kpt 9): in-plane "finger pointing" direction.
    return torch.nn.functional.normalize(kpts[:, 9] - kpts[:, 0], dim=-1, eps=1e-8)


def angle_between_deg(a, b):
    dot = (a * b).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(dot))


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg, agent_cfg: dict):
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    agent_cfg["params"]["seed"] = args_cli.seed
    env_cfg.seed = args_cli.seed

    log_root_path = os.path.abspath(os.path.join("logs", "rl_games", agent_cfg["params"]["config"]["name"]))
    if args_cli.checkpoint is None:
        run_dir = agent_cfg["params"]["config"].get("full_experiment_name", ".*")
        resume_path = get_checkpoint_path(log_root_path, run_dir, ".*", other_dirs=["nn"])
    else:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    print(f"[INFO] checkpoint: {resume_path}")

    rl_device = agent_cfg["params"]["config"]["device"]
    clip_obs = agent_cfg["params"]["env"].get("clip_observations", math.inf)
    clip_actions = agent_cfg["params"]["env"].get("clip_actions", math.inf)
    obs_groups = agent_cfg["params"]["env"].get("obs_groups")
    concate_obs_groups = agent_cfg["params"]["env"].get("concate_obs_groups", True)

    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = RlGamesVecEnvWrapper(env, rl_device, clip_obs, clip_actions, obs_groups, concate_obs_groups)
    vecenv.register(
        "IsaacRlgWrapper", lambda config_name, num_actors, **kwargs: RlGamesGpuEnv(config_name, num_actors, **kwargs)
    )
    env_configurations.register("rlgpu", {"vecenv_type": "IsaacRlgWrapper", "env_creator": lambda **kwargs: env})

    agent_cfg["params"]["load_checkpoint"] = True
    agent_cfg["params"]["load_path"] = resume_path
    agent_cfg["params"]["config"]["num_actors"] = env.unwrapped.num_envs
    agent_cfg["params"]["network"]["max_episode_length"] = int(env.unwrapped.episode_length)
    runner = Runner()
    runner.load(agent_cfg)
    agent: BasePlayer = runner.create_player()
    agent.restore(resume_path)
    agent.reset()

    genv = env.unwrapped  # GrEnv
    obs = env.reset()
    if isinstance(obs, dict):
        obs = obs["obs"]
    _ = agent.get_batch_size(obs, 1)
    if agent.is_rnn:
        agent.init_rnn()

    N = genv.num_envs
    T = args_cli.num_frames
    rec = {
        "frame": np.zeros((T, N), dtype=np.int32),
        "obj_pos_err": np.zeros((T, N), dtype=np.float32),
        "obj_rot_err_deg": np.zeros((T, N), dtype=np.float32),
        "obj_height": np.zeros((T, N), dtype=np.float32),
        "obj_height_ref": np.zeros((T, N), dtype=np.float32),
        "hand_kpt_err": np.zeros((T, N), dtype=np.float32),
        "per_kpt_err": np.zeros((T, N, 21), dtype=np.float32),     # per-keypoint position error
        "palm_normal_deg": np.zeros((T, N), dtype=np.float32),     # palm-normal angle (flip ~180)
        "palm_forward_deg": np.zeros((T, N), dtype=np.float32),    # wrist->middle_mcp direction angle
        "ft_desired_err": np.zeros((T, N, 5), dtype=np.float32),  # per-finger fingertip->desired
        "contact_force": np.zeros((T, N, 5), dtype=np.float32),   # measured normal force
        "contact_ref": np.zeros((T, N, 5), dtype=np.float32),     # reference contact label
        "hand_far": np.zeros((T, N), dtype=np.float32),
        "obj_far": np.zeros((T, N), dtype=np.float32),
    }
    diagnostic_keys = [
        "rel_anchor_err",
        "rel_hand_obj_mse",
        "rel_palm_err",
        "rel_tip_err",
        "contact_loc_quality",
        "ref_contact_count",
        "actual_contact_count",
        "contact_match_count",
        "contact_precision",
        "contact_recall",
        "ref_motion_gate",
        "nonref_contact_count",
        "nonref_contact_frac",
        "palm_reward_phase_weight",
        "palm_normal_quality",
        "palm_forward_quality",
        "palm_normal_quality_raw",
        "palm_forward_quality_raw",
        "palm_normal_obj_deg",
        "palm_forward_obj_deg",
        "palm_normal_obj_err",
        "palm_forward_obj_err",
        "flip_hinge",
        "flip_gate",
    ]
    for key in diagnostic_keys:
        rec[key] = np.zeros((T, N), dtype=np.float32)

    for t in range(T):
        with torch.inference_mode():
            obs_t = agent.obs_to_torch(obs)
            actions = agent.get_action(obs_t, is_deterministic=agent.is_deterministic)
            obs, _, dones, _ = env.step(actions)
            if isinstance(obs, dict):
                obs = obs["obs"]

            rec["frame"][t] = genv.episode_length_buf.cpu().numpy()
            rec["obj_pos_err"][t] = (genv.obj_pos - genv.obj_pos_ref).norm(dim=-1).cpu().numpy()
            rec["obj_rot_err_deg"][t] = geodesic_deg(genv.obj_rot, genv.obj_rot_ref).cpu().numpy()
            rec["obj_height"][t] = genv.obj_pos[:, 2].cpu().numpy()
            rec["obj_height_ref"][t] = genv.obj_pos_ref[:, 2].cpu().numpy()
            rec["hand_kpt_err"][t] = (genv.hand_kpts_pos - genv.mano_kpts_pos_ref).norm(dim=-1).mean(dim=-1).cpu().numpy()
            rec["per_kpt_err"][t] = (genv.hand_kpts_pos - genv.mano_kpts_pos_ref).norm(dim=-1).cpu().numpy()
            n_act = palm_normal(genv.hand_kpts_pos)
            n_ref = palm_normal(genv.mano_kpts_pos_ref)
            f_act = palm_forward(genv.hand_kpts_pos)
            f_ref = palm_forward(genv.mano_kpts_pos_ref)
            rec["palm_normal_deg"][t] = angle_between_deg(n_act, n_ref).cpu().numpy()
            rec["palm_forward_deg"][t] = angle_between_deg(f_act, f_ref).cpu().numpy()
            rec["ft_desired_err"][t] = (genv.fingertip_pos - genv.fingertip_desired).norm(dim=-1).cpu().numpy()
            rec["contact_force"][t] = genv.fingertip_contact_forces_buf[:, 0].cpu().numpy()
            rec["contact_ref"][t] = genv.contact_ref.cpu().numpy()
            rec["hand_far"][t] = genv.hand_far_apart.float().cpu().numpy()
            rec["obj_far"][t] = genv.obj_far_apart.float().cpu().numpy()
            diag = genv._compute_diagnostic_metrics()
            for key in diagnostic_keys:
                rec[key][t] = diag[f"metric/{key}"].cpu().numpy()

    os.makedirs(osp.dirname(args_cli.out), exist_ok=True)
    np.savez_compressed(args_cli.out, **rec)
    print(f"[INFO] saved {args_cli.out}  shape T={T} N={N}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
