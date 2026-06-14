# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path
from gr.asset.shadow_hand import SHADOW_HAND_CFG
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg, ViewerCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[6]

# # Main sequence
# SEQ_PATH = str(PROJECT_ROOT / "data" / "HOCAP" / "sequence1" / "sequence1.pt")
# OBJ_PATH = str(PROJECT_ROOT / "data" / "HOCAP" / "object" / "sequence1.usd")
# END_FRAME = 250

# Optional sequence
SEQ_PATH = str(PROJECT_ROOT / "data" / "HOCAP" / "sequence2" / "sequence2.pt")
OBJ_PATH = str(PROJECT_ROOT / "data" / "HOCAP" / "object" / "sequence2.usd")
END_FRAME = 660

# # Optional sequene
# SEQ_PATH = str(PROJECT_ROOT / "data" / "HOCAP" / "sequence3" / "sequence3.pt")
# OBJ_PATH = str(PROJECT_ROOT / "data" / "HOCAP" / "object" / "sequence3.usd")
# END_FRAME = 510


@configclass
class GrEnvCfg(DirectRLEnvCfg):
    play = False
    asymmetric_obs = False
    
    # Observation layout built in compute_full_observations():
    #   hand_kpts(21*3=63) + hand_pos(3) + hand_rot(4) + dof_pos(18) + dof_vel(18)
    #   + contact(5) + obj_pos(3) + obj_rot(4)
    #   + mano_kpts_ref(63) + obj_pos_ref(3) + obj_rot_ref(4)
    #   + delta_hand_kpts(63) + delta_obj_pos(3) + delta_obj_quat(4) + phase(1)
    observation_space = 259

    # env
    decimation = 4
    obs_type = "full"

    table_upper_z = 0.4
    table_pos_z = -0.1

    hand_mount = 'robot0_hand_mount'
    root_body = 'robot0_palm'


    body_to_kpts_except_fingertips = [0, 5, 20, 22 , 1, 11, 16, 2, 12, 17, 3, 13, 18, 9, 19, 21]
    MANO_kpts = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
    MANO_kpts_except_fingertips = [0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
    MANO_fingertips = [4, 8, 12, 16, 20]
    MANO_rigids = [0, 5, 9, 13]

    seq_ref_path = SEQ_PATH
    obj_path = OBJ_PATH
    start_frame = 0
    end_frame = END_FRAME
    
    action_fps = 30
    episode_length = max(1, end_frame - start_frame)
    num_frame_chunk = episode_length
    episode_length_s = (((num_frame_chunk)*10)//action_fps)/10.0
    warm_up_epochs = 0


    # PD controller gains
    K_pos = 4000
    K_rot = 160

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / (action_fps * decimation),
        render_interval=decimation,
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        physx=PhysxCfg(
            bounce_threshold_velocity=0.2,
            gpu_max_rigid_patch_count=5 * 2**17,
            gpu_total_aggregate_pairs_capacity=2 ** 22,
        ),
    )

    # robot
    robot_cfg: ArticulationCfg = SHADOW_HAND_CFG.replace(
        prim_path="/World/envs/env_.*/Robot"
    )
    
    # camera
    viewer: ViewerCfg = ViewerCfg(
        eye=(3.0, 3.0, 2.0),
        lookat=(1.0, 1.0, 0.2),
    )

    num_revolving_joints = 22
    actuated_joint_names = [
        "robot0_FFJ3",
        "robot0_FFJ2",
        "robot0_FFJ1",
        "robot0_MFJ3",
        "robot0_MFJ2",
        "robot0_MFJ1",
        "robot0_RFJ3",
        "robot0_RFJ2",
        "robot0_RFJ1",
        "robot0_LFJ4",
        "robot0_LFJ3",
        "robot0_LFJ2",
        "robot0_LFJ1",
        "robot0_THJ4",
        "robot0_THJ3",
        "robot0_THJ2",
        "robot0_THJ1",
        "robot0_THJ0",
    ]
    fingertip_body_names = [
        "robot0_thdistal",
        "robot0_ffdistal",
        "robot0_mfdistal",
        "robot0_rfdistal",
        "robot0_lfdistal",
    ]

    end_joint_names = [
        "robot0_FFJ3",
        "robot0_MFJ3",
        "robot0_RFJ3",
        "robot0_LFJ3",
        "robot0_THJ3",
    ]
    
    num_dof = len(actuated_joint_names)
    action_space = 9 + num_dof # trans + rotation + joint
    state_space = 0
    
    object_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        spawn=sim_utils.UsdFileCfg(
            usd_path=obj_path,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.8, 0.0)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.0),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )

    # Scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=2048, env_spacing=2.5, replicate_physics=True, clone_in_fabric=False
    )
    
    goal_marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/goal_markers",
        markers={
            "goal": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Shapes/sphere.usd",
                scale=(0.03, 0.03, 0.03),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 0.0, 0.0),
                ),
            )
        }
    )

    debug_marker_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/debug_markers",
        markers={
            "debug": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Shapes/sphere.usd",
                scale=(0.03, 0.03, 0.03),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.0, 1.0, 0.0),
                ),
            )
        }
    )

    table_cfg: RigidObjectCfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/table",
        spawn=sim_utils.CuboidCfg(
            size=(1.5, 1.5, 2*(table_upper_z-table_pos_z)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True,
                disable_gravity=True,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True,
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.5, 0.5, 0.5)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, table_pos_z)),
    )

    action_dt = 1 / action_fps
    
    action_penalty_scale = -0.004
    dof_penalty_scale = -0.001

    # ---- Reward weights (identical across all sequences) ----
    w_hand = 1.0
    w_obj_pos = 1.0
    w_obj_rot = 1.0
    w_contact = 0.5
    # exp-kernel sharpness (applied to squared error)
    k_hand = 50.0
    k_obj_pos = 80.0
    k_obj_rot = 5.0
    k_contact = 50.0

    # ---- Contact-graph (force-based) grasp reward (identical across all sequences) ----
    # Rewards matching the reference per-finger contact pattern using the REAL measured normal
    # contact force, which is exactly zero in the air -> cannot be satisfied by mimicking the
    # lifted hand pose without physically grasping (PhysHOI-style contact-graph reward).
    w_cg = 0.5
    k_cg = 3.0
    # Dense hand-object topology shaping. The dataset has no measured contact labels, so reference
    # contact is treated as a soft likelihood from fingertip/object proximity, not as hard truth.
    # This term rewards placing likely-contact fingertips at their reference object-frame offsets.
    w_topo_pos = 0.30
    k_topo_pos = 50.0
    # Small physical-contact bonus for likely reference-contact fingers. Keep this lower than the
    # dense topology term because force contact is sparse and the reference contact labels are proxy.
    w_contact_recall = 0.08
    # Flip penalty is disabled for this experiment. It caused contact avoidance / wrong-finger
    # support before the reference contact topology was stable.
    w_flip = 0.0
    # Delay this penalty until after the height-ET baseline has usually found a grasp. Turning it on
    # from scratch made contact avoidance a cheap way to keep flip_gate at zero.
    flip_start_steps = 20000
    flip_ramp_steps = 8000
    # Per-finger contact label is data-derived and object-size invariant:
    #   contact_ref[t, f] = 1 if (ref fingertip->object-center dist) < per-finger min over the
    #   trajectory + contact_margin. Same rule for every sequence.
    contact_margin = 0.03
    # Soft confidence width for the proxy reference contact likelihood:
    #   conf = exp(-((dist_to_center - per_finger_min_dist) / sigma)^2)
    contact_conf_sigma = 0.03
    # A fingertip is considered in actual contact when its measured normal force exceeds force_eps.
    force_eps = 0.01

    # ---- Gravity curriculum (object only) ----
    # Upward compensating force F = m*g*(1-beta), beta: 0 -> 1 over gravity_curriculum_steps.
    # At play time beta is forced to 1 (full real gravity, no compensation).
    gravity_g = 9.81
    gravity_curriculum_steps = 28000  # ~70% of total policy steps (max_epochs*horizon_length)

    # ---- Early-termination threshold curriculum (loose -> tight) ----
    et_curriculum_steps = 20000  # ~50% of total policy steps
    et_thr_hand_init = 0.30
    et_thr_hand_final = 0.12
    et_thr_obj_init = 0.30
    et_thr_obj_final = 0.12

    # ---- Height-drop early termination (identical across all sequences) ----
    # Terminate when the object stays well BELOW its reference height for a sustained window: this is
    # the failure state "the object was dropped / never lifted to the reference". It is robust to the
    # approach phase (object sits at the reference rest height -> gap ~0) and to the gravity curriculum
    # (compensation only cancels weight, it does NOT lift the object to the reference), so a non-grasp
    # always produces a height gap once the reference rises. The vertical gap is stricter than the
    # existing 3D-norm object threshold, which misses an initial few-cm drop. Curriculum tied to the
    # Use a faster and stricter schedule than gravity curriculum: the prior 0.15 -> 0.05 over
    # 28000 steps allowed non-lifting policies to survive until the late recovery phase.
    drop_curriculum_steps = 16000
    drop_margin_init = 0.12
    drop_margin_final = 0.035
    drop_sustain_steps = 8         # consecutive steps below the margin before terminating (~0.27 s)

    act_moving_average = 0.5
    global_moving_average = 0.2

    adaptive_uniform_ratio = 0.1
    adaptive_alpha = 0.001
    vel_obs_scale = 0.2

    def __post_init__(self):
        super().__post_init__()
        for finger in self.fingertip_body_names:
            setattr(
                self.scene,
                f'contact_sensor_{finger}',
                ContactSensorCfg(
                    prim_path=f'{{ENV_REGEX_NS}}/Robot/{finger}',
                    update_period=0.0,
                    history_length=6,
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                ),
            )
