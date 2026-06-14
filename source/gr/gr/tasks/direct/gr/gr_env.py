# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations
import numpy as np
import torch
import torch.nn.functional as F
from collections.abc import Sequence

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs import DirectRLEnv
from isaaclab.markers import VisualizationMarkers
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import axis_angle_from_quat, quat_conjugate, quat_from_angle_axis, quat_mul, quat_apply, saturate, matrix_from_quat, quat_from_matrix, euler_xyz_from_quat, quat_from_euler_xyz
from .gr_env_cfg import GrEnvCfg
from pxr import Usd, UsdPhysics
import omni.usd


class GrEnv(DirectRLEnv):
    cfg: GrEnvCfg

    def __init__(self, cfg: GrEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)

        self.inputs = torch.load(cfg.seq_ref_path, map_location="cpu")

        self.num_hand_dof = self.hand.num_joints

        self.num_kpts = len(self.cfg.MANO_kpts)
        self.termination = not self.cfg.play
        self.play = self.cfg.play
        self.time_out = torch.zeros((self.num_envs, ), device=self.device).bool()
        self.episode_length = self.cfg.episode_length

        # list of joints, hand_bodies, fingertip_bodies, root, rigid bodies
        self.actuated_dof_indices = list()
        self.root_body = list()
        self.hand_bodies = list()
        self.hand_body_names = list()
        self.fingertip_bodies = list()

        for joint_name in self.cfg.actuated_joint_names:
            self.actuated_dof_indices.append(self.hand.joint_names.index(joint_name))
        for i in range(len(self.hand.data.body_names)):
            if self.hand.data.body_names[i] != 'robot0_hand_mount':
                self.hand_body_names.append(self.hand.data.body_names[i])
                self.hand_bodies.append(i)
                if self.hand.data.body_names[i] == 'robot0_palm':
                    self.root_body.append(i)
        for body_name in self.cfg.fingertip_body_names:
            self.fingertip_bodies.append(self.hand_body_names.index(body_name))
        
        # num of joints, hand_bodies, fingertip_bodies, rigid bodies
        self.num_actuated_dof = len(self.actuated_dof_indices)
        self.num_hand_bodies = len(self.hand_bodies)
        self.num_fingertips = len(self.fingertip_bodies)
        
        # ref parameters
        self.hand_pos_ref = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_rot_ref = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_dof_ref = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)
        self.obj_pos_ref = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_rot_ref = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_rot_ref[:,0] = 1.0
        self.obj_rot_ref[:,0] = 1.0

        # object parameters
        self.obj_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_rot = torch.zeros((self.num_envs, 4), device=self.device)
        self.obj_linvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_angvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_pos_reset = torch.zeros((self.num_envs, 3), device=self.device)
        self.obj_rot_reset = torch.zeros((self.num_envs, 4), device=self.device)
        self.obj_rot_reset[:,0] = 1.0

        # hand parameters
        self.hand_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_rot = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_linvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_angvel = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_pos_reset = torch.zeros((self.num_envs, 3), device=self.device)
        self.hand_rot_reset = torch.zeros((self.num_envs, 4), device=self.device)
        self.hand_rot_reset[:,0] = 1.0
        self.hand_dof_pos_reset = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)
        self.hand_dof_pos = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)
        self.hand_dof_vel = torch.zeros((self.num_envs, self.num_hand_dof), device=self.device)

        self.hand_bodies_pos = torch.zeros((self.num_envs,self.num_hand_bodies,3), device=self.device)
        self.hand_bodies_rot = torch.zeros((self.num_envs,self.num_hand_bodies,4), device=self.device)
        self.hand_bodies_linvel = torch.zeros((self.num_envs,self.num_hand_bodies,3), device=self.device)
        self.hand_bodies_angvel = torch.zeros((self.num_envs,self.num_hand_bodies,3), device=self.device)

        self.hand_kpts_pos = torch.zeros((self.num_envs, self.num_kpts, 3), device=self.device)

        # fingertip parameters
        self.fingertip_pos = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_normal = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_normal[:, 1:, 1] = -1
        self.fingertip_normal[:, 0, 0] = -1
        self.fingertip_rot = torch.zeros((self.num_envs,self.num_fingertips,4), device=self.device)
        self.fingertip_linvel = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_angvel = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)

        # body to keypoints
        self.fingertip_offset = torch.zeros((self.num_envs,self.num_fingertips,3), device=self.device)
        self.fingertip_offset[:, 0, :] = torch.tensor([-0.0085, 0.0, 0.02], device=self.device)
        self.fingertip_offset[:, 1, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)
        self.fingertip_offset[:, 2, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)
        self.fingertip_offset[:, 3, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)
        self.fingertip_offset[:, 4, :] = torch.tensor([0.0, -0.006, 0.0175], device=self.device)

        # fingertip force
        self.fingertip_contact_forces = torch.zeros((self.num_envs, self.num_fingertips,3), device=self.device)
        self.fingertip_contact_forces_buf = torch.zeros((self.num_envs, 3, self.num_fingertips), device=self.device)

        # joint limits
        joint_pos_limits = self.hand.root_physx_view.get_dof_limits().to(self.device)
        self.hand_dof_lower_limits = joint_pos_limits[..., 0]
        self.hand_dof_upper_limits = joint_pos_limits[..., 1]

        # delta
        self.delta_obj_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.delta_fingertip_pos = torch.zeros((self.num_envs, self.num_fingertips), device=self.device)
        
        # delta_value
        self.delta_obj_pos_value = torch.zeros((self.num_envs, ), device=self.device)

        # frame idx
        self.start_frame_idx = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)
        self.sampled_frame_idx = torch.zeros(self.num_envs, dtype=torch.int, device=self.device)

        # buffers for dof actions
        self.prev_dof_actions = torch.zeros((self.num_envs, self.num_hand_dof), dtype=torch.float, device=self.device)
        self.cur_dof_actions = torch.zeros((self.num_envs, self.num_hand_dof), dtype=torch.float, device=self.device)
        # buffers for external force and torque
        self.prev_forces = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        self.prev_torques = torch.zeros((self.num_envs, 3), dtype=torch.float, device=self.device)
        # track goal resets
        self.hand_far_apart = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.obj_far_apart = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.early_terminate = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # consecutive steps the object has stayed below its reference height (height-drop ET)
        self.obj_drop_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.height_gap = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.drop_margin = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.obj_dropped = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)

        # markers
        self.goal_markers = VisualizationMarkers(self.cfg.goal_marker_cfg)
        self.debug_markers = VisualizationMarkers(self.cfg.debug_marker_cfg)
        
        # separate reward logging
        self.logs_dict = dict()

        # track successes
        self.successes = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.consecutive_successes = torch.zeros(1, dtype=torch.float, device=self.device)

        # curriculum: global policy-step counter (incremented once per env step in _get_dones)
        self._cur_step = 0
        # object-frame desired fingertip contact points (filled in _compute_intermediate_values)
        self.fingertip_desired = torch.zeros((self.num_envs, self.num_fingertips, 3), device=self.device)
        # per-frame reference contact label per fingertip (filled in _collect_target)
        self.contact_ref = torch.zeros((self.num_envs, self.num_fingertips), device=self.device)
        self.ref_motion_gate = torch.zeros(self.num_envs, device=self.device)
        self.rel_anchor_ids = torch.tensor([0, 5, 9, 13, 17, 4, 8, 12, 16, 20], device=self.device)
        self.rel_palm_ids = torch.tensor([0, 5, 9, 13, 17], device=self.device)

        # global action
        self.is_global = True
        
        self._setup_data()

        # ---- Contact-graph reference labels (data-derived, object-size invariant) ----
        # Distance of each reference fingertip to the object center over the whole trajectory.
        ref_ft_center_dist = self.obj_fingertip_pos_seq_offset.norm(dim=-1)  # (seq_len, num_fingertips)
        # Per-finger closest approach over the trajectory acts as a surface-distance proxy, so the
        # contact threshold adapts to object size automatically (same rule for every sequence).
        ref_ft_min_dist = ref_ft_center_dist.min(dim=0).values  # (num_fingertips,)
        self.contact_ref_seq = (
            ref_ft_center_dist < (ref_ft_min_dist + self.cfg.contact_margin)
        ).float()  # (seq_len, num_fingertips)
        ref_obj_disp = (self.obj_pos_seq - self.obj_pos_seq[0:1]).norm(dim=-1)
        ref_rot_dot = (self.obj_rot_seq * self.obj_rot_seq[0:1]).sum(dim=-1).abs().clamp(max=1.0)
        ref_obj_rot_err = 2.0 * torch.acos(ref_rot_dot)
        self.ref_motion_gate_seq = (
            (ref_obj_disp > self.cfg.ref_motion_pos_thr)
            | (ref_obj_rot_err > np.deg2rad(self.cfg.ref_motion_rot_thr_deg))
        ).float()


    def _setup_data(self):
        # Provided code. Do not modify.
        obj_bottom_offset = self.inputs['obj_bottom_offset'].to(self.device)
        obj_reset_pos = torch.zeros((1,3), dtype=torch.float, device=self.device)
        obj_reset_pos[0][2] = self.cfg.table_upper_z + obj_bottom_offset - 0.001
        obj_trans = self.inputs['obj_trans'].to(self.device)
        obj_rot = self.inputs['obj_rot'].to(self.device)
        obj_rot = quat_from_matrix(obj_rot)
        to_center_pos = (- obj_trans[0:1] + obj_reset_pos)

        self.obj_rot_reset[:] = obj_rot[0]
        self.obj_rot_seq = obj_rot
        self.obj_pos_seq = obj_trans + to_center_pos
        self.obj_linvel_seq = self.inputs['obj_vel'].to(self.device)
        self.obj_angvel_seq = self.inputs['obj_angvel'].to(self.device)
        self.obj_linvel_value_seq = torch.norm(self.obj_linvel_seq, p=2, dim=-1)
        self.obj_angvel_value_seq = torch.norm(self.obj_angvel_seq, p=2, dim=-1)
        
        mano_kpts_pos_seq = self.inputs["mano_kpts"][:, self.cfg.MANO_kpts].to(self.device)
        self.mano_kpts_pos_seq = mano_kpts_pos_seq + to_center_pos.unsqueeze(1)
        self.fingertip_pos_seq = self.mano_kpts_pos_seq[:, self.cfg.MANO_fingertips]
        

        self.obj_kpts_pos_seq_offset =  self.mano_kpts_pos_seq - self.obj_pos_seq.unsqueeze(1)
        self.obj_fingertip_pos_seq_offset = self.obj_kpts_pos_seq_offset[:, self.cfg.MANO_fingertips]

        # Use fingertip contact patches as MANO fingertip keypoints.
        seq_len = self.obj_pos_seq.shape[0]

        self.hand_dof_seq = torch.zeros((seq_len, self.num_hand_dof), device=self.device)
        self.hand_dof_pos_reset[:] = self.hand_dof_seq[0]
        self.hand_rot_reset[:] = self.inputs['R_init'].to(self.device)
        self.hand_pos_reset[:] = (self.inputs['t_init']).to(self.device) + to_center_pos[0]
        # Lift the hand slightly to avoid initial floor contact.
        self.hand_pos_reset[:,2] = self.hand_pos_reset[:,2] + 0.01
    

    def _setup_scene(self):
        # Provided code. Do not modify.

        # add hand, object
        self.hand = Articulation(self.cfg.robot_cfg)
        self.object = RigidObject(self.cfg.object_cfg)
        self.table = RigidObject(self.cfg.table_cfg)

        # add ground plane
        spawn_ground_plane(prim_path="/World/ground", cfg=GroundPlaneCfg())

        # add articulation to scene
        self.scene.articulations["robot"] = self.hand
        self.scene.rigid_objects["object"] = self.object
        self.scene.rigid_objects["table"] = self.table
        
        self.contact_sensors = [
            self.scene.sensors[f"contact_sensor_{body}"]
            for body in self.cfg.fingertip_body_names
        ]

        # add lights
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

        # collision group
        stage = omni.usd.get_context().get_stage()
        collisionGroupPaths = [
            "/World/collisionGroup0",
            "/World/collisionGroup1",
            "/World/collisionGroup2",
        ]
        collisionGroupIncludesRel = [None] * 3
        collisionGroupFilteredRels = [None] * 3

        for i in range(3):
            collisionGroup = UsdPhysics.CollisionGroup.Define(stage, collisionGroupPaths[i])
            collisionGroupPrim = collisionGroup.GetPrim()
            collectionAPI = Usd.CollectionAPI.Apply(
                collisionGroupPrim,
                UsdPhysics.Tokens.colliders
            )
            collisionGroupIncludesRel[i] = collectionAPI.CreateIncludesRel()
            collisionGroupFilteredRels[i] = collisionGroup.CreateFilteredGroupsRel()
        
        for i in range(self.num_envs):
            collisionGroupIncludesRel[0].AddTarget(f"/World/envs/env_{i}/Robot")
            collisionGroupIncludesRel[1].AddTarget(f"/World/envs/env_{i}/Object")
            collisionGroupIncludesRel[2].AddTarget(f"/World/envs/env_{i}/table")

        collisionGroupFilteredRels[1].AddTarget(collisionGroupPaths[1])
        collisionGroupFilteredRels[2].AddTarget(collisionGroupPaths[2])


    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        # Provided code. Do not modify.
        self.actions = actions.clone()


    def _apply_action(self) -> None:
        # Provided code. Do not modify.
        pos_offset = self.actions[:, 0:3]
        rot_offset = self.actions[:, 3:9]
        finger_actions = self.actions[:, 9:]
        
        R_offset= rotation_6d_to_matrix(rot_offset)

        # Convert actions into forces and torques
        forces = pos_offset * self.cfg.action_dt * self.cfg.K_pos
        torques = matrix_to_axis_angle(R_offset) * self.cfg.action_dt * self.cfg.K_rot
        forces = (1.0 - self.cfg.global_moving_average) * self.prev_forces + self.cfg.global_moving_average * forces
        torques = (1.0 - self.cfg.global_moving_average) * self.prev_torques + self.cfg.global_moving_average * torques
        with torch.no_grad():
            self.prev_forces = forces.detach().clone()
            self.prev_torques = torques.detach().clone()
        full_forces = torch.zeros((self.num_envs, self.hand.num_bodies, 3), device=self.device)
        full_torques = torch.zeros((self.num_envs, self.hand.num_bodies, 3), device=self.device)

        # Apply forces and torques only on the root(palm)
        full_forces[:, self.root_body[0], :] = forces
        full_torques[:, self.root_body[0], :] = torques
        self.hand.set_external_force_and_torque(
            full_forces,
            full_torques,
            is_global=True,
        )

        
        # Scale DoF and Smooth finger actions
        self.cur_dof_actions[:, self.actuated_dof_indices] = scale(
            finger_actions,
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )
        
        self.cur_dof_actions[:, self.actuated_dof_indices] = (
            self.cfg.act_moving_average * self.cur_dof_actions[:, self.actuated_dof_indices]
            + (1.0 - self.cfg.act_moving_average) * self.prev_dof_actions[:, self.actuated_dof_indices]
        )
        
        self.cur_dof_actions[:, self.actuated_dof_indices] = saturate(
            self.cur_dof_actions[:, self.actuated_dof_indices],
            self.hand_dof_lower_limits[:, self.actuated_dof_indices],
            self.hand_dof_upper_limits[:, self.actuated_dof_indices],
        )
        
        self.prev_dof_actions[:, self.actuated_dof_indices] = self.cur_dof_actions[:, self.actuated_dof_indices]
        # Position control for fingers
        self.hand.set_joint_position_target(
            self.cur_dof_actions[:, self.actuated_dof_indices],
            joint_ids=self.actuated_dof_indices
        )


    def _get_observations(self) -> dict:
        # Provided code. Do not modify.
        obs = self.compute_full_observations()
        observations = {"policy": obs}
        return observations


    def _get_rewards(self) -> torch.Tensor:
        dof_vel = self.hand_dof_vel[:, self.actuated_dof_indices]
        (
            total_reward,
            logs_dict,
        ) = compute_rewards(
            self.hand_kpts_pos,
            self.mano_kpts_pos_ref,
            self.obj_pos,
            self.obj_pos_ref,
            self.obj_rot,
            self.obj_rot_ref,
            self.fingertip_pos,
            self.fingertip_desired,
            self.contact_ref,
            self.fingertip_contact_forces_buf[:, 0],
            self.actions,
            dof_vel,
            self.cfg.w_hand,
            self.cfg.w_obj_pos,
            self.cfg.w_obj_rot,
            self.cfg.w_contact,
            self.cfg.w_cg,
            self.cfg.k_hand,
            self.cfg.k_obj_pos,
            self.cfg.k_obj_rot,
            self.cfg.k_contact,
            self.cfg.k_cg,
            self.cfg.force_eps,
            self.cfg.action_penalty_scale,
            self.cfg.dof_penalty_scale,
        )

        diagnostic_metrics = self._compute_diagnostic_metrics()
        palm_normal_reward = self.cfg.w_palm_normal * diagnostic_metrics["metric/palm_normal_quality"]
        palm_forward_reward = self.cfg.w_palm_forward * diagnostic_metrics["metric/palm_forward_quality"]
        total_reward = torch.clamp_min(
            total_reward + palm_normal_reward + palm_forward_reward,
            0.0,
        )
        logs_dict["reward/palm_normal"] = palm_normal_reward
        logs_dict["reward/palm_forward"] = palm_forward_reward
        logs_dict["reward/total"] = total_reward

        logs_dict["metric/height_gap"] = self.height_gap
        logs_dict["metric/drop_margin"] = self.drop_margin
        logs_dict["metric/obj_drop_count"] = self.obj_drop_count.float()
        logs_dict["metric/obj_dropped"] = self.obj_dropped
        logs_dict.update(diagnostic_metrics)

        for key, value in logs_dict.items():
            if key not in self.logs_dict:
                self.logs_dict[key] = value.detach()
            else:
                self.logs_dict[key] += value.detach()

        if "log" not in self.extras:
            self.extras["log"] = dict()

        return total_reward


    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._compute_intermediate_values()
        self._cur_step += 1

        self.time_out = self.episode_length_buf >= self.max_episode_length - 1
        
        early_terminate = self.early_terminate if self.termination else torch.zeros_like(self.early_terminate, device=self.device)
        return early_terminate, self.time_out


    def _reset_idx(self, env_ids: Sequence[int] | None):
        if env_ids is None:
            env_ids = self.hand._ALL_INDICES
        # resets articulation and rigid body attributes
        super()._reset_idx(env_ids)
        # Reset object
        self._reset_object(env_ids)
        # Reset hand
        self._reset_hand(env_ids)

        for key, value in self.logs_dict.items():
            self.extras["log"][key] = value.mean()
        self.logs_dict = dict()
        
        self.successes[env_ids] = 0
        self.obj_drop_count[env_ids] = 0
        self._compute_intermediate_values()


    def _set_object_state(self, pos, rot, env_ids, vel=None):
        default_states = self.object.data.default_root_state[env_ids].clone()
        default_states[:, :3] = pos + self.scene.env_origins[env_ids]
        default_states[:, 3:7] = rot

        if vel is not None:
            default_states[:, 7:13] = vel
        
        self.object.write_root_state_to_sim(default_states, env_ids=env_ids)

        self.obj_pos[env_ids] = self.obj_pos_reset[env_ids]
        self.obj_rot[env_ids] = self.obj_rot_reset[env_ids]


    def _reset_object(self, env_ids):
        self.obj_pos_reset[env_ids] = self.obj_pos_seq[0]
        self.obj_rot_reset[env_ids] = self.obj_rot_seq[0]
        self._set_object_state(self.obj_pos_reset[env_ids], self.obj_rot_reset[env_ids], env_ids)


    def _set_hand_state(self, pos, rot, dof_pos, dof_vel, root_vel, dof_target, ext_force, ext_torque, env_ids):
        hand_default_state = self.hand.data.default_root_state.clone()
        hand_default_state[env_ids, 0:3] = pos + self.scene.env_origins[env_ids]
        hand_default_state[env_ids, 3:7] = rot
        hand_default_state[env_ids, 7:13] = root_vel

        self.hand.write_root_pose_to_sim(hand_default_state[env_ids, :7], env_ids=env_ids)
        self.hand.write_root_velocity_to_sim(hand_default_state[env_ids, 7:13], env_ids=env_ids)
        self.hand.write_joint_state_to_sim(dof_pos, dof_vel, env_ids=env_ids)
        self.hand.set_joint_position_target(dof_target[:, self.actuated_dof_indices], self.actuated_dof_indices, env_ids=env_ids)
        self.hand.set_external_force_and_torque(ext_force, ext_torque, env_ids=env_ids, is_global=self.is_global)

        self.prev_dof_actions[env_ids] = dof_target.clone()
        self.cur_dof_actions[env_ids] = dof_target.clone()
        self.prev_forces[env_ids] = ext_force[:, self.root_body[0], :].clone()
        self.prev_torques[env_ids] = ext_torque[:, self.root_body[0], :].clone()
        
        self.hand_pos[env_ids] = self.hand_pos_reset[env_ids]
        self.hand_rot[env_ids] = self.hand_rot_reset[env_ids]


    def _reset_hand(self, env_ids):
        self.hand_pos_reset[env_ids] = self.hand_pos_reset[env_ids]
        self.hand_rot_reset[env_ids] = self.hand_rot_reset[env_ids]

        dof_pos = self.hand_dof_pos_reset[env_ids]
        dof_vel = torch.zeros_like(self.hand.data.default_joint_vel[env_ids])
        root_vel = torch.zeros_like(self.hand.data.default_root_state[env_ids, 7:13])

        hand_global_force = torch.zeros((len(env_ids), self.hand.num_bodies, 3), device=self.device)
        hand_global_torque = torch.zeros((len(env_ids), self.hand.num_bodies, 3), device=self.device)

        self._set_hand_state(self.hand_pos_reset[env_ids], self.hand_rot_reset[env_ids], dof_pos, dof_vel, root_vel, dof_pos, hand_global_force, hand_global_torque, env_ids)


    def _collect_target(self):
        t = self.episode_length_buf
        self.t = t
        t_next = torch.clamp(t + 1, max=(self.max_episode_length-1))
        
        # current ref
        self.obj_pos_ref = self.obj_pos_seq[t]
        self.obj_rot_ref = self.obj_rot_seq[t]
        self.obj_linvel_ref = self.obj_linvel_seq[t]
        self.obj_angvel_ref = self.obj_angvel_seq[t]
        self.obj_linvel_value_ref = self.obj_linvel_value_seq[t]
        self.obj_angvel_value_ref = self.obj_angvel_value_seq[t]

        self.fingertip_pos_ref = self.fingertip_pos_seq[t]
        self.mano_kpts_pos_ref = self.mano_kpts_pos_seq[t]

        # reference per-finger contact label at the current frame
        self.contact_ref = self.contact_ref_seq[t]
        self.ref_motion_gate = self.ref_motion_gate_seq[t]

        # next ref
        self.obj_pos_next = self.obj_pos_seq[t_next]
        self.obj_rot_next = self.obj_rot_seq[t_next]
        self.obj_linvel_next = self.obj_linvel_seq[t_next]
        self.obj_angvel_next = self.obj_angvel_seq[t_next]
        self.obj_linvel_value_next = self.obj_linvel_value_seq[t_next]
        self.obj_angvel_value_next = self.obj_angvel_value_seq[t_next]

        self.hand_dof_next = self.hand_dof_seq[t_next]
        self.fingertip_pos_next = self.fingertip_pos_seq[t_next]
        self.mano_kpts_pos_next = self.mano_kpts_pos_seq[t_next]


    def _collect_state(self):
        # data for object
        object_state = self.object.data.root_state_w
        self.obj_pos = object_state[:,:3] - self.scene.env_origins
        self.obj_rot = object_state[:,3:7] 
        self.obj_linvel = object_state[:,7:10]
        self.obj_angvel = object_state[:,10:13]

        # data for hand
        hand_state = self.hand.data.root_state_w
        self.hand_pos = hand_state[:, :3] - self.scene.env_origins
        self.hand_rot = hand_state[:, 3:7]
        self.hand_linvel = hand_state[:,7:10]
        self.hand_angvel = hand_state[:,10:13]
        self.hand_dof_pos = self.hand.data.joint_pos
        self.hand_dof_vel = self.hand.data.joint_vel

        # data for handbodies
        body_state = self.hand.data.body_state_w[:, self.hand_bodies]
        hand_bodies_pos = body_state[:, :, :3]
        self.hand_bodies_pos = hand_bodies_pos - self.scene.env_origins.unsqueeze(1)
        self.hand_bodies_rot = body_state[:, :, 3:7]
        self.hand_bodies_linvel = body_state[:, :, 7:10]
        self.hand_bodies_angvel = body_state[:, :, 10:13]

        # data for fingertips
        fingertip_pos = self.hand_bodies_pos[:, self.fingertip_bodies]
        self.fingertip_rot = self.hand_bodies_rot[:, self.fingertip_bodies]
        self.fingertip_linvel = self.hand_bodies_linvel[:, self.fingertip_bodies]
        self.fingertip_angvel = self.hand_bodies_angvel[:, self.fingertip_bodies]

        # normal, axis
        self.normal = quat_apply(self.fingertip_rot, self.fingertip_normal)
        offset = quat_apply(self.fingertip_rot, self.fingertip_offset)
        # Use fingertip contact patches as MANO fingertip keypoints.
        self.hand_kpts_pos[:, self.cfg.MANO_kpts_except_fingertips] = self.hand_bodies_pos[:, self.cfg.body_to_kpts_except_fingertips]
        self.hand_kpts_pos[:, self.cfg.MANO_fingertips] = fingertip_pos + offset

        self.fingertip_pos = self.hand_kpts_pos[:, self.cfg.MANO_fingertips]
        
        # data for fingertip sensors
        for i in range(self.num_fingertips):
            force = self.contact_sensors[i].data.force_matrix_w
            self.fingertip_contact_forces[:, i] = force[:, 0, 0]
        self.fingertip_contact_forces_buf[:, 0] = torch.clamp_min((self.fingertip_contact_forces * (-self.normal)).sum(dim=-1), 0)



    def _compute_intermediate_values(self):
        self._collect_target()
        self._collect_state()

        # Desired fingertip contact points expressed in the ACTUAL object frame.
        # We rotate the reference fingertip offset (relative to the reference object) by the
        # relative rotation between the actual and reference object, then place it on the
        # actual object position. This tracks contact points on the real object surface and
        # avoids using the (imprecise) object center as the contact target.
        offset_ref = self.fingertip_pos_ref - self.obj_pos_ref.unsqueeze(1)
        R_rel = quat_mul(self.obj_rot, quat_conjugate(self.obj_rot_ref))
        R_rel_exp = R_rel.unsqueeze(1).expand(-1, self.num_fingertips, -1).reshape(-1, 4)
        offset_rot = quat_apply(R_rel_exp, offset_ref.reshape(-1, 3)).reshape(
            self.num_envs, self.num_fingertips, 3
        )
        self.fingertip_desired = self.obj_pos.unsqueeze(1) + offset_rot

        # Tracking errors reused for early termination.
        hand_err = (self.hand_kpts_pos - self.mano_kpts_pos_ref).norm(dim=-1).mean(dim=-1)
        obj_err = (self.obj_pos - self.obj_pos_ref).norm(dim=-1)

        # Early-termination threshold curriculum (loose -> tight).
        progress_et = min(self._cur_step / self.cfg.et_curriculum_steps, 1.0)
        thr_hand = self.cfg.et_thr_hand_init + progress_et * (
            self.cfg.et_thr_hand_final - self.cfg.et_thr_hand_init
        )
        thr_obj = self.cfg.et_thr_obj_init + progress_et * (
            self.cfg.et_thr_obj_final - self.cfg.et_thr_obj_init
        )
        self.hand_far_apart = hand_err > thr_hand
        self.obj_far_apart = obj_err > thr_obj
        self.early_terminate = self.hand_far_apart | self.obj_far_apart

        # Height-drop early termination (curriculum: lenient -> strict, tied to gravity schedule).
        # The object is "dropped/never lifted" when it stays below its reference height by more than
        # the (shrinking) margin for a sustained window. obj_pos_ref[:, 2] carries the per-frame
        # reference lift, so this auto-adapts to each sequence's lift timing (no per-sequence value).
        height_gap = self.obj_pos_ref[:, 2] - self.obj_pos[:, 2]
        progress_drop = min(self._cur_step / self.cfg.drop_curriculum_steps, 1.0)
        drop_margin = self.cfg.drop_margin_init + progress_drop * (
            self.cfg.drop_margin_final - self.cfg.drop_margin_init
        )
        dropped_now = height_gap > drop_margin
        self.obj_drop_count = torch.where(
            dropped_now, self.obj_drop_count + 1, torch.zeros_like(self.obj_drop_count)
        )
        obj_dropped = self.obj_drop_count >= self.cfg.drop_sustain_steps
        self.early_terminate = self.early_terminate | obj_dropped
        self.height_gap = height_gap
        self.drop_margin[:] = drop_margin
        self.obj_dropped = obj_dropped.float()

        # Gravity curriculum (object only). beta: 0 (object floats) -> 1 (full gravity).
        # Hand has disable_gravity=True and the table is kinematic, so the object is the only
        # body affected by gravity; compensating only the object cleanly isolates the curriculum.
        if not self.play:
            if not hasattr(self, "_obj_mass"):
                self._obj_mass = self.object.root_physx_view.get_masses().to(self.device).view(-1)
            progress_g = min(self._cur_step / self.cfg.gravity_curriculum_steps, 1.0)
            beta = progress_g
            forces = torch.zeros((self.num_envs, 1, 3), device=self.device)
            forces[:, 0, 2] = self._obj_mass * self.cfg.gravity_g * (1.0 - beta)
            torques = torch.zeros((self.num_envs, 1, 3), device=self.device)
            self.object.set_external_force_and_torque(forces, torques, is_global=True)

        if not self.play:
            # Point visualization for debugging; you may change which points are shown.
            debug_vis1 = self.mano_kpts_pos_ref[:, self.cfg.MANO_fingertips] + self.scene.env_origins.unsqueeze(1)
            self.goal_markers.visualize(debug_vis1.view(-1,3))
            debug_vis2 = self.hand_kpts_pos[:, self.cfg.MANO_fingertips] + self.scene.env_origins.unsqueeze(1)
            self.debug_markers.visualize(debug_vis2.view(-1,3))


    def compute_full_observations(self):
        dof_pos = self.hand_dof_pos[:, self.actuated_dof_indices]
        dof_vel = self.hand_dof_vel[:, self.actuated_dof_indices]
        contact = self.fingertip_contact_forces_buf[:, 0]  # (num_envs, num_fingertips)

        delta_hand = self.mano_kpts_pos_ref - self.hand_kpts_pos
        delta_obj_pos = self.obj_pos_ref - self.obj_pos
        delta_obj_quat = quat_mul(self.obj_rot_ref, quat_conjugate(self.obj_rot))
        phase = (self.episode_length_buf.float() / self.max_episode_length).unsqueeze(-1)

        obs = torch.cat(
            (
                self.hand_kpts_pos.reshape(self.num_envs, -1),       # 63
                self.hand_pos,                                        # 3
                self.hand_rot,                                        # 4
                dof_pos,                                              # 18
                dof_vel,                                              # 18
                contact,                                              # 5
                self.obj_pos,                                         # 3
                self.obj_rot,                                         # 4
                self.mano_kpts_pos_ref.reshape(self.num_envs, -1),    # 63
                self.obj_pos_ref,                                     # 3
                self.obj_rot_ref,                                     # 4
                delta_hand.reshape(self.num_envs, -1),                # 63
                delta_obj_pos,                                        # 3
                delta_obj_quat,                                       # 4
                phase,                                                # 1
            ),
            dim=-1,
        )
        return obs


    def _to_object_frame(self, points: torch.Tensor, obj_pos: torch.Tensor, obj_rot: torch.Tensor) -> torch.Tensor:
        num_points = points.shape[1]
        rel = points - obj_pos.unsqueeze(1)
        rot_inv = quat_conjugate(obj_rot).unsqueeze(1).expand(-1, num_points, -1).reshape(-1, 4)
        return quat_apply(rot_inv, rel.reshape(-1, 3)).reshape(self.num_envs, num_points, 3)


    def _compute_diagnostic_metrics(self) -> dict[str, torch.Tensor]:
        anchor_robot_rel = self._to_object_frame(
            self.hand_kpts_pos[:, self.rel_anchor_ids], self.obj_pos, self.obj_rot
        )
        anchor_ref_rel = self._to_object_frame(
            self.mano_kpts_pos_ref[:, self.rel_anchor_ids], self.obj_pos_ref, self.obj_rot_ref
        )
        anchor_delta = anchor_robot_rel - anchor_ref_rel
        anchor_err = anchor_delta.norm(dim=-1)
        rel_hand_obj_mse = (anchor_delta ** 2).sum(dim=-1).mean(dim=-1)

        palm_robot_rel = self._to_object_frame(
            self.hand_kpts_pos[:, self.rel_palm_ids], self.obj_pos, self.obj_rot
        )
        palm_ref_rel = self._to_object_frame(
            self.mano_kpts_pos_ref[:, self.rel_palm_ids], self.obj_pos_ref, self.obj_rot_ref
        )
        palm_err = (palm_robot_rel - palm_ref_rel).norm(dim=-1)

        tip_robot_rel = self._to_object_frame(self.fingertip_pos, self.obj_pos, self.obj_rot)
        tip_ref_rel = self._to_object_frame(self.fingertip_pos_ref, self.obj_pos_ref, self.obj_rot_ref)
        tip_delta = tip_robot_rel - tip_ref_rel
        tip_err = tip_delta.norm(dim=-1)
        tip_err_sq = (tip_delta ** 2).sum(dim=-1)

        contact_act = (self.fingertip_contact_forces_buf[:, 0] > self.cfg.force_eps).float()
        ref_contact_count = self.contact_ref.sum(dim=-1)
        actual_contact_count = contact_act.sum(dim=-1)
        matched_contact_count = (contact_act * self.contact_ref).sum(dim=-1)
        contact_precision = matched_contact_count / actual_contact_count.clamp_min(1.0)
        contact_recall = matched_contact_count / ref_contact_count.clamp_min(1.0)
        contact_loc_quality = (
            contact_act * self.contact_ref * torch.exp(-self.cfg.k_contact * tip_err_sq)
        ).sum(dim=-1) / ref_contact_count.clamp_min(1.0)
        ref_motion_gate = self.ref_motion_gate
        nonref_contact_count = (contact_act * (1.0 - self.contact_ref)).sum(dim=-1)
        nonref_contact_frac = nonref_contact_count / (self.num_fingertips - ref_contact_count).clamp_min(1.0)

        robot_normal = F.normalize(
            torch.cross(anchor_robot_rel[:, 1] - anchor_robot_rel[:, 0], anchor_robot_rel[:, 4] - anchor_robot_rel[:, 0], dim=-1),
            dim=-1,
        )
        ref_normal = F.normalize(
            torch.cross(anchor_ref_rel[:, 1] - anchor_ref_rel[:, 0], anchor_ref_rel[:, 4] - anchor_ref_rel[:, 0], dim=-1),
            dim=-1,
        )
        normal_dot = (robot_normal * ref_normal).sum(dim=-1).clamp(-1.0, 1.0)
        robot_forward_raw = anchor_robot_rel[:, 2] - anchor_robot_rel[:, 0]
        ref_forward_raw = anchor_ref_rel[:, 2] - anchor_ref_rel[:, 0]
        robot_forward = F.normalize(
            robot_forward_raw - (robot_forward_raw * robot_normal).sum(dim=-1, keepdim=True) * robot_normal,
            dim=-1,
        )
        ref_forward = F.normalize(
            ref_forward_raw - (ref_forward_raw * ref_normal).sum(dim=-1, keepdim=True) * ref_normal,
            dim=-1,
        )
        forward_dot = (robot_forward * ref_forward).sum(dim=-1).clamp(-1.0, 1.0)
        palm_reward_phase_weight = 0.3 + 0.7 * ref_motion_gate
        palm_normal_quality_raw = 0.5 * (normal_dot + 1.0)
        palm_forward_quality_raw = 0.5 * (forward_dot + 1.0)
        palm_normal_quality = palm_reward_phase_weight * palm_normal_quality_raw
        palm_forward_quality = palm_reward_phase_weight * palm_forward_quality_raw
        palm_normal_obj_deg = torch.acos(normal_dot) * (180.0 / np.pi)
        palm_forward_obj_deg = torch.acos(forward_dot) * (180.0 / np.pi)
        flip_hinge = torch.clamp_min(-normal_dot, 0.0)
        flip_gate = ((ref_contact_count > 0.0) & (actual_contact_count > 0.0)).float()

        return {
            "metric/rel_anchor_err": anchor_err.mean(dim=-1),
            "metric/rel_hand_obj_mse": rel_hand_obj_mse,
            "metric/rel_palm_err": palm_err.mean(dim=-1),
            "metric/rel_tip_err": tip_err.mean(dim=-1),
            "metric/contact_loc_quality": contact_loc_quality,
            "metric/ref_contact_count": ref_contact_count,
            "metric/actual_contact_count": actual_contact_count,
            "metric/contact_match_count": matched_contact_count,
            "metric/contact_precision": contact_precision,
            "metric/contact_recall": contact_recall,
            "metric/ref_motion_gate": ref_motion_gate,
            "metric/nonref_contact_count": nonref_contact_count,
            "metric/nonref_contact_frac": nonref_contact_frac,
            "metric/palm_reward_phase_weight": palm_reward_phase_weight,
            "metric/palm_normal_quality": palm_normal_quality,
            "metric/palm_forward_quality": palm_forward_quality,
            "metric/palm_normal_quality_raw": palm_normal_quality_raw,
            "metric/palm_forward_quality_raw": palm_forward_quality_raw,
            "metric/palm_normal_obj_deg": palm_normal_obj_deg,
            "metric/palm_forward_obj_deg": palm_forward_obj_deg,
            "metric/palm_normal_obj_err": 1.0 - normal_dot,
            "metric/palm_forward_obj_err": 1.0 - forward_dot,
            "metric/flip_hinge": flip_hinge,
            "metric/flip_gate": flip_gate,
        }
    

@torch.jit.script
def scale(x, lower, upper):
    return 0.5 * (x + 1.0) * (upper - lower) + lower


@torch.jit.script
def unscale(x, lower, upper):
    return (2.0 * x - upper - lower) / (upper - lower)


@torch.jit.script
def compute_rewards(
    hand_kpts_pos: torch.Tensor,
    mano_kpts_pos_ref: torch.Tensor,
    obj_pos: torch.Tensor,
    obj_pos_ref: torch.Tensor,
    obj_rot: torch.Tensor,
    obj_rot_ref: torch.Tensor,
    fingertip_pos: torch.Tensor,
    fingertip_desired: torch.Tensor,
    contact_ref: torch.Tensor,
    contact_force: torch.Tensor,
    actions: torch.Tensor,
    dof_vel: torch.Tensor,
    w_hand: float,
    w_obj_pos: float,
    w_obj_rot: float,
    w_contact: float,
    w_cg: float,
    k_hand: float,
    k_obj_pos: float,
    k_obj_rot: float,
    k_contact: float,
    k_cg: float,
    force_eps: float,
    action_penalty_scale: float,
    dof_penalty_scale: float,
):
    # Hand keypoint tracking (robot hand_kpts -> human MANO keypoints).
    hand_err = ((hand_kpts_pos - mano_kpts_pos_ref) ** 2).sum(dim=-1).mean(dim=-1)
    r_hand = torch.exp(-k_hand * hand_err)

    # Object position tracking.
    obj_pos_err = ((obj_pos - obj_pos_ref) ** 2).sum(dim=-1)
    r_obj_pos = torch.exp(-k_obj_pos * obj_pos_err)

    # Object rotation tracking (geodesic angle between quaternions).
    dot = (obj_rot * obj_rot_ref).sum(dim=-1).abs().clamp(max=1.0)
    rot_err = 2.0 * torch.acos(dot)
    r_obj_rot = torch.exp(-k_obj_rot * rot_err * rot_err)

    # Contact/grasp: fingertip tracking in the actual object frame (approach shaping).
    contact_err = ((fingertip_pos - fingertip_desired) ** 2).sum(dim=-1).mean(dim=-1)
    r_contact = torch.exp(-k_contact * contact_err)

    # Contact-graph grasp reward: match the reference per-finger contact pattern using the REAL
    # measured normal contact force (exactly zero in the air -> cannot be gamed by hovering).
    contact_act = (contact_force > force_eps).float()
    cg_err = ((contact_act - contact_ref) ** 2).mean(dim=-1)
    r_cg = torch.exp(-k_cg * cg_err)

    # Regularizers.
    action_penalty = action_penalty_scale * (actions ** 2).sum(dim=-1)
    dof_penalty = dof_penalty_scale * (dof_vel ** 2).sum(dim=-1)

    reward = (
        w_hand * r_hand
        + w_obj_pos * r_obj_pos
        + w_obj_rot * r_obj_rot
        + w_contact * r_contact
        + w_cg * r_cg
        + action_penalty
        + dof_penalty
    )
    reward = torch.clamp_min(reward, 0.0)

    logs_dict = {
        "reward/total": reward,
        "reward/hand": w_hand * r_hand,
        "reward/obj_pos": w_obj_pos * r_obj_pos,
        "reward/obj_rot": w_obj_rot * r_obj_rot,
        "reward/contact": w_contact * r_contact,
        "reward/contact_graph": w_cg * r_cg,
        "reward/action_penalty": action_penalty,
        "reward/dof_penalty": dof_penalty,
    }

    return reward, logs_dict



# Utils
def quat_to_6d(quat: torch.Tensor) -> torch.Tensor:
    return matrix_to_rotation_6d(matrix_from_quat(F.normalize(quat, dim=-1)))


def rotation_6d_to_matrix(rot_6d: torch.Tensor) -> torch.Tensor:
    a1 = rot_6d[..., 0:3]
    a2 = rot_6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    return matrix[..., :2, :].clone().reshape(*matrix.shape[:-2], 6)


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    return axis_angle_from_quat(quat_from_matrix(matrix))
