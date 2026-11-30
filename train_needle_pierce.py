# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "einops",
#     "fire",
#     "gymnasium",
#     "imageio",
#     "imageio-ffmpeg",
#     "mean-conc-beta",
#     "numpy<2",
#     "pybullet",
#     "torch",
#     "torch-einops-utils",
#     "x-mlps-pytorch",
#     "x-ppo",
# ]
# ///
#
# SurRoL needle pick-and-pierce trained from scratch with SGS + HPO (binary sparse {0, 1} reward)
#
#   python train_needle_pierce.py oracle --episodes=10
#   python train_needle_pierce.py train --num_envs=8 --updates=350
#   python train_needle_pierce.py evaluate --checkpoint=experiments/needle_pierce/best.pt --video=eval.mp4

from __future__ import annotations

import json
import os
import time
from collections import deque
from functools import partial
from pathlib import Path
from typing import NamedTuple

import fire
import numpy as np
import pybullet as p
from gymnasium import spaces

import torch
import torch.nn.functional as F
from torch import Tensor, cat, nn, stack
from torch.nn import Linear, Module, SiLU
from torch.optim import AdamW

from einops import rearrange
from mean_conc_beta import Beta
from torch_einops_utils import temp_eval, z_score
from x_mlps_pytorch import ResidualNormedMLP
from x_ppo import calc_gae, hpo_actor_loss

from env_ssl_wrapper import (
    MultiprocessingVecEnv, SGSWrapper, build_difficulty_bank, difficulty_frontier, difficulty_score_fn,
    evaluate_actor, record_actor_video,
)

from surrol.const import ASSET_DIR_PATH
from surrol.tasks.psm_env import PsmEnv
from surrol.utils.pybullet_utils import get_link_pose, wrap_angle

# helpers

def exists(v):
    return v is not None

def divisible_by(num, den):
    return (num % den) == 0

def rot_z(yaw: float) -> np.ndarray:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], dtype = np.float64)

def yaw_axes(yaw: float) -> tuple[np.ndarray, np.ndarray]:
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return np.array([c, s, 0.], dtype = np.float64), np.array([-s, c, 0.], dtype = np.float64)

def lerp(a, b, t: float):
    return a + (b - a) * float(np.clip(t, 0., 1.))

def lerp_angle(a: float, b: float, t: float) -> float:
    return float(wrap_angle(a + wrap_angle(b - a) * float(np.clip(t, 0., 1.))))

def arc_point_local(theta: float) -> np.ndarray:
    return np.array([-NEEDLE_RADIUS * np.cos(theta), NEEDLE_RADIUS * np.sin(theta), 0.], dtype = np.float64)

def masked_nanmean(arr: np.ndarray, mask: np.ndarray) -> float:
    vals = arr[mask]
    valid = ~np.isnan(vals)
    return float(vals[valid].mean()) if valid.any() else 0.

def draw_success_border(frame: np.ndarray, width: int = 8) -> np.ndarray:
    out = frame.copy()
    out[:width, :, :] = out[-width:, :, :] = out[:, :width, :] = out[:, -width:, :] = (40, 230, 85)
    return out

# constants (SurRoL SCALING = 5.0)

SCALING = 5.
PAD_TOP_Z = 3.4065
TRAY_CENTER = np.array([2.75, 0., 3.50], dtype = np.float64)

NEEDLE_RADIUS = 0.02 * SCALING
NEEDLE_COM_LOCAL = np.array([-0.0127 * SCALING, 0., 0.], dtype = np.float64)
NEEDLE_TIP_LOCAL = np.array([0., -0.02 * SCALING, 0.], dtype = np.float64)  # sharp tapered tip
NEEDLE_MID_LOCAL = np.array([-0.02 * SCALING, 0., 0.], dtype = np.float64)  # waypoint_1
NEEDLE_REST_Z = PAD_TOP_Z + 0.004
EEF_TO_TIP_Z = 0.0102 * SCALING

SKIN_WIDTH, SKIN_HEIGHT, SKIN_THICK = 0.16, 0.21, 0.013
HOLE_RADIUS, HOLE_Z_LOCAL, PIERCE_EXIT_DEPTH = 0.018, 0.130, 0.025

ACTION_POS_SCALE, ACTION_YAW_SCALE = 0.55, 0.60
GRASP_BRIDGE_W = 0.45
STATE_DIM, OBS_DIM, ACT_DIM = 13, 36, 5

SKIN_X_RANGE, SKIN_Y_RANGE = (2.74, 2.82), (0.095, 0.135)
SKIN_Z_HOLE_RANGE, SKIN_YAW_RANGE = (3.510, 3.555), (np.deg2rad(96.), np.deg2rad(118.))
NEEDLE_X_RANGE, NEEDLE_Y_RANGE = (2.67, 2.83), (-0.15, -0.055)
NEEDLE_YAW_RANGE = (np.deg2rad(50.), np.deg2rad(130.))
EEF_X_RANGE, EEF_Y_RANGE, EEF_Z_RANGE = (2.63, 2.81), (-0.15, 0.01), (3.59, 3.69)
EEF_YAW_RANGE = (np.deg2rad(65.), np.deg2rad(115.))

# structured types

class SkinSlab(NamedTuple):
    offset: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    rgba: list[float]
    collidable: bool

class ResetState(NamedTuple):
    skin_x: float
    skin_y: float
    skin_z_hole: float
    skin_yaw: float
    needle_mid: np.ndarray
    needle_yaw: float
    eef_tip: np.ndarray
    eef_yaw: float
    grasped: bool

    def to_array(self) -> np.ndarray:
        return np.array([
            self.skin_x, self.skin_y, self.skin_z_hole, self.skin_yaw,
            *self.needle_mid, self.needle_yaw, *self.eef_tip, self.eef_yaw, float(self.grasped),
        ], dtype = np.float32)

    @classmethod
    def from_array(cls, arr: np.ndarray) -> ResetState:
        s = np.asarray(arr, dtype = np.float64).reshape(-1)
        assert s.shape == (STATE_DIM,), f'expected state of shape ({STATE_DIM},), got {s.shape}'
        return cls(float(s[0]), float(s[1]), float(s[2]), float(s[3]), s[4:7], float(s[7]), s[8:11], float(s[11]), bool(s[12] > 0.5))

class RolloutBatch(NamedTuple):
    obs: Tensor
    actions: Tensor
    log_probs: Tensor
    returns: Tensor
    advantages: Tensor

def pack_reset_state(*args, **kwargs) -> np.ndarray:
    return ResetState(*args, **kwargs).to_array()

# environment

class NeedlePierceEnv(PsmEnv):
    """SurRoL NeedleReach / PsmEnv extended with a raised skin flap and real physical tiny hole."""

    POSE_TRAY = ((0.55, 0., 0.6751), (0., 0., 0.))
    WORKSPACE_LIMITS1 = ((0.50, 0.60), (-0.05, 0.05), (0.675, 0.745))
    SCALING = SCALING
    metadata = dict(render_modes = ['rgb_array'], render_fps = 12)

    def __init__(
        self, *,
        max_episode_steps: int = 80, sim_substeps: int = 20,
        terminate_on_success: bool = True, seed: int = 0, render_mode: str | None = None
    ):
        self.max_episode_steps = int(max_episode_steps)
        self.sim_substeps = int(sim_substeps)
        self.terminate_on_success = bool(terminate_on_success)
        self.rng = np.random.default_rng(seed)

        self._skin_slabs, self.skin_bodies = [], []
        self._home_qpos = None
        self._prev_tip = np.zeros(3, dtype = np.float64)
        self._prev_jaw_open = True
        self._steps, self._last_success, self._passed_through_hole = 0, False, False

        super().__init__(render_mode = None)

        self.action_space = spaces.Box(-1., 1., shape = (ACT_DIM,), dtype = np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape = (OBS_DIM,), dtype = np.float32)
        self._view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition = (2.75, 0.015, 3.485),
            distance = 0.58, yaw = 82., pitch = -28., roll = 0., upAxisIndex = 2
        )

    # scene construction

    def _build_skin_flap(self):
        w, h, t = SKIN_WIDTH, SKIN_HEIGHT, SKIN_THICK
        r, zh = HOLE_RADIUS, HOLE_Z_LOCAL
        skin_rgba, rim_rgba = [0.87, 0.49, 0.47, 1.], [0.46, 0.11, 0.14, 1.]

        # four solid collision slabs framing the open aperture + four visual crimson rim strips

        self._skin_slabs = [
            SkinSlab((0., 0., (zh - r - 0.035) / 2.), (t / 2., w / 2., (zh - r + 0.035) / 2.), skin_rgba, True),
            SkinSlab((0., 0., (zh + r + h) / 2.),     (t / 2., w / 2., (h - (zh + r)) / 2.),   skin_rgba, True),
            SkinSlab((0., -(w / 2. + r) / 2., zh),    (t / 2., (w / 2. - r) / 2., r),          skin_rgba, True),
            SkinSlab((0., +(w / 2. + r) / 2., zh),    (t / 2., (w / 2. - r) / 2., r),          skin_rgba, True),
            SkinSlab((0., 0., zh - r - 0.002),        (t / 2. + 0.001, r + 0.004, 0.002),      rim_rgba,  False),
            SkinSlab((0., 0., zh + r + 0.002),        (t / 2. + 0.001, r + 0.004, 0.002),      rim_rgba,  False),
            SkinSlab((0., -(r + 0.002), zh),          (t / 2. + 0.001, 0.002, r + 0.004),      rim_rgba,  False),
            SkinSlab((0., +(r + 0.002), zh),          (t / 2. + 0.001, 0.002, r + 0.004),      rim_rgba,  False),
        ]

        self.skin_bodies = [
            p.createMultiBody(
                0.,
                p.createCollisionShape(p.GEOM_BOX, halfExtents = s.half_extents) if s.collidable else -1,
                p.createVisualShape(p.GEOM_BOX, halfExtents = s.half_extents, rgbaColor = s.rgba),
                [0., 0., -5.], [0., 0., 0., 1.]
            )
            for s in self._skin_slabs
        ]
        self._position_skin(2.78, 0.115, PAD_TOP_Z + HOLE_Z_LOCAL, np.deg2rad(108.))

    def _position_skin(self, cx: float, cy: float, z_hole: float, yaw: float):
        orn = p.getQuaternionFromEuler((0., 0., float(yaw)))
        rot = rot_z(yaw)
        base = np.array([cx, cy, float(z_hole) - HOLE_Z_LOCAL], dtype = np.float64)

        for body_id, slab in zip(self.skin_bodies, self._skin_slabs):
            world_pos = base + rot @ np.asarray(slab.offset, dtype = np.float64)
            p.resetBasePositionAndOrientation(body_id, world_pos.tolist(), orn)

        self.skin_yaw = float(yaw)
        self.hole_normal, self.hole_tangent = yaw_axes(yaw)
        self.hole_center = np.array([cx, cy, float(z_hole)], dtype = np.float64)

    def _env_setup(self):
        super()._env_setup()
        self.has_object, self._waypoint_goal, self.block_gripper, self._contact_approx = True, True, False, True

        # hide PsmEnv's default goal sphere off-screen

        p.resetBasePositionAndOrientation(self.obj_ids['fixed'][0], [0., 0., -10.], [0., 0., 0., 1.])

        home_orn = p.getQuaternionFromEuler((-np.pi / 2, 0., np.deg2rad(90.)))
        self._home_qpos = self._safe_ik((2.72, -0.06, 3.68), home_orn)
        self.psm1.reset_joint(self._home_qpos)
        self.psm1.move_jaw(np.deg2rad(40.))

        tray = p.loadURDF(
            os.path.join(ASSET_DIR_PATH, 'tray/tray_pad.urdf'),
            np.array(self.POSE_TRAY[0]) * self.SCALING, p.getQuaternionFromEuler(self.POSE_TRAY[1]),
            globalScaling = self.SCALING
        )
        p.changeVisualShape(tray, -1, specularColor = (10, 10, 10))
        self.obj_ids['fixed'].append(tray)

        self._build_skin_flap()

        needle = p.loadURDF(
            os.path.join(ASSET_DIR_PATH, 'needle/needle_40mm.urdf'),
            (2.74, -0.10, NEEDLE_REST_Z), p.getQuaternionFromEuler((0., 0., np.deg2rad(90.))),
            useFixedBase = False, globalScaling = self.SCALING
        )
        p.changeVisualShape(needle, -1, specularColor = (80, 80, 80))
        self.obj_ids['rigid'].append(needle)
        self.obj_id, self.obj_link1 = needle, 1

    def _safe_ik(self, eef_pos, eef_orn) -> np.ndarray:
        joints = self.psm1.inverse_kinematics((list(eef_pos), list(eef_orn)), self.psm1.EEF_LINK_INDEX)
        return np.clip(joints, self.psm1.limits['lower'][:self.psm1.DoF] + 1e-4, self.psm1.limits['upper'][:self.psm1.DoF] - 1e-4)

    def _sample_goal(self) -> np.ndarray:
        return self.hole_center + self.hole_normal * PIERCE_EXIT_DEPTH

    def _sample_goal_callback(self):
        p.resetBasePositionAndOrientation(self.obj_ids['fixed'][0], [0., 0., -10.], [0., 0., 0., 1.])

    # kinematics and grasping

    @property
    def jaw_tip_pos(self) -> np.ndarray:
        return np.array(get_link_pose(self.psm1.body, self.psm1.TIP_LINK_INDEX)[0], dtype = np.float64)

    @property
    def eef_yaw(self) -> float:
        return float(p.getEulerFromQuaternion(get_link_pose(self.psm1.body, self.psm1.EEF_LINK_INDEX)[1])[2])

    @property
    def is_grasped(self) -> bool:
        return exists(self._contact_constraint)

    def _needle_frame(self) -> tuple[np.ndarray, float, np.ndarray]:
        pos_w0, orn_w0 = get_link_pose(self.obj_id, 0)
        yaw = float(p.getEulerFromQuaternion(orn_w0)[2])
        rot = np.array(p.getMatrixFromQuaternion(orn_w0), dtype = np.float64).reshape(3, 3)
        return np.array(pos_w0, dtype = np.float64), yaw, rot

    def needle_tip_pos(self) -> np.ndarray:
        pos_w0, _, rot = self._needle_frame()
        return pos_w0 + rot @ NEEDLE_TIP_LOCAL

    def needle_mid_pos(self) -> np.ndarray:
        pos_w0, _, rot = self._needle_frame()
        return pos_w0 + rot @ NEEDLE_MID_LOCAL

    def _hole_coords(self, point: np.ndarray) -> tuple[float, float, float]:
        rel = point - self.hole_center
        return float(np.dot(rel, self.hole_normal)), float(np.dot(rel, self.hole_tangent)), float(rel[2])

    def closest_point_on_arc(self, query_world: np.ndarray):
        pos_w0, _, rot = self._needle_frame()
        local = rot.T @ (np.asarray(query_world, dtype = np.float64) - pos_w0)
        theta = float(np.clip(np.arctan2(local[1], -local[0]), -0.5 * np.pi, 0.5 * np.pi))
        arc_world = pos_w0 + rot @ arc_point_local(theta)
        return arc_world, float(np.linalg.norm(query_world - arc_world)), theta

    def _place_needle(self, mid_pos: np.ndarray, yaw: float):
        rot = rot_z(yaw)
        base_com = np.asarray(mid_pos, dtype = np.float64) - rot @ NEEDLE_MID_LOCAL + rot @ NEEDLE_COM_LOCAL
        p.resetBasePositionAndOrientation(self.obj_id, base_com.tolist(), p.getQuaternionFromEuler((0., 0., float(yaw))))
        p.resetBaseVelocity(self.obj_id, [0., 0., 0.], [0., 0., 0.])

    def _set_jaw_needle_collision(self, enable: int):
        p.setCollisionFilterPair(self.psm1.body, self.obj_id, 6, -1, enable)
        p.setCollisionFilterPair(self.psm1.body, self.obj_id, 7, -1, enable)

    def _activate(self, idx: int):
        if self.block_gripper or self._activated >= 0:
            return

        jaw_tip = self.jaw_tip_pos
        arc_pt, _, arc_theta = self.closest_point_on_arc(jaw_tip)
        both_jaws = all(
            any(pt[2] == self.obj_id for pt in p.getContactPoints(bodyA = self.psm1.body, linkIndexA = link))
            for link in (6, 7)
        )
        pinch = (
            self._prev_jaw_open
            and np.hypot(jaw_tip[0] - arc_pt[0], jaw_tip[1] - arc_pt[1]) < 0.018
            and abs(jaw_tip[2] - arc_pt[2]) < 0.016
            and abs(arc_theta) < np.deg2rad(68.)
        )

        if both_jaws or pinch:
            self._activated = idx
            self._set_jaw_needle_collision(0)

    def _meet_contact_constraint_requirement(self) -> bool:
        return True

    def _attach_grasp(self):
        self._set_jaw_needle_collision(0)
        eef_pose = p.getLinkState(self.psm1.body, self.psm1.EEF_LINK_INDEX)
        obj_pose = p.getBasePositionAndOrientation(self.obj_id)
        world_to_eef = p.invertTransform(eef_pose[0], eef_pose[1])
        obj_in_eef = p.multiplyTransforms(world_to_eef[0], world_to_eef[1], obj_pose[0], obj_pose[1])

        self._contact_constraint = p.createConstraint(
            self.psm1.body, self.psm1.EEF_LINK_INDEX, self.obj_id, -1,
            p.JOINT_FIXED, (0, 0, 0), obj_in_eef[0], obj_in_eef[1], (0, 0, 0), (0, 0, 0)
        )
        p.changeConstraint(self._contact_constraint, maxForce = 20.)
        self._activated = 0

    # gymnasium api

    def seed(self, seed = None):
        if exists(seed):
            self.rng = np.random.default_rng(int(seed))
        return [seed]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if exists(seed):
            self.rng = np.random.default_rng(int(seed))

        raw_state = (options or {}).get('reset_to_state')
        state = ResetState.from_array(native_config(self.rng) if not exists(raw_state) else raw_state)

        if exists(self._contact_constraint):
            p.removeConstraint(self._contact_constraint)
            self._contact_constraint = None

        self._activated = -1
        self._set_jaw_needle_collision(1)
        self._position_skin(state.skin_x, state.skin_y, state.skin_z_hole, state.skin_yaw)
        self.psm1.reset_joint(self._home_qpos)

        eef_pos = [state.eef_tip[0], state.eef_tip[1], state.eef_tip[2] + EEF_TO_TIP_Z]
        eef_orn = p.getQuaternionFromEuler((-np.pi / 2, 0., wrap_angle(state.eef_yaw)))
        self.psm1.reset_joint(self._safe_ik(eef_pos, eef_orn))

        jaw_half = 0. if state.grasped else np.deg2rad(20.)
        p.resetJointState(self.psm1.body, 6, -jaw_half)
        p.resetJointState(self.psm1.body, 7, jaw_half)
        self.psm1.close_jaw() if state.grasped else self.psm1.move_jaw(np.deg2rad(40.))

        self._place_needle(state.needle_mid, state.needle_yaw)
        if state.grasped:
            self._attach_grasp()

        for _ in range(5):
            p.stepSimulation()

        self.goal = self._sample_goal()
        self._steps, self._last_success, self._prev_jaw_open = 0, False, not state.grasped
        self._prev_tip = self.needle_tip_pos()

        # easiest curriculum rungs start partway inside the hole lumen, strictly short of exit depth

        depth, lateral, vertical = self._hole_coords(self._prev_tip)
        self._passed_through_hole = bool(
            state.grasped and (0. < depth < PIERCE_EXIT_DEPTH - 0.003) and np.hypot(lateral, vertical) <= HOLE_RADIUS
        )
        return self._build_obs(), dict(is_success = False)

    def step(self, action: np.ndarray):
        scaled = np.clip(np.asarray(action, dtype = np.float32).reshape(ACT_DIM), -1., 1.).copy()
        scaled[:3] *= ACTION_POS_SCALE
        scaled[3] *= ACTION_YAW_SCALE

        self._prev_jaw_open = self.psm1.get_current_jaw_position() > np.deg2rad(10.)
        self._set_action(scaled)
        for _ in range(self.sim_substeps):
            p.stepSimulation()
        self._step_callback()

        # cheat-proof midplane crossing check through the tiny hole aperture

        tip = self.needle_tip_pos()
        prev_dn, _, _ = self._hole_coords(self._prev_tip)
        depth, lateral, vertical = self._hole_coords(tip)

        if prev_dn <= 0. and depth > 0.:
            alpha = -prev_dn / max(depth - prev_dn, 1e-9)
            _, cross_u, cross_z = self._hole_coords(lerp(self._prev_tip, tip, alpha))
            if np.hypot(cross_u, cross_z) <= HOLE_RADIUS:
                self._passed_through_hole = True
        elif depth < -SKIN_THICK:
            self._passed_through_hole = False

        self._prev_tip = tip.copy()
        self._steps += 1

        r_perp = float(np.hypot(lateral, vertical))
        grasped = self.is_grasped
        is_success = bool(grasped and self._passed_through_hole and depth >= PIERCE_EXIT_DEPTH and r_perp <= HOLE_RADIUS + 0.012)

        self._last_success = is_success
        terminated = bool(is_success and self.terminate_on_success)
        truncated = bool(not terminated and self._steps >= self.max_episode_steps)

        info = dict(
            is_success = is_success, is_grasped = grasped,
            passed_through_hole = self._passed_through_hole, tip_dn = depth, tip_r_perp = r_perp
        )
        return self._build_obs(), float(is_success), terminated, truncated, info

    def _build_obs(self) -> np.ndarray:
        scale = 5.
        jaw_tip, eef_yaw = self.jaw_tip_pos, self.eef_yaw
        jaw_norm = (float(self.psm1.get_current_jaw_position()) / np.deg2rad(40.)) * 2. - 1.

        pos_w0, needle_yaw, rot = self._needle_frame()
        needle_mid = pos_w0 + rot @ NEEDLE_MID_LOCAL
        needle_tip = pos_w0 + rot @ NEEDLE_TIP_LOCAL
        closest_arc, _, _ = self.closest_point_on_arc(jaw_tip)

        depth, lateral, vertical = self._hole_coords(needle_tip)
        dyaw_grasp = wrap_angle(needle_yaw - eef_yaw)
        dyaw_pierce = wrap_angle(self.skin_yaw - needle_yaw)

        return np.concatenate([
            (jaw_tip - TRAY_CENTER) * scale,
            [np.cos(eef_yaw), np.sin(eef_yaw), jaw_norm, float(self.is_grasped), float(self._prev_jaw_open)],
            (needle_mid - jaw_tip) * scale,
            (closest_arc - jaw_tip) * scale,
            [np.cos(needle_yaw), np.sin(needle_yaw), np.cos(dyaw_grasp), np.sin(dyaw_grasp)],
            (needle_tip - TRAY_CENTER) * scale,
            (self.hole_center - jaw_tip) * scale,
            (self.hole_center - needle_tip) * scale,
            np.array([depth, lateral, vertical, depth - PIERCE_EXIT_DEPTH]) * scale,
            self.hole_normal[:2],
            [np.cos(dyaw_pierce), np.sin(dyaw_pierce), float(self._passed_through_hole)],
        ]).astype(np.float32)

    def render(self, mode = 'rgb_array') -> np.ndarray:
        frame = np.asarray(super().render('rgb_array'), dtype = np.uint8)
        return draw_success_border(frame) if self._last_success else frame

    def oracle_action(self, state: dict) -> np.ndarray:
        """Scripted oracle for physics verification only (never used during RL training)."""
        jaw_tip, eef_yaw = self.jaw_tip_pos, self.eef_yaw
        _, needle_yaw, _ = self._needle_frame()
        needle_mid, needle_tip = self.needle_mid_pos(), self.needle_tip_pos()

        stage = state.get('stage', 3 if self.is_grasped else 0)
        if not self.is_grasped and stage >= 3:
            stage = 0

        if stage == 0:
            target_tip, target_yaw, jaw = needle_mid + np.array([0., 0., 0.048]), needle_yaw, 1.
            if np.linalg.norm(jaw_tip - target_tip) < 0.014 and abs(wrap_angle(target_yaw - eef_yaw)) < 0.12:
                stage = 1
        elif stage == 1:
            target_tip, target_yaw, jaw = needle_mid + np.array([0., 0., 0.002]), needle_yaw, 1.
            if np.linalg.norm(jaw_tip - target_tip) < 0.010:
                stage = 2
        elif stage == 2:
            target_tip, target_yaw, jaw = needle_mid + np.array([0., 0., 0.002]), needle_yaw, -1.
            if self.is_grasped:
                stage = 3
        elif stage == 3:
            entry_tip = self.hole_center - 0.040 * self.hole_normal
            target_tip = entry_tip + rot_z(self.skin_yaw) @ (NEEDLE_MID_LOCAL - NEEDLE_TIP_LOCAL)
            target_yaw, jaw = self.skin_yaw, -1.
            if np.linalg.norm(needle_tip - entry_tip) < 0.010 and abs(wrap_angle(self.skin_yaw - needle_yaw)) < 0.06:
                stage = 4
        else:
            exit_tip = self.hole_center + (PIERCE_EXIT_DEPTH + 0.008) * self.hole_normal
            target_tip, target_yaw, jaw = jaw_tip + (exit_tip - needle_tip), self.skin_yaw, -1.

        state['stage'] = stage

        delta = (target_tip - jaw_tip) / (0.01 * SCALING * ACTION_POS_SCALE)
        if (max_delta := float(np.abs(delta).max())) > 1.:
            delta = delta / max_delta

        dyaw = float(np.clip(wrap_angle(target_yaw - eef_yaw) / (np.deg2rad(30.) * ACTION_YAW_SCALE), -1., 1.))
        return np.array([delta[0], delta[1], delta[2], dyaw, jaw], dtype = np.float32)

# sgs curriculum

def sample_native(rng: np.random.Generator) -> ResetState:
    u = lambda r: float(rng.uniform(*r))
    return ResetState(
        skin_x = u(SKIN_X_RANGE), skin_y = u(SKIN_Y_RANGE), skin_z_hole = u(SKIN_Z_HOLE_RANGE), skin_yaw = u(SKIN_YAW_RANGE),
        needle_mid = np.array([u(NEEDLE_X_RANGE), u(NEEDLE_Y_RANGE), NEEDLE_REST_Z]), needle_yaw = u(NEEDLE_YAW_RANGE),
        eef_tip = np.array([u(EEF_X_RANGE), u(EEF_Y_RANGE), u(EEF_Z_RANGE)]), eef_yaw = u(EEF_YAW_RANGE),
        grasped = False
    )

def native_config(rng: np.random.Generator, idx: int = 0, step: int = 0) -> np.ndarray:
    return sample_native(rng).to_array()

def make_curriculum_generator(grasp_theta_max: float = 0.28, eef_yaw_jitter: float = 0.22):
    def generator(w: float):
        w = float(np.clip(w, 0., 1.))

        def sample_fn(rng: np.random.Generator, idx: int = 0, step: int = 0) -> np.ndarray:
            native = sample_native(rng)

            # phase 1 (grasped): retreat smoothly from inside the hole lumen back to tray poses

            if w <= GRASP_BRIDGE_W:
                u = w / GRASP_BRIDGE_W
                t_skin = min(1., u * 1.4)

                skin_x, skin_y = lerp(2.78, native.skin_x, t_skin), lerp(0.115, native.skin_y, t_skin)
                skin_z, skin_yaw = lerp(3.532, native.skin_z_hole, t_skin), lerp_angle(np.deg2rad(108.), native.skin_yaw, t_skin)

                hole_center = np.array([skin_x, skin_y, skin_z])
                normal, tangent = yaw_axes(skin_yaw)

                easy_yaw = float(wrap_angle(skin_yaw + rng.uniform(-0.05, 0.05)))
                easy_tip = hole_center + rng.uniform(0.013, 0.019) * normal + rng.uniform(-0.003, 0.003) * tangent
                easy_tip[2] += rng.uniform(-0.003, 0.003)

                hard_mid = np.array([native.needle_mid[0], native.needle_mid[1], NEEDLE_REST_Z + 0.005])
                hard_tip = hard_mid + rot_z(native.needle_yaw) @ (NEEDLE_TIP_LOCAL - NEEDLE_MID_LOCAL)

                needle_yaw = lerp_angle(easy_yaw, native.needle_yaw, u ** 1.5)
                tip_pos = lerp(easy_tip, hard_tip, u ** 1.6)
                tip_pos[2] = float(np.clip(tip_pos[2], NEEDLE_REST_Z + 0.004, 3.68))

                # keep starts strictly below exit threshold and clear of the solid skin wall

                depth = float(np.dot(tip_pos - hole_center, normal))
                r_perp = float(np.hypot(np.dot(tip_pos - hole_center, tangent), tip_pos[2] - skin_z))

                if depth > PIERCE_EXIT_DEPTH - 0.006:
                    tip_pos += (PIERCE_EXIT_DEPTH - 0.006 - depth) * normal
                    depth = PIERCE_EXIT_DEPTH - 0.006

                if depth > -0.008 and r_perp > HOLE_RADIUS * 0.55:
                    tip_pos += (-0.010 - depth) * normal

                rot_n = rot_z(needle_yaw)
                pos_w0 = tip_pos - rot_n @ NEEDLE_TIP_LOCAL
                grasp_local = arc_point_local(float(rng.uniform(-grasp_theta_max, grasp_theta_max) * u))

                eef_tip = np.clip(pos_w0 + rot_n @ grasp_local, [2.52, -0.23, NEEDLE_REST_Z + 0.004], [2.96, 0.20, 3.70])
                needle_mid = eef_tip + rot_n @ (NEEDLE_MID_LOCAL - grasp_local)
                eef_yaw = float(wrap_angle(needle_yaw + rng.uniform(-eef_yaw_jitter, eef_yaw_jitter) * u))

                return ResetState(skin_x, skin_y, skin_z, skin_yaw, needle_mid, needle_yaw, eef_tip, eef_yaw, True).to_array()

            # phase 2 (ungrasped): lift open jaws from straddling the resting needle out to native starts

            v = (w - GRASP_BRIDGE_W) / (1. - GRASP_BRIDGE_W)
            rot_n = rot_z(native.needle_yaw)
            pos_w0 = native.needle_mid - rot_n @ NEEDLE_MID_LOCAL
            grasp_local = arc_point_local(float(rng.uniform(-grasp_theta_max * 0.5, grasp_theta_max * 0.5)))
            close_eef = pos_w0 + rot_n @ grasp_local + np.array([0., 0., 0.002])

            return native._replace(
                eef_tip = lerp(close_eef, native.eef_tip, v ** 1.3),
                eef_yaw = lerp_angle(native.needle_yaw, native.eef_yaw, v),
                grasped = False
            ).to_array()

        return sample_fn
    return generator

def build_sgs_curriculum(*, ladder_size: int = 120, native_size: int = 40):
    generators = (
        make_curriculum_generator(grasp_theta_max = 0.22, eef_yaw_jitter = 0.18),
        make_curriculum_generator(grasp_theta_max = 0.52, eef_yaw_jitter = 0.35),
    )

    configs, difficulty, native_mask = build_difficulty_bank(
        generators, native_config,
        ladder_size = ladder_size, native_size = native_size, exponent = 1., max_difficulty = 0.99
    )

    frontier_mask = ~native_mask
    fallback = float(difficulty[frontier_mask].min())

    def score_fn(p, counts = None):
        return difficulty_score_fn(
            p = p, counts = counts, difficulty = difficulty, frontier_mask = frontier_mask,
            normalize_groups = False, target = 0.40, kappa = 4., eps = 1e-4, unvisited_weight = 0.25,
            kernel = 3, threshold = 0.30, fallback = fallback,
            probe_offset = 0.05, probe_width = 0.06, probe_gain = 0.75,
            retain_weight = 0.30, envelope_span = 0.14, envelope_width = 0.06
        )

    return configs, difficulty, native_mask, frontier_mask, fallback, score_fn

# networks

make_mlp = partial(ResidualNormedMLP, residual_every = 1, activation = SiLU(), use_rmsnorm = True)

class Actor(Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM, dim: int = 256, depth: int = 4):
        super().__init__()
        self.net = make_mlp(dim = dim, depth = depth, dim_in = obs_dim, dim_out = act_dim * 2)
        self.beta = Beta(bounds = (-1., 1.), min_conc = 1., init_conc = 2.5)

        for module in reversed(list(self.net.modules())):
            if isinstance(module, Linear) and module.out_features == act_dim * 2:
                nn.init.orthogonal_(module.weight, gain = 0.05)
                if exists(module.bias):
                    nn.init.zeros_(module.bias)
                break

    def forward(self, obs: Tensor):
        params = rearrange(self.net(obs), '... (a p) -> ... a p', p = 2)
        return self.beta(params)

def build_critic(obs_dim: int = OBS_DIM, dim: int = 256, depth: int = 6) -> Module:
    return make_mlp(dim = dim, depth = depth, dim_in = obs_dim, dim_out = 1)

def load_actor_weights(actor: Actor, state_dict: dict):
    target = actor if any(k.startswith('net.') for k in state_dict) else actor.net
    target.load_state_dict(state_dict, strict = target is actor.net)

# self-imitation buffer

class SuccessBuffer:
    def __init__(self, maxlen: int = 96):
        self.episodes: deque[tuple[Tensor, Tensor, Tensor]] = deque(maxlen = maxlen)

    def __len__(self) -> int:
        return len(self.episodes)

    def add(self, obs_traj: list[Tensor], act_traj: list[Tensor], gamma: float):
        states, actions = stack(obs_traj), stack(act_traj)
        returns = gamma ** torch.arange(len(states) - 1, -1, -1, dtype = torch.float32, device = states.device)
        self.episodes.append((states, actions, returns))

    def sample(self, batch_size: int) -> tuple[Tensor, Tensor, Tensor]:
        states, actions, returns = (cat(items, dim = 0) for items in zip(*self.episodes))

        if len(states) > batch_size:
            sel = torch.randperm(len(states), device = states.device)[:batch_size]
            states, actions, returns = states[sel], actions[sel], returns[sel]

        return states, actions, returns

# training

def train(
    *,
    num_envs: int = 8, rollout_steps: int = 80, max_episode_steps: int = 80, sim_substeps: int = 20,
    updates: int = 350, epochs: int = 4, minibatch_size: int = 160,
    actor_dim: int = 256, actor_depth: int = 4, critic_dim: int = 256, critic_depth: int = 6,
    lr_actor: float = 3e-4, lr_critic: float = 5e-4,
    gamma: float = 0.98, lam: float = 0.95, eps_clip: float = 0.20, target_scale: float = 1.25,
    ent_coef: float = 0.008, action_l2: float = 0.002, sil_coef: float = 0.15, sil_batch_size: int = 256,
    ladder_size: int = 120, native_size: int = 40,
    eval_every: int = 10, eval_episodes: int = 24, render_every: int = 20,
    target_native_sr: float = 0.92, patience_target_evals: int = 3,
    seed: int = 42, out_dir: str = 'experiments/needle_pierce'
):
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device('cpu')

    out_path = Path(out_dir)
    out_path.mkdir(parents = True, exist_ok = True)
    log_jsonl = out_path / 'metrics.jsonl'

    configs, difficulty, native_mask, frontier_mask, fallback_diff, score_fn = build_sgs_curriculum(
        ladder_size = ladder_size, native_size = native_size
    )

    env_factory = partial(NeedlePierceEnv, max_episode_steps = max_episode_steps, sim_substeps = sim_substeps)
    vec_env = SGSWrapper(
        MultiprocessingVecEnv(env_factory, num_envs = num_envs, seed = seed),
        configs = configs, score_fn = score_fn,
        target = 0.40, kappa = 4., eps = 1e-4, window = 16,
        unvisited_weight = 0.25, temperature = 1., uniform_prob = 0.03, seed = seed
    )
    eval_env = NeedlePierceEnv(max_episode_steps = max_episode_steps, sim_substeps = sim_substeps, seed = seed + 50_000)

    actor = Actor(OBS_DIM, ACT_DIM, dim = actor_dim, depth = actor_depth).to(device)
    critic = build_critic(OBS_DIM, dim = critic_dim, depth = critic_depth).to(device)
    opt_actor = AdamW(actor.parameters(), lr = lr_actor, weight_decay = 1e-4)
    opt_critic = AdamW(critic.parameters(), lr = lr_critic, weight_decay = 1e-4)

    success_buffer = SuccessBuffer(maxlen = 96)
    ep_obs_traj: list[list[Tensor]] = [[] for _ in range(num_envs)]
    ep_act_traj: list[list[Tensor]] = [[] for _ in range(num_envs)]
    recent_successes: deque[float] = deque(maxlen = 100)

    pierce_mask = (~native_mask) & (difficulty <= GRASP_BRIDGE_W)
    pick_mask = (~native_mask) & (difficulty > GRASP_BRIDGE_W)
    value_of = lambda x: rearrange(critic(x), '... 1 -> ...')
    to_f32 = lambda x: torch.as_tensor(np.asarray(x, dtype = np.float32), device = device)

    def collect_rollout(curr_obs: np.ndarray) -> tuple[np.ndarray, RolloutBatch, int]:
        obs_l, act_l, logp_l, val_l, next_val_l, rew_l, term_l, trunc_l = ([] for _ in range(8))
        solves = 0

        with temp_eval(actor), temp_eval(critic), torch.no_grad():
            for _ in range(rollout_steps):
                obs_t = to_f32(curr_obs)
                dist = actor(obs_t)
                act_t = dist.sample()

                obs_l.append(obs_t)
                act_l.append(act_t)
                logp_l.append(dist.log_prob(act_t).sum(dim = -1))
                val_l.append(value_of(obs_t))

                for i in range(num_envs):
                    ep_obs_traj[i].append(obs_t[i])
                    ep_act_traj[i].append(act_t[i])

                next_obs, rew, term, trunc, info = vec_env.step(act_t.clamp(-1., 1.).cpu().numpy())

                next_obs = np.asarray(next_obs, dtype = np.float32)
                term_np = np.asarray(term, dtype = bool).reshape(-1)
                trunc_np = np.asarray(trunc, dtype = bool).reshape(-1)
                done_np = term_np | trunc_np
                succ_np = np.asarray(info['is_success'], dtype = bool).reshape(-1)

                rew_l.append(to_f32(rew).reshape(-1))
                term_l.append(torch.as_tensor(term_np, dtype = torch.bool, device = device))
                trunc_l.append(torch.as_tensor(trunc_np, dtype = torch.bool, device = device))

                boot_obs = np.where(done_np[:, None], np.asarray(info['final_observation'], dtype = np.float32), next_obs) if done_np.any() else next_obs
                next_val_l.append(value_of(to_f32(boot_obs)))

                for i in np.flatnonzero(done_np):
                    recent_successes.append(float(succ_np[i]))
                    if succ_np[i]:
                        solves += 1
                        success_buffer.add(ep_obs_traj[i], ep_act_traj[i], gamma = gamma)
                    ep_obs_traj[i].clear()
                    ep_act_traj[i].clear()

                curr_obs = next_obs

            stack_nt = lambda xs: rearrange(stack(xs), 't n -> n t')
            gae = calc_gae(
                stack_nt(rew_l), stack_nt(val_l),
                next_values = stack_nt(next_val_l), terminated = stack_nt(term_l), truncated = stack_nt(trunc_l),
                gamma = gamma, lam = lam, use_accelerated = False, return_advantages = True
            )

        batch = RolloutBatch(
            obs = rearrange(stack(obs_l), 't n d -> (t n) d'),
            actions = rearrange(stack(act_l), 't n d -> (t n) d'),
            log_probs = rearrange(stack(logp_l), 't n -> (t n)'),
            returns = rearrange(gae.returns, 'n t -> (t n)'),
            advantages = z_score(rearrange(gae.advantages, 'n t -> (t n)'), eps = 0.05 ** 2),
        )
        return curr_obs, batch, solves

    def update_policy(batch: RolloutBatch) -> tuple[float, float, float]:
        last_pg = last_vf = last_ent = 0.

        for _ in range(epochs):
            for idx in torch.randperm(len(batch.obs), device = device).split(minibatch_size):
                dist = actor(batch.obs[idx])
                new_logp = dist.log_prob(batch.actions[idx]).sum(dim = -1)
                entropy = dist.entropy().sum(dim = -1).mean()

                pg_loss = hpo_actor_loss(
                    new_logp, batch.log_probs[idx], batch.advantages[idx],
                    eps_clip = eps_clip, target_scale = target_scale, normalize_advantages = False
                ).mean()

                vf_loss = F.mse_loss(value_of(batch.obs[idx]), batch.returns[idx])
                loss = pg_loss + 0.5 * vf_loss - ent_coef * entropy + action_l2 * dist.mean.square().mean()

                if len(success_buffer) > 0 and sil_coef > 0.:
                    sil_obs, sil_act, sil_ret = success_buffer.sample(sil_batch_size)
                    sil_dist = actor(sil_obs)
                    sil_loss = ((-sil_dist.log_prob(sil_act).sum(dim = -1) + 4. * (sil_dist.mean - sil_act).square().sum(dim = -1)) * sil_ret).mean()
                    loss = loss + sil_coef * sil_loss + 0.5 * F.mse_loss(value_of(sil_obs), sil_ret)

                for opt in (opt_actor, opt_critic):
                    opt.zero_grad()
                loss.backward()
                for net in (actor, critic):
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                for opt in (opt_actor, opt_critic):
                    opt.step()

                last_pg, last_vf, last_ent = float(pg_loss.item()), float(vf_loss.item()), float(entropy.item())

        return last_pg, last_vf, last_ent

    # main loop

    curr_obs, _ = vec_env.reset(seed = seed)
    curr_obs = np.asarray(curr_obs, dtype = np.float32)

    total_env_steps = total_solves = target_hits = 0
    best_native_sr = -1.
    start_time = time.time()

    print(f'[init] SurRoL Needle-Pick-and-Pierce | SGSWrapper + MultiprocessingVecEnv + x_ppo HPO | envs={num_envs} bank={len(configs)}', flush = True)

    try:
        for upd in range(1, updates + 1):
            curr_obs, batch, new_solves = collect_rollout(curr_obs)
            pg_loss, vf_loss, entropy = update_policy(batch)

            total_env_steps += rollout_steps * num_envs
            total_solves += new_solves

            rates = vec_env.success_rates.cpu().numpy()
            probs = vec_env.probs.cpu().numpy()
            frontier = difficulty_frontier(
                vec_env.success_rates, vec_env.counts, difficulty,
                frontier_mask = frontier_mask, threshold = 0.30, min_count = 2, kernel = 3, fallback = fallback_diff
            )

            pierce_sr, pick_sr, sgs_nat_sr = (masked_nanmean(rates, m) for m in (pierce_mask, pick_mask, native_mask))
            nat_prob = float(probs[native_mask].sum())
            roll_sr = float(np.mean(recent_successes)) if recent_successes else 0.
            elapsed_min = (time.time() - start_time) / 60.

            header = f'upd {upd:4d} | steps {total_env_steps:7d} ({elapsed_min:4.1f}m)'
            sgs_str = (
                f'sgs f*={frontier:.3f} roll={roll_sr * 100:4.1f}% '
                f'[pierce={pierce_sr * 100:4.1f}% pick={pick_sr * 100:4.1f}% nat={sgs_nat_sr * 100:4.1f}%'
            )

            if upd == 1 or divisible_by(upd, eval_every) or upd == updates:
                eval_seed = 777_777 + seed
                det_stats, stoch_stats = (evaluate_actor(actor, eval_env, episodes = eval_episodes, max_steps = max_episode_steps, seed = eval_seed, deterministic = d) for d in (True, False))
                nat_det_sr, nat_stoch_sr = det_stats.success_rate(1.), stoch_stats.success_rate(1.)

                ckpt = dict(
                    upd = upd, steps = total_env_steps, actor = actor.state_dict(), critic = critic.state_dict(),
                    actor_cfg = dict(obs_dim = OBS_DIM, act_dim = ACT_DIM, dim = actor_dim, depth = actor_depth),
                    critic_cfg = dict(obs_dim = OBS_DIM, dim = critic_dim, depth = critic_depth),
                    native_det_sr = nat_det_sr, native_stoch_sr = nat_stoch_sr, frontier = frontier
                )
                torch.save(ckpt, out_path / 'latest.pt')

                if nat_det_sr >= best_native_sr:
                    best_native_sr = nat_det_sr
                    torch.save(ckpt, out_path / 'best.pt')

                if upd == 1 or divisible_by(upd, render_every) or upd == updates or nat_det_sr >= target_native_sr:
                    record_actor_video(
                        actor, eval_env, out_path / 'latest_native_eval.mp4',
                        episodes = 1 if nat_det_sr == 0. else min(8, eval_episodes),
                        max_steps = max_episode_steps, seed = eval_seed,
                        deterministic = True, save_gif = True, contact_sheet_frames = 6, success_threshold = 1.
                    )

                rec = dict(
                    upd = upd, steps = total_env_steps, elapsed_min = round(elapsed_min, 2),
                    native_det_sr = round(nat_det_sr, 4), native_stoch_sr = round(nat_stoch_sr, 4), best_native_sr = round(best_native_sr, 4),
                    frontier = round(frontier, 4), rollout_sr = round(roll_sr, 4), pierce_sr = round(pierce_sr, 4),
                    pick_sr = round(pick_sr, 4), sgs_nat_sr = round(sgs_nat_sr, 4), nat_prob = round(nat_prob, 4),
                    total_solves = total_solves, pg_loss = round(pg_loss, 5), vf_loss = round(vf_loss, 5), entropy = round(entropy, 4)
                )
                with log_jsonl.open('a') as f:
                    f.write(json.dumps(rec) + '\n')

                print(f'{header} | native det={nat_det_sr * 100:5.1f}% stoch={nat_stoch_sr * 100:5.1f}% best={best_native_sr * 100:5.1f}% | {sgs_str} p_nat={nat_prob:.2f}] | solves={total_solves}', flush = True)

                target_hits = (target_hits + 1) if nat_det_sr >= target_native_sr else 0
                if target_hits >= patience_target_evals:
                    print(f'[early stop] >= {target_native_sr * 100:.1f}% native det for {target_hits} evals', flush = True)
                    break

            elif divisible_by(upd, 5):
                print(f'{header} | {sgs_str}] | solves={total_solves} ent={entropy:.2f}', flush = True)
    finally:
        vec_env.close()
        eval_env.close()

    print(f'[done] best native det: {best_native_sr * 100:.1f}% | saved to {out_path}', flush = True)

# cli

def evaluate(
    *,
    checkpoint: str = 'experiments/needle_pierce/best.pt',
    episodes: int = 32, max_episode_steps: int = 80, sim_substeps: int = 20,
    deterministic: bool = True, seed: int = 12345, video: str | None = None, save_gif: bool = True
):
    ckpt = torch.load(checkpoint, map_location = 'cpu', weights_only = False)
    actor = Actor(**ckpt.get('actor_cfg', dict(obs_dim = OBS_DIM, act_dim = ACT_DIM, dim = 256, depth = 4)))
    load_actor_weights(actor, ckpt['actor'])

    env = NeedlePierceEnv(max_episode_steps = max_episode_steps, sim_substeps = sim_substeps, seed = seed)
    try:
        stats = evaluate_actor(
            actor, env, episodes = episodes, max_steps = max_episode_steps, seed = seed,
            deterministic = deterministic, video_path = video, video_episodes = 1,
            save_gif = save_gif, contact_sheet_frames = 6, video_select = 'first'
        )
        print(f'[eval] checkpoint={checkpoint} | episodes={episodes} | success={stats.success_rate(1.) * 100:.1f}% | mean_steps={stats.lengths.mean().item():.1f}', flush = True)
        if exists(stats.video_path):
            print(f'[video] saved {stats.video_path}', flush = True)
    finally:
        env.close()

def oracle(*, episodes: int = 10, max_episode_steps: int = 80, sim_substeps: int = 20, seed: int = 0, video: str | None = None):
    env = NeedlePierceEnv(max_episode_steps = max_episode_steps, sim_substeps = sim_substeps, seed = seed)
    try:
        # verify the solid skin wall physically blocks off-hole stabbing

        skin_yaw = np.deg2rad(108.)
        normal, _ = yaw_axes(skin_yaw)
        wall_mid = np.array([2.78, 0.115, 3.48]) - 0.025 * normal + rot_z(skin_yaw) @ (NEEDLE_MID_LOCAL - NEEDLE_TIP_LOCAL)
        env.reset(options = dict(reset_to_state = ResetState(2.78, 0.115, 3.535, skin_yaw, wall_mid, skin_yaw, wall_mid, skin_yaw, True).to_array()))

        max_dn, wall_succ = -1., False
        for _ in range(15):
            _, _, _, _, info = env.step(np.array([normal[0] * 0.5, normal[1] * 0.5, 0., 0., -1.], dtype = np.float32))
            max_dn = max(max_dn, info['tip_dn'])
            wall_succ = wall_succ or bool(info['is_success'])

        print(f'[check] solid skin blocking: max_dn={max_dn:+.4f} (< 0.01) | succ={wall_succ}')

        stage = {}
        stats = evaluate_actor(
            lambda _obs: env.oracle_action(stage), env, episodes = episodes, max_steps = max_episode_steps,
            seed = seed, video_path = video, save_gif = exists(video), on_episode = lambda _: stage.clear(), verbose = True
        )
        solved = int(stats.returns.sum().item())
        print(f'[oracle] {stats.success_rate(1.) * 100:.1f}% ({solved}/{episodes}) solved | mean_steps={stats.lengths.mean().item():.1f}')
    finally:
        env.close()

if __name__ == '__main__':
    fire.Fire(dict(train = train, evaluate = evaluate, oracle = oracle))
