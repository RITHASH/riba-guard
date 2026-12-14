"""Closed-loop 6-DOF Autonomous Recovery Controller + Tier-2 SAFE_HALT."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from riba_guard.watchdog import FailureWatchdog


def _normalize_quat(quat_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(quat_xyzw, dtype=np.float64).copy()
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_angle_deg(q1_xyzw: np.ndarray, q2_xyzw: np.ndarray) -> float:
    """Return SO(3) geodesic angular distance in degrees between two xyzw quaternions."""
    a = _normalize_quat(q1_xyzw)
    b = _normalize_quat(q2_xyzw)
    dot = min(1.0, max(-1.0, abs(float(np.dot(a, b)))))
    return float(np.degrees(2.0 * np.arccos(dot)))


@dataclass
class RecoveryConfig:
    """Configuration for closed-loop 6-DOF recovery and Tier-2 SAFE_HALT."""

    max_retries: int = 2
    lift_height: float = 0.14
    z_ceiling_offset_empty: float = 0.04
    z_ceiling_offset_hold: float = 0.05

    kp_pos: float = 25.0
    max_delta_pos: float = 0.75

    kp_rot: float = 6.0
    max_delta_rot_empty: float = 0.80
    max_delta_rot_hold: float = 0.35

    max_lift_steps: int = 14
    max_retreat_steps: int = 18

    hold_retreat_dist_xy: float = 0.14
    empty_retry1_lateral_offset: float = 0.06
    empty_retry2_lateral_offset: float = -0.08
    hold_retry1_lateral_offset: float = 0.05
    hold_retry2_lateral_offset: float = -0.07
    xy_bound_x_half: float = 0.35
    xy_bound_y_half: float = 0.38

    lift_tol: float = 0.012
    arrival_tol: float = 0.015
    rot_tol_deg: float = 5.0

    holding_width_min: float = 0.007
    holding_width_max: float = 0.072
    holding_cmd_min: float = 0.2
    cooldown_steps: int = 80
    history_maxlen: int = 120

    # Optional Best-of-K handoff
    best_of_k_handoff: int = 1
    best_of_k_replans: int = 3
    bok_smooth_weight: float = 0.05

    # Tier-2 SAFE_HALT after max_retries exhausted
    enable_safe_halt: bool = False
    safe_halt_lift_steps: int = 12
    safe_halt_max_drot: float = 0.35


@dataclass
class RecoveryEvent:
    """Telemetry record for one Tier-1 recovery or Tier-2 SAFE_HALT intervention."""

    retry_idx: int
    trigger_step: int
    reason: str
    mode: str  # "EMPTY_RETREAT" | "HOLD_LIFT_RETREAT" | "SAFE_HALT"
    holding_object: bool
    start_step: int
    end_step: int = -1
    trigger_eef: list[float] = field(default_factory=list)
    target_lift_z: float = 0.0
    target_retreat_xy: list[float] = field(default_factory=list)
    wrist_deg_before: float = 0.0
    wrist_deg_after: float = 0.0


class RecoveryController:
    """Closed-loop 6-DOF EEF recovery state machine with grasp preservation and Tier-2 SAFE_HALT."""

    MONITORING = "MONITORING"
    LIFT_CLEARANCE = "LIFT_CLEARANCE"
    RETREAT_WP = "RETREAT_WP"
    SAFE_HALT_LIFT = "SAFE_HALT_LIFT"
    SAFE_HALTED = "SAFE_HALTED"

    def __init__(self, config: RecoveryConfig | None = None) -> None:
        self.config = config or RecoveryConfig()
        self.state: str = self.MONITORING
        self.retries_used: int = 0
        self.events: list[RecoveryEvent] = []

        self._init_eef_pos: np.ndarray | None = None
        self._init_eef_quat: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._eef_buffer: deque[np.ndarray] = deque(maxlen=self.config.history_maxlen)
        self._width_buffer: deque[float] = deque(maxlen=10)
        self._grip_cmd_buffer: deque[float] = deque(maxlen=10)

        self._active_event: RecoveryEvent | None = None
        self._phase_steps: int = 0
        self._target_z: float = 0.0
        self._target_xy: np.ndarray = np.zeros(2, dtype=np.float64)
        self._grip_cmd: float = -1.0
        self._max_drot: float = self.config.max_delta_rot_empty
        self._just_resumed: bool = False

    def reset(self, init_eef_pos: np.ndarray, init_eef_quat: np.ndarray | None = None) -> None:
        self.state = self.MONITORING
        self.retries_used = 0
        self.events = []
        self._init_eef_pos = np.asarray(init_eef_pos, dtype=np.float64).copy()
        self._init_eef_quat = (
            _normalize_quat(init_eef_quat) if init_eef_quat is not None else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        )
        self._eef_buffer = deque([self._init_eef_pos.copy()], maxlen=self.config.history_maxlen)
        self._width_buffer = deque(maxlen=10)
        self._grip_cmd_buffer = deque(maxlen=10)
        self._active_event = None
        self._phase_steps = 0
        self._target_z = float(self._init_eef_pos[2])
        self._target_xy = self._init_eef_pos[:2].copy()
        self._grip_cmd = -1.0
        self._max_drot = self.config.max_delta_rot_empty
        self._just_resumed = False

    @property
    def is_recovering(self) -> bool:
        return self.state in (self.LIFT_CLEARANCE, self.RETREAT_WP, self.SAFE_HALT_LIFT)

    @property
    def is_halted(self) -> bool:
        return self.state == self.SAFE_HALTED

    def wrist_tilt_deg(self, curr_eef_quat: np.ndarray | None) -> float:
        if curr_eef_quat is None:
            return 0.0
        return quat_angle_deg(curr_eef_quat, self._init_eef_quat)

    def record_observation(self, eef_pos: np.ndarray, gripper_qpos: np.ndarray, last_action: np.ndarray | None = None) -> None:
        pos = np.asarray(eef_pos, dtype=np.float64).copy()
        if self._init_eef_pos is None:
            self._init_eef_pos = pos.copy()
        self._eef_buffer.append(pos)
        gq = np.asarray(gripper_qpos, dtype=np.float64)
        width = float(gq[0] - gq[1]) if len(gq) >= 2 else float(gq[0])
        self._width_buffer.append(width)
        if last_action is not None and len(last_action) >= 7:
            self._grip_cmd_buffer.append(float(last_action[6]))

    def classify_holding(self) -> bool:
        if not self._width_buffer or not self._grip_cmd_buffer:
            return False
        recent_w = list(self._width_buffer)[-6:]
        recent_cmd = list(self._grip_cmd_buffer)[-6:]
        curr_w = float(recent_w[-1])
        med_w = float(np.median(recent_w))
        med_cmd = float(np.median(recent_cmd))
        close_cnt = sum(1 for c in recent_cmd if c > self.config.holding_cmd_min)
        closing = (med_cmd > self.config.holding_cmd_min) or (close_cnt >= 3)
        return (
            closing
            and (self.config.holding_width_min <= curr_w <= self.config.holding_width_max)
            and (self.config.holding_width_min <= med_w <= self.config.holding_width_max)
        )

    def _compute_drot(self, curr_eef_quat: np.ndarray | None, max_drot: float) -> tuple[np.ndarray, float]:
        if curr_eef_quat is None:
            return np.zeros(3, dtype=np.float64), 0.0
        r_curr = Rotation.from_quat(_normalize_quat(curr_eef_quat))
        r_targ = Rotation.from_quat(self._init_eef_quat)
        rotvec_world = (r_targ * r_curr.inv()).as_rotvec()
        ang_deg = float(np.degrees(np.linalg.norm(rotvec_world)))
        drot = np.clip(self.config.kp_rot * rotvec_world, -max_drot, max_drot)
        return drot, ang_deg

    def _select_retreat_xy(self, curr_xy: np.ndarray, retry_idx: int, *, holding: bool = False) -> np.ndarray:
        """Retreat toward policy home-hover manifold with deterministic lateral offset."""
        assert self._init_eef_pos is not None
        init_xy = self._init_eef_pos[:2]
        delta_init = init_xy - curr_xy
        dist_init = float(np.linalg.norm(delta_init))

        if holding:
            pull = min(self.config.hold_retreat_dist_xy, dist_init)
            base_xy = curr_xy + pull * (delta_init / dist_init) if dist_init > 1e-6 else init_xy.copy()
            lat_offset = (
                self.config.hold_retry1_lateral_offset if retry_idx == 1 else self.config.hold_retry2_lateral_offset
            )
        else:
            base_xy = init_xy.copy()
            lat_offset = (
                self.config.empty_retry1_lateral_offset if retry_idx == 1 else self.config.empty_retry2_lateral_offset
            )

        if dist_init > 1e-6:
            u = delta_init / dist_init
            perp = np.array([-u[1], u[0]], dtype=np.float64)
        else:
            perp = np.array([0.0, 1.0], dtype=np.float64)

        raw_target = base_xy + lat_offset * perp
        clamped_x = float(np.clip(raw_target[0], init_xy[0] - self.config.xy_bound_x_half, init_xy[0] + self.config.xy_bound_x_half))
        clamped_y = float(np.clip(raw_target[1], init_xy[1] - self.config.xy_bound_y_half, init_xy[1] + self.config.xy_bound_y_half))
        return np.array([clamped_x, clamped_y], dtype=np.float64)

    def start_recovery(
        self,
        step: int,
        reason: str,
        curr_eef_pos: np.ndarray,
        curr_eef_quat: np.ndarray | None = None,
    ) -> bool:
        """Arm Tier-1 6-DOF recovery or Tier-2 SAFE_HALT if retries are exhausted."""
        if self.is_recovering or self.is_halted:
            return False

        assert self._init_eef_pos is not None
        curr_pos = np.asarray(curr_eef_pos, dtype=np.float64)
        wrist_before = self.wrist_tilt_deg(curr_eef_quat)

        if self.retries_used >= self.config.max_retries:
            if not self.config.enable_safe_halt:
                return False
            holding = self.classify_holding()
            self._grip_cmd = 1.0 if holding else -1.0
            self._max_drot = self.config.safe_halt_max_drot
            z_ceiling = float(self._init_eef_pos[2]) + self.config.z_ceiling_offset_hold
            self._target_z = min(float(curr_pos[2]) + self.config.lift_height, z_ceiling)
            self._target_xy = curr_pos[:2].copy()
            self.state = self.SAFE_HALT_LIFT
            self._phase_steps = 0
            self._just_resumed = False
            self._active_event = RecoveryEvent(
                retry_idx=self.retries_used + 1,
                trigger_step=int(step),
                reason=str(reason),
                mode="SAFE_HALT",
                holding_object=bool(holding),
                start_step=int(step),
                trigger_eef=[round(float(v), 4) for v in curr_pos],
                target_lift_z=round(float(self._target_z), 4),
                target_retreat_xy=[round(float(v), 4) for v in self._target_xy],
                wrist_deg_before=round(wrist_before, 1),
            )
            return True

        self.retries_used += 1
        retry_idx = self.retries_used
        holding = self.classify_holding()
        mode = "HOLD_LIFT_RETREAT" if holding else "EMPTY_RETREAT"

        self._grip_cmd = 1.0 if holding else -1.0
        self._max_drot = self.config.max_delta_rot_hold if holding else self.config.max_delta_rot_empty
        z_offset = self.config.z_ceiling_offset_hold if holding else self.config.z_ceiling_offset_empty
        z_ceiling = float(self._init_eef_pos[2]) + z_offset
        self._target_z = min(float(curr_pos[2]) + self.config.lift_height, z_ceiling)
        self._target_xy = self._select_retreat_xy(curr_pos[:2], retry_idx, holding=holding)

        self.state = self.LIFT_CLEARANCE
        self._phase_steps = 0
        self._just_resumed = False
        self._active_event = RecoveryEvent(
            retry_idx=retry_idx,
            trigger_step=int(step),
            reason=str(reason),
            mode=mode,
            holding_object=bool(holding),
            start_step=int(step),
            trigger_eef=[round(float(v), 4) for v in curr_pos],
            target_lift_z=round(float(self._target_z), 4),
            target_retreat_xy=[round(float(v), 4) for v in self._target_xy],
            wrist_deg_before=round(wrist_before, 1),
        )
        return True

    def step_action(
        self,
        step: int,
        curr_eef_pos: np.ndarray,
        watchdog: FailureWatchdog,
        curr_eef_quat: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Return `(7,)` recovery/halt delta action if active, else None."""
        action = np.zeros(7, dtype=np.float32)
        action[6] = np.float32(self._grip_cmd)

        if self.state == self.SAFE_HALTED:
            return action

        if not self.is_recovering:
            return None

        curr = np.asarray(curr_eef_pos, dtype=np.float64)
        drot, ang_deg = self._compute_drot(curr_eef_quat, self._max_drot)

        if self.state == self.SAFE_HALT_LIFT:
            z_err = self._target_z - float(curr[2])
            if z_err <= self.config.lift_tol or self._phase_steps >= self.config.safe_halt_lift_steps:
                self.state = self.SAFE_HALTED
                self._phase_steps = 0
                if self._active_event is not None:
                    self._active_event.end_step = int(step)
                    self._active_event.wrist_deg_after = round(ang_deg, 1)
                    self.events.append(self._active_event)
                    self._active_event = None
                return action
            dz = float(np.clip(self.config.kp_pos * z_err, -self.config.max_delta_pos, self.config.max_delta_pos))
            action[2] = np.float32(dz)
            action[3:6] = drot.astype(np.float32)
            self._phase_steps += 1
            return action

        if self.state == self.LIFT_CLEARANCE:
            z_err = self._target_z - float(curr[2])
            if z_err <= self.config.lift_tol or self._phase_steps >= self.config.max_lift_steps:
                self.state = self.RETREAT_WP
                self._phase_steps = 0
            else:
                dz = float(np.clip(self.config.kp_pos * z_err, -self.config.max_delta_pos, self.config.max_delta_pos))
                action[2] = np.float32(dz)
                action[3:6] = drot.astype(np.float32)
                self._phase_steps += 1
                return action

        if self.state == self.RETREAT_WP:
            xy_err = self._target_xy - curr[:2]
            z_err = self._target_z - float(curr[2])
            rot_ok = (curr_eef_quat is None) or (self._active_event is not None and self._active_event.holding_object) or (ang_deg <= self.config.rot_tol_deg)
            pos_ok = (float(np.linalg.norm(xy_err)) <= self.config.arrival_tol) and (abs(z_err) <= self.config.lift_tol)
            if (pos_ok and rot_ok) or (self._phase_steps >= self.config.max_retreat_steps):
                self.state = self.MONITORING
                self._phase_steps = 0
                self._just_resumed = True
                if self._active_event is not None:
                    self._active_event.end_step = int(step)
                    self._active_event.wrist_deg_after = round(ang_deg, 1)
                    self.events.append(self._active_event)
                    self._active_event = None
                watchdog.reset_transient_state(current_step=int(step), cooldown_steps=self.config.cooldown_steps)
                return None

            dxy = np.clip(self.config.kp_pos * xy_err, -self.config.max_delta_pos, self.config.max_delta_pos)
            dz = np.clip(self.config.kp_pos * z_err, -self.config.max_delta_pos, self.config.max_delta_pos)
            action[0] = np.float32(dxy[0])
            action[1] = np.float32(dxy[1])
            action[2] = np.float32(dz)
            action[3:6] = drot.astype(np.float32)
            self._phase_steps += 1
            return action

        return None
