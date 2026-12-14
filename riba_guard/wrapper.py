"""Policy-agnostic 3-line GuardedPolicy wrapper for VLA action-chunk policies."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from riba_guard.flywheel import FailureRecorder
from riba_guard.recovery import RecoveryConfig, RecoveryController
from riba_guard.watchdog import FailureWatchdog


@dataclass
class GuardStatus:
    """Structured per-step status emitted by `GuardedPolicy`."""

    state: str
    step: int
    action: np.ndarray
    triggered: bool
    reason: str
    recovery_mode: str | None
    retries_used: int
    should_halt: bool
    wrist_tilt_deg: float
    scores: dict[str, float] = field(default_factory=dict)
    bundle_path: Path | None = None


def _default_extract_proprio(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None]:
    """Extract `(eef_pos, eef_quat, gripper_qpos, rgb_frame)` from standard LIBERO/LeRobot/generic dicts."""
    if "robot_state" in obs:
        rs = obs["robot_state"]
        eef_pos = np.asarray(rs["eef"]["pos"], dtype=np.float32).reshape(-1)[:3]
        eef_quat = np.asarray(rs["eef"]["quat"], dtype=np.float32).reshape(-1)[:4]
        gq = np.asarray(rs["gripper"]["qpos"], dtype=np.float32).reshape(-1)[:2]
        frame = None
        if "pixels" in obs and isinstance(obs["pixels"], dict) and obs["pixels"]:
            img = np.asarray(next(iter(obs["pixels"].values())))
            if img.ndim == 4:
                img = img[0]
            if img.ndim == 3:
                frame = np.ascontiguousarray(img[::-1, ::-1])
        return eef_pos, eef_quat, gq, frame

    eef_pos = np.asarray(obs.get("eef_pos", np.zeros(3)), dtype=np.float32).reshape(-1)[:3]
    eef_quat = np.asarray(obs["eef_quat"], dtype=np.float32).reshape(-1)[:4] if "eef_quat" in obs else None
    gq = np.asarray(obs.get("gripper_qpos", np.array([0.04, -0.04])), dtype=np.float32).reshape(-1)[:2]
    frame = obs.get("frame")
    return eef_pos, eef_quat, gq, frame


def _to_numpy_chunk(raw_out: Any) -> np.ndarray:
    if hasattr(raw_out, "detach"):
        arr = raw_out.detach().to("cpu").float().numpy()
    else:
        arr = np.asarray(raw_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr[None, :]
    return np.asarray(arr, dtype=np.float32)


class GuardedPolicy:
    """Drop-in runtime safety wrapper adding Watchdog, 6-DOF Recovery, Tier-2 Safe Halt & Flywheel."""

    def __init__(
        self,
        policy: Any | None = None,
        *,
        watchdog: FailureWatchdog | None = None,
        watchdog_dir: str | Path | None = None,
        recovery_config: RecoveryConfig | None = None,
        bundle_dir: str | Path = "outputs/failure_bundles",
        enable_safe_halt: bool = True,
        enable_flywheel: bool = True,
        n_action_steps: int = 10,
        proprio_extractor: Callable[[dict[str, Any]], tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None]] | None = None,
    ) -> None:
        self.policy = policy
        if watchdog is not None:
            self.watchdog = watchdog
        elif watchdog_dir is not None and Path(watchdog_dir).exists():
            self.watchdog = FailureWatchdog.load(watchdog_dir)
        else:
            self.watchdog = FailureWatchdog.with_default_thresholds()

        rc_cfg = recovery_config or RecoveryConfig(enable_safe_halt=bool(enable_safe_halt))
        if enable_safe_halt and recovery_config is None:
            rc_cfg.enable_safe_halt = True
        self.recovery = RecoveryController(rc_cfg)
        self.recorder = FailureRecorder(bundle_dir) if enable_flywheel else None
        self.n_action_steps = int(n_action_steps)
        self._extract_proprio = proprio_extractor or _default_extract_proprio

        self._step_idx: int = 0
        self._task_id: int = 0
        self._pending_actions: np.ndarray | None = None
        self._pending_cursor: int = 0
        self._last_action: np.ndarray | None = None
        self._last_triggered: bool = False
        self._last_reason: str = "ok"
        self._episode_counter: int = 0

    def reset(self, init_obs: dict[str, Any] | None = None, *, task_id: int = 0) -> None:
        self._step_idx = 0
        self._task_id = int(task_id)
        self._pending_actions = None
        self._pending_cursor = 0
        self._last_action = None
        self._last_triggered = False
        self._last_reason = "ok"
        self.watchdog.config.cooldown_steps = self.recovery.config.cooldown_steps
        self.watchdog.reset(self._task_id)
        if self.recorder is not None:
            self.recorder.reset()
        if init_obs is not None:
            eef_pos, eef_quat, gq, _ = self._extract_proprio(init_obs)
            self.recovery.reset(eef_pos, eef_quat)
            self.recovery.record_observation(eef_pos, gq, last_action=None)
        else:
            self.recovery.reset(np.zeros(3, dtype=np.float64), None)

    def _predict_policy_chunk(self, obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray | None]:
        if self.policy is None:
            raise ValueError("No policy provided; pass action_chunk explicitly to step().")
        llmd_feat = obs.get("llmd_feat") if isinstance(obs, dict) else None
        if hasattr(self.policy, "predict_action_chunk"):
            out = self.policy.predict_action_chunk(obs)
        elif hasattr(self.policy, "select_action"):
            out = self.policy.select_action(obs)
        elif callable(self.policy):
            out = self.policy(obs)
        else:
            raise TypeError(f"Unsupported policy interface: {type(self.policy)!r}")
        if isinstance(out, tuple) and len(out) == 2:
            chunk_raw, llmd_feat = out
            return _to_numpy_chunk(chunk_raw), llmd_feat
        return _to_numpy_chunk(out), llmd_feat

    def select_action(
        self,
        obs: dict[str, Any],
        *,
        task_id: int | None = None,
        action_chunk: np.ndarray | None = None,
        llmd_feat: np.ndarray | None = None,
    ) -> tuple[np.ndarray, GuardStatus]:
        """Select safe action for the current observation, running Watchdog & 6-DOF Recovery."""
        if task_id is not None:
            self._task_id = int(task_id)
        if self._step_idx == 0 and self.recovery._init_eef_pos is None:
            self.reset(obs, task_id=self._task_id)
        elif self._step_idx == 0 and np.allclose(self.recovery._init_eef_pos, 0.0):
            eef_pos, eef_quat, gq, _ = self._extract_proprio(obs)
            self.recovery.reset(eef_pos, eef_quat)
            self.recovery.record_observation(eef_pos, gq, last_action=None)

        eef_pos, eef_quat, _, _ = self._extract_proprio(obs)
        self._last_triggered = False
        self._last_reason = "ok"

        override = self.recovery.step_action(self._step_idx, eef_pos, self.watchdog, curr_eef_quat=eef_quat)
        if override is not None:
            self._pending_actions = None
            self._pending_cursor = 0
            action = np.asarray(override, dtype=np.float32)
        else:
            if action_chunk is not None or self._pending_actions is None or self._pending_cursor >= len(self._pending_actions):
                if action_chunk is not None:
                    chunk_np = _to_numpy_chunk(action_chunk)
                else:
                    chunk_np, policy_feat = self._predict_policy_chunk(obs)
                    if llmd_feat is None:
                        llmd_feat = policy_feat

                dec = self.watchdog.update_chunk(self._step_idx, chunk_np, llmd_feat, task_id=self._task_id)
                if dec.triggered:
                    self._last_triggered = True
                    self._last_reason = dec.reason
                    armed = self.recovery.start_recovery(self._step_idx, dec.reason, eef_pos, curr_eef_quat=eef_quat)
                    if armed and self.recorder is not None:
                        self.recorder.mark_incident()
                    armed_act = self.recovery.step_action(self._step_idx, eef_pos, self.watchdog, curr_eef_quat=eef_quat)
                    if armed_act is not None:
                        self._pending_actions = None
                        self._pending_cursor = 0
                        action = np.asarray(armed_act, dtype=np.float32)
                    else:
                        self._pending_actions = chunk_np[: min(self.n_action_steps, len(chunk_np))]
                        action = np.asarray(self._pending_actions[0], dtype=np.float32)
                        self._pending_cursor = 1
                else:
                    self._pending_actions = chunk_np[: min(self.n_action_steps, len(chunk_np))]
                    action = np.asarray(self._pending_actions[0], dtype=np.float32)
                    self._pending_cursor = 1
            else:
                action = np.asarray(self._pending_actions[self._pending_cursor], dtype=np.float32)
                self._pending_cursor += 1

        self._last_action = action.copy()
        tilt = self.recovery.wrist_tilt_deg(eef_quat)
        mode = (
            self.recovery._active_event.mode
            if self.recovery._active_event is not None
            else ("SAFE_HALT" if self.recovery.is_halted else None)
        )
        status = GuardStatus(
            state=self.recovery.state,
            step=self._step_idx,
            action=action,
            triggered=self._last_triggered,
            reason=self._last_reason,
            recovery_mode=mode,
            retries_used=self.recovery.retries_used,
            should_halt=self.recovery.is_halted,
            wrist_tilt_deg=round(tilt, 1),
            scores=dict(self.watchdog._latest_scores),
        )
        return action, status

    def observe_step(
        self,
        next_obs: dict[str, Any],
        *,
        action: np.ndarray | None = None,
        done: bool = False,
        success: bool = False,
        episode_id: str | None = None,
    ) -> GuardStatus:
        """Update kinematics, flywheel buffer, and export bundle if SAFE_HALT or failed after retries."""
        act = self._last_action if action is None else np.asarray(action, dtype=np.float32)
        if act is None:
            act = np.zeros(7, dtype=np.float32)
        eef_pos, eef_quat, gq, frame = self._extract_proprio(next_obs)
        self.recovery.record_observation(eef_pos, gq, last_action=act)
        if not self.recovery.is_recovering and not self.recovery.is_halted:
            self.watchdog.update_step(self._step_idx, act, eef_pos, gq)

        tilt = self.recovery.wrist_tilt_deg(eef_quat)
        state_lbl = f"ALERT [{self._last_reason}]" if self._last_triggered else self.recovery.state
        if self.recorder is not None:
            self.recorder.record_step(
                step=self._step_idx,
                eef_pos=eef_pos,
                eef_quat=eef_quat,
                gripper_qpos=gq,
                action=act,
                wrist_tilt_deg=tilt,
                state=state_lbl,
                scores=self.watchdog._latest_scores,
                frame=frame,
            )

        bundle_path: Path | None = None
        should_halt = self.recovery.is_halted
        if (done or should_halt) and self.recorder is not None:
            self._episode_counter += 1
            ep_id = episode_id or f"task_{self._task_id}_ep_{self._episode_counter:03d}"
            bundle_path = self.recorder.export_bundle(
                ep_id,
                success=bool(success),
                halted=should_halt,
                events=self.recovery.events,
                extra_meta={"task_id": self._task_id, "final_step": self._step_idx},
            )

        mode = (
            self.recovery._active_event.mode
            if self.recovery._active_event is not None
            else ("SAFE_HALT" if self.recovery.is_halted else None)
        )
        status = GuardStatus(
            state="SUCCESS" if success else self.recovery.state,
            step=self._step_idx,
            action=act,
            triggered=self._last_triggered,
            reason=self._last_reason,
            recovery_mode=mode,
            retries_used=self.recovery.retries_used,
            should_halt=should_halt,
            wrist_tilt_deg=round(tilt, 1),
            scores=dict(self.watchdog._latest_scores),
            bundle_path=bundle_path,
        )
        self._step_idx += 1
        return status

    def step(
        self,
        obs: dict[str, Any],
        *,
        action_chunk: np.ndarray | None = None,
        llmd_feat: np.ndarray | None = None,
        task_id: int | None = None,
    ) -> tuple[np.ndarray, GuardStatus]:
        """Single-step alias to `select_action(...)` when observations are observed afterward."""
        return self.select_action(obs, task_id=task_id, action_chunk=action_chunk, llmd_feat=llmd_feat)
