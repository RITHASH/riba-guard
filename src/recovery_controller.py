"""LIBERO RolloutCallbacks adapter wrapping `riba_guard.recovery` + `FailureRecorder`."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from src.smolvla_runner import RolloutCallbacks, _extract_proprio_step, _extract_vis_frame
from src.watchdog import FailureWatchdog
from riba_guard.flywheel import FailureRecorder
from riba_guard.recovery import (  # noqa: F401
    RecoveryConfig,
    RecoveryController,
    RecoveryEvent,
    _normalize_quat,
    quat_angle_deg as _quat_ang_deg,
)


class GuardedRolloutManager:
    """Wires `FailureWatchdog` + `RecoveryController` (+ optional `FailureRecorder`) into `SmolVLALiberoRunner`."""

    def __init__(
        self,
        watchdog: FailureWatchdog,
        recovery: RecoveryController | None = None,
        recorder: FailureRecorder | None = None,
        episode_id: str | None = None,
    ) -> None:
        self.watchdog = watchdog
        self.recovery = recovery or RecoveryController()
        self.recorder = recorder
        self.episode_id = episode_id
        self.task_id: int = 0
        self.step_labels: list[str] = []
        self.step_telemetry: list[dict[str, Any]] = []
        self._pending_alert_label: str | None = None
        self._post_recovery_bok_left: int = 0
        self._last_action_vec: np.ndarray | None = None
        self.bok_logs: list[dict[str, Any]] = []
        self.bundle_path: Path | None = None

    def build_callbacks(self) -> RolloutCallbacks:
        return RolloutCallbacks(
            on_episode_start=self._on_episode_start,
            get_override_action=self._get_override_action,
            on_chunk_predicted=self._on_chunk_predicted,
            on_step_executed=self._on_step_executed,
            get_best_of_k=self._get_best_of_k,
            select_chunk_from_candidates=self._select_chunk_from_candidates,
        )

    def _on_episode_start(self, task_id: int, init_state_id: int, raw_obs: dict[str, Any]) -> None:
        self.task_id = int(task_id)
        if self.episode_id is None:
            self._auto_ep_id = f"task_{self.task_id}_ep_{int(init_state_id):03d}"
        else:
            self._auto_ep_id = self.episode_id
        self.watchdog.config.cooldown_steps = self.recovery.config.cooldown_steps
        self.watchdog.reset(self.task_id)
        eef_pos, eef_quat, gripper_qpos, _ = _extract_proprio_step(raw_obs)
        self.recovery.reset(eef_pos, eef_quat)
        self.recovery.record_observation(eef_pos, gripper_qpos, last_action=None)
        if self.recorder is not None:
            self.recorder.reset()
        self.step_labels = []
        self.step_telemetry = []
        self._pending_alert_label = None
        self._post_recovery_bok_left = 0
        self._last_action_vec = None
        self.bok_logs = []
        self.bundle_path = None

    def _get_override_action(self, step: int, raw_obs: dict[str, Any]) -> np.ndarray | None:
        if not self.recovery.is_recovering and not self.recovery.is_halted:
            return None
        eef_pos, eef_quat, _, _ = _extract_proprio_step(raw_obs)
        act = self.recovery.step_action(step, eef_pos, self.watchdog, curr_eef_quat=eef_quat)
        if act is None and self.recovery.config.best_of_k_handoff > 1:
            self._post_recovery_bok_left = int(self.recovery.config.best_of_k_replans)
        return act

    def _get_best_of_k(self, step: int) -> int:
        if self.recovery.config.best_of_k_handoff > 1 and self._post_recovery_bok_left > 0:
            return int(self.recovery.config.best_of_k_handoff)
        return 1

    def _select_chunk_from_candidates(
        self,
        step: int,
        cand_chunks: list[np.ndarray],
        cand_feats: list[np.ndarray],
        raw_obs: dict[str, Any],
    ) -> int:
        self._post_recovery_bok_left = max(0, self._post_recovery_bok_left - 1)
        llmds: list[float] = []
        totals: list[float] = []
        w_sm = float(self.recovery.config.bok_smooth_weight)
        for ch, ft in zip(cand_chunks, cand_feats):
            d_llmd = float(self.watchdog.score_llmd(ft, task_id=self.task_id))
            jerk = float(np.mean(np.linalg.norm(np.diff(ch[:10, :6], axis=0), axis=1))) if len(ch) > 1 else 0.0
            jump = (
                float(np.linalg.norm(ch[0, :6] - self._last_action_vec[:6]))
                if self._last_action_vec is not None
                else 0.0
            )
            llmds.append(d_llmd)
            totals.append(d_llmd + w_sm * (jerk + 0.5 * jump))
        best_idx = int(np.argmin(totals))
        self.bok_logs.append(
            {
                "step": int(step),
                "chosen_idx": best_idx,
                "chosen_llmd": round(llmds[best_idx], 3),
                "min_llmd": round(min(llmds), 3),
                "max_llmd": round(max(llmds), 3),
                "all_llmds": [round(x, 3) for x in llmds],
            }
        )
        return best_idx

    def _on_chunk_predicted(
        self,
        step: int,
        chunk_50x7: np.ndarray,
        llmd_feat_1680: np.ndarray,
        raw_obs: dict[str, Any],
    ) -> np.ndarray | None:
        if self.recovery.is_recovering or self.recovery.is_halted:
            return None
        dec = self.watchdog.update_chunk(step, chunk_50x7, llmd_feat_1680, task_id=self.task_id)
        if dec.triggered:
            eef_pos, eef_quat, _, _ = _extract_proprio_step(raw_obs)
            armed = self.recovery.start_recovery(step, dec.reason, eef_pos, curr_eef_quat=eef_quat)
            if armed:
                if self.recorder is not None:
                    self.recorder.mark_incident()
                if self.recovery.state == RecoveryController.SAFE_HALT_LIFT:
                    self._pending_alert_label = f"SAFE_HALT [{dec.reason}]"
                else:
                    self._pending_alert_label = f"ALERT [{dec.reason}]"
            else:
                self._pending_alert_label = f"EXHAUSTED [{dec.reason}]"
        return None

    def _on_step_executed(
        self,
        step: int,
        action_7: np.ndarray,
        next_raw_obs: dict[str, Any],
        reward: float,
        terminated: bool,
        info: dict[str, Any],
    ) -> bool:
        self._last_action_vec = np.asarray(action_7, dtype=np.float64).copy()
        eef_pos, eef_quat, gripper_qpos, _ = _extract_proprio_step(next_raw_obs)
        self.recovery.record_observation(eef_pos, gripper_qpos, last_action=action_7)

        if not self.recovery.is_recovering and not self.recovery.is_halted:
            self.watchdog.update_step(step, action_7, eef_pos, gripper_qpos)

        if "final_info" in info and isinstance(info["final_info"], dict):
            ep_succ = bool(info["final_info"].get("is_success", [False])[0])
        elif "is_success" in info:
            ep_succ = bool(info["is_success"][0])
        else:
            ep_succ = bool(terminated)

        if ep_succ:
            label = "SUCCESS"
        elif self.recovery.is_halted:
            label = f"SAFE_HALTED [{self.recovery.events[-1].reason}]" if self.recovery.events else "SAFE_HALTED"
        elif self._pending_alert_label is not None:
            label = self._pending_alert_label
            self._pending_alert_label = None
        elif self.recovery.state == RecoveryController.SAFE_HALT_LIFT:
            label = "SAFE_HALT [LIFT]"
        elif self.recovery.is_recovering and self.recovery._active_event is not None:
            label = f"RECOVERING [{self.recovery._active_event.mode}]"
        elif self.recovery._just_resumed:
            label = "RESUMED"
            self.recovery._just_resumed = False
        else:
            label = "MONITORING"

        tilt = self.recovery.wrist_tilt_deg(eef_quat)
        sc = dict(self.watchdog._latest_scores)
        self.step_labels.append(label)
        self.step_telemetry.append(
            {
                "step": int(step),
                "label": label,
                "wrist_tilt_deg": round(tilt, 1),
                "acc": float(sc.get("acc", 0.0)),
                "llmd": float(sc.get("llmd", 0.0)),
                "disp_w": float(sc.get("disp_w", 1.0)),
                "fused": float(sc.get("fused_score", 0.0)),
            }
        )

        if self.recorder is not None:
            frame = _extract_vis_frame(next_raw_obs)
            self.recorder.record_step(
                step=step,
                eef_pos=eef_pos,
                eef_quat=eef_quat,
                gripper_qpos=gripper_qpos,
                action=action_7,
                wrist_tilt_deg=tilt,
                state=label,
                scores=sc,
                frame=frame,
            )

        if self.recovery.is_halted:
            if self.recorder is not None:
                self.bundle_path = self.recorder.export_bundle(
                    self._auto_ep_id,
                    success=False,
                    halted=True,
                    events=self.recovery.events,
                    extra_meta={"task_id": self.task_id, "halt_step": int(step)},
                )
            return True

        return False

    def finalize_recorder_on_end(self, *, success: bool, episode_id: str | None = None) -> Path | None:
        if self.recorder is None or self.bundle_path is not None:
            return self.bundle_path
        self.bundle_path = self.recorder.export_bundle(
            episode_id or getattr(self, "_auto_ep_id", f"task_{self.task_id}_ep"),
            success=bool(success),
            halted=self.recovery.is_halted,
            events=self.recovery.events,
            extra_meta={"task_id": self.task_id},
        )
        return self.bundle_path

    def export_events(self) -> list[dict[str, Any]]:
        return [asdict(ev) for ev in self.recovery.events]
