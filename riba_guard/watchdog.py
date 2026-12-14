"""Training-free Runtime Failure Watchdog for VLA manipulation policies.

Combines three complementary signals with zero model retraining:
  - Signal A (ACC): Action Chunk Consistency across consecutive replans.
  - Signal B (LLMD): Last-Layer Mahalanobis Distance (StandardScaler + SVD PCA + Ledoit-Wolf).
  - Signal C (Kinematics): Rolling EEF stall, path-oscillation, and displacement-gated empty grasp.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class WatchdogConfig:
    """Configuration for `FailureWatchdog` signals, persistence, and thresholds."""

    # Warmup & persistence
    warmup_steps: int = 60
    min_replans_for_acc: int = 2
    persistence_replans: int = 2
    early_acc_cutoff_step: int = 150
    early_acc_persistence: int = 3
    osc_persistence: int = 3
    llmd_progress_disp_gate: float = 0.178
    llmd_active_persistence: int = 3
    post_recovery_llmd_persistence: int = 3
    post_recovery_window_steps: int = 120
    cooldown_steps: int = 80

    # Signal A: Action Chunk Consistency
    acc_overlap_steps: int = 40
    acc_replan_stride: int = 10
    acc_vel_floor: float = 1e-3
    acc_traj_floor: float = 1e-3
    acc_mode: str = "acc_traj"  # "acc_delta" | "acc_traj"

    # Signal B: LLMD (StandardScaler + PCA + Ledoit-Wolf Mahalanobis)
    llmd_slice: str = "expert_suffix"  # "vlm_prefix" | "expert_suffix" | "concat"
    llmd_scope: str = "per_task"  # "per_task" | "pooled"
    llmd_pca_dim: int = 16
    llmd_ridge: float = 1e-6

    # Signal C: Kinematic Stall / Oscillation / Empty-Grasp
    kin_window: int = 60
    disp_floor: float = 1e-4
    empty_grasp_width_thresh: float = 0.006
    empty_grasp_action_thresh: float = 0.5
    empty_grasp_disp_gate: float = 0.025  # suppress closed-gripper pushes with large EEF motion
    empty_grasp_min_steps: int = 30
    stall_disp_thresh: float = 0.012
    osc_disp_gate: float = 0.025
    osc_strict_disp_gate: float = 0.015
    osc_ratio_thresh: float = 8.0

    # Fused trigger thresholds (calibrated on normal-only training folds)
    use_acc: bool = True
    use_llmd: bool = True
    use_kin: bool = True
    acc_thresh: float = float("inf")
    llmd_thresh: float = float("inf")
    kin_stall_thresh: float = float("inf")
    kin_empty_thresh: float = float("inf")
    kin_osc_thresh: float = float("inf")
    fused_thresh: float = 1.0


@dataclass
class WatchdogDecision:
    """Output emitted on every step or replanning update."""

    triggered: bool
    reason: str
    scores: dict[str, float]
    step: int


def slice_llmd_features(features: np.ndarray, slice_name: str) -> np.ndarray:
    """Slice `(N, 1680)` or `(1680,)` LLMD vector into requested representation."""
    arr = np.asarray(features, dtype=np.float64)
    if slice_name == "vlm_prefix":
        return arr[..., :960]
    if slice_name == "expert_suffix":
        return arr[..., 960:1680]
    if slice_name == "concat":
        return arr[..., :1680]
    raise ValueError(f"Unknown llmd_slice: {slice_name!r}")


class LedoitWolfMahalanobis:
    """Pure-NumPy StandardScaler + SVD PCA + analytical Ledoit-Wolf shrinkage Mahalanobis model."""

    def __init__(self) -> None:
        self.mean_x: np.ndarray | None = None
        self.std_x: np.ndarray | None = None
        self.components: np.ndarray | None = None  # (k, D)
        self.z_mean: np.ndarray | None = None  # (k,)
        self.precision: np.ndarray | None = None  # (k, k)
        self.shrinkage: float = 0.0
        self.n_components: int = 0

    def fit(self, X: np.ndarray, pca_dim: int = 16, ridge: float = 1e-6) -> LedoitWolfMahalanobis:
        X64 = np.asarray(X, dtype=np.float64)
        if X64.ndim != 2 or X64.shape[0] < 3:
            raise ValueError(f"Expected 2-D array with N >= 3, got shape {X64.shape}")

        n_samples, n_features = X64.shape
        self.mean_x = X64.mean(axis=0)
        self.std_x = np.maximum(X64.std(axis=0), 1e-6)
        X_norm = (X64 - self.mean_x) / self.std_x

        k = max(1, min(int(pca_dim), n_samples - 1, n_features))
        if n_samples < n_features:
            gram = X_norm @ X_norm.T
            eigvals, eigvecs = np.linalg.eigh(gram)
            order = np.argsort(eigvals)[::-1][:k]
            top_vals = np.maximum(eigvals[order], 1e-12)
            top_vecs = eigvecs[:, order]
            self.components = (top_vecs.T @ X_norm) / np.sqrt(top_vals)[:, None]
        else:
            cov_d = X_norm.T @ X_norm
            eigvals, eigvecs = np.linalg.eigh(cov_d)
            order = np.argsort(eigvals)[::-1][:k]
            self.components = eigvecs[:, order].T
        self.n_components = k

        Z = X_norm @ self.components.T
        self.z_mean = Z.mean(axis=0)
        Zc = Z - self.z_mean

        s_emp = (Zc.T @ Zc) / float(n_samples)
        mu = float(np.trace(s_emp)) / float(k)
        target = mu * np.eye(k, dtype=np.float64)

        delta2 = float(np.sum((s_emp - target) ** 2)) / float(k)
        sq_norms = np.sum(Zc * Zc, axis=1)
        emp_frob2 = float(np.sum(s_emp * s_emp))
        beta2_num = float(np.mean(sq_norms * sq_norms)) - emp_frob2
        beta2 = max(0.0, beta2_num / (float(n_samples) * float(k)))
        alpha = float(np.clip(beta2 / max(delta2, 1e-12), 0.0, 1.0))
        self.shrinkage = alpha

        sigma = (1.0 - alpha) * s_emp + alpha * target + float(ridge) * np.eye(k, dtype=np.float64)
        try:
            self.precision = np.linalg.inv(sigma)
        except np.linalg.LinAlgError:
            self.precision = np.linalg.pinv(sigma, rcond=1e-10)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.mean_x is None or self.std_x is None or self.components is None or self.z_mean is None or self.precision is None:
            raise RuntimeError("LedoitWolfMahalanobis must be fitted before calling score().")
        X64 = np.asarray(X, dtype=np.float64)
        squeeze = X64.ndim == 1
        if squeeze:
            X64 = X64[None, :]
        Z = ((X64 - self.mean_x) / self.std_x) @ self.components.T - self.z_mean
        d2 = np.sum((Z @ self.precision) * Z, axis=-1)
        dist = np.sqrt(np.maximum(d2, 0.0))
        return dist[0] if squeeze else dist

    def to_state_dict(self, prefix: str) -> dict[str, np.ndarray]:
        assert self.mean_x is not None and self.std_x is not None
        assert self.components is not None and self.z_mean is not None and self.precision is not None
        return {
            f"{prefix}mean_x": self.mean_x,
            f"{prefix}std_x": self.std_x,
            f"{prefix}components": self.components,
            f"{prefix}z_mean": self.z_mean,
            f"{prefix}precision": self.precision,
            f"{prefix}shrinkage": np.array([self.shrinkage], dtype=np.float64),
        }

    @classmethod
    def from_state_dict(cls, data: Any, prefix: str) -> LedoitWolfMahalanobis:
        obj = cls()
        obj.mean_x = np.asarray(data[f"{prefix}mean_x"], dtype=np.float64)
        obj.std_x = np.asarray(data[f"{prefix}std_x"], dtype=np.float64)
        obj.components = np.asarray(data[f"{prefix}components"], dtype=np.float64)
        obj.z_mean = np.asarray(data[f"{prefix}z_mean"], dtype=np.float64)
        obj.precision = np.asarray(data[f"{prefix}precision"], dtype=np.float64)
        obj.shrinkage = float(data[f"{prefix}shrinkage"][0])
        obj.n_components = int(obj.components.shape[0])
        return obj


def compute_acc_scores(
    prev_chunk: np.ndarray,
    curr_chunk: np.ndarray,
    *,
    stride: int = 10,
    overlap: int = 40,
    vel_floor: float = 1e-3,
    traj_floor: float = 1e-3,
) -> tuple[float, float]:
    """Compute `(acc_delta, acc_traj)` between consecutive `(C, >=3)` action chunks."""
    avail_prev = max(0, len(prev_chunk) - stride)
    eff_overlap = min(int(overlap), avail_prev, len(curr_chunk))
    if eff_overlap <= 0:
        return 0.0, 0.0

    c_prev = np.asarray(prev_chunk[stride : stride + eff_overlap, :3], dtype=np.float64)
    c_curr = np.asarray(curr_chunk[:eff_overlap, :3], dtype=np.float64)

    v_norm = max(float(np.mean(np.linalg.norm(c_curr, axis=-1))), vel_floor)
    acc_delta = float(np.mean(np.linalg.norm(c_curr - c_prev, axis=-1)) / v_norm)

    p_prev = np.cumsum(c_prev, axis=0)
    p_curr = np.cumsum(c_curr, axis=0)
    traj_norm = max(float(np.mean(np.linalg.norm(p_curr, axis=-1))), traj_floor)
    acc_traj = float(np.mean(np.linalg.norm(p_curr - p_prev, axis=-1)) / traj_norm)
    return acc_delta, acc_traj


class FailureWatchdog:
    """Stateful online failure watchdog combining ACC, LLMD, and Kinematic checks."""

    def __init__(self, config: WatchdogConfig | None = None) -> None:
        self.config = config or WatchdogConfig()
        self.llmd_pooled: LedoitWolfMahalanobis | None = None
        self.llmd_per_task: dict[int, LedoitWolfMahalanobis] = {}

        self._task_id: int = 0
        self._prev_chunk: np.ndarray | None = None
        self._replan_count: int = 0
        self._consec_anomalies: int = 0
        self._cooldown_until_step: int = -1
        self._post_recovery_until_step: int = -1
        self._eef_hist: deque[np.ndarray] = deque(maxlen=self.config.kin_window + 1)
        self._empty_grasp_streak: int = 0
        self._last_kin_scores: dict[str, float] = {
            "disp_w": 1.0,
            "path_w": 0.0,
            "stall_score": 0.0,
            "osc_ratio": 0.0,
            "empty_grasp_streak": 0.0,
        }
        self._latest_scores: dict[str, float] = {}

    @classmethod
    def with_default_thresholds(cls) -> FailureWatchdog:
        """Create an ACC + Kinematics watchdog for uncalibrated black-box VLA policies."""
        cfg = WatchdogConfig(
            acc_mode="acc_delta",
            use_acc=True,
            use_llmd=False,
            use_kin=True,
            acc_thresh=1.2858,
            kin_stall_thresh=115.0,
            kin_empty_thresh=20.0,
            kin_osc_thresh=3.818,
            fused_thresh=1.0,
        )
        return cls(cfg)

    def reset(self, task_id: int = 0) -> None:
        self._task_id = int(task_id)
        self._prev_chunk = None
        self._replan_count = 0
        self._consec_anomalies = 0
        self._cooldown_until_step = -1
        self._post_recovery_until_step = -1
        self._eef_hist = deque(maxlen=self.config.kin_window + 1)
        self._empty_grasp_streak = 0
        self._last_kin_scores = {
            "disp_w": 1.0,
            "path_w": 0.0,
            "stall_score": 0.0,
            "osc_ratio": 0.0,
            "empty_grasp_streak": 0.0,
        }
        self._latest_scores = {}

    def reset_transient_state(self, current_step: int, cooldown_steps: int | None = None) -> None:
        """Clear rolling chunk/kinematic buffers after recovery and enforce cooldown."""
        cd = self.config.cooldown_steps if cooldown_steps is None else int(cooldown_steps)
        self._prev_chunk = None
        self._replan_count = 0
        self._consec_anomalies = 0
        self._cooldown_until_step = int(current_step) + cd
        self._post_recovery_until_step = int(current_step) + int(self.config.post_recovery_window_steps)
        self._eef_hist.clear()
        self._empty_grasp_streak = 0
        self._last_kin_scores = {
            "disp_w": 1.0,
            "path_w": 0.0,
            "stall_score": 0.0,
            "osc_ratio": 0.0,
            "empty_grasp_streak": 0.0,
        }
        self._latest_scores = {}

    def fit_llmd(self, features_by_task: dict[int, list[np.ndarray]]) -> None:
        """Fit pooled and/or per-task LLMD models strictly on successful episodes."""
        all_feats = []
        self.llmd_per_task = {}
        for tid, ep_list in features_by_task.items():
            if not ep_list:
                continue
            stacked = np.concatenate([slice_llmd_features(x, self.config.llmd_slice) for x in ep_list], axis=0)
            all_feats.append(stacked)
            if stacked.shape[0] >= 3:
                model = LedoitWolfMahalanobis().fit(
                    stacked, pca_dim=self.config.llmd_pca_dim, ridge=self.config.llmd_ridge
                )
                self.llmd_per_task[int(tid)] = model

        if all_feats:
            pooled_mat = np.concatenate(all_feats, axis=0)
            self.llmd_pooled = LedoitWolfMahalanobis().fit(
                pooled_mat, pca_dim=self.config.llmd_pca_dim, ridge=self.config.llmd_ridge
            )

    def score_llmd(self, llmd_feat_1680: np.ndarray | None, task_id: int | None = None) -> float:
        if llmd_feat_1680 is None:
            return 0.0
        tid = self._task_id if task_id is None else int(task_id)
        feat_arr = np.asarray(llmd_feat_1680, dtype=np.float64)
        # Support either full 1680-D vector or pre-sliced vector when dimensions match
        model: LedoitWolfMahalanobis | None = None
        if self.config.llmd_scope == "per_task" and tid in self.llmd_per_task:
            model = self.llmd_per_task[tid]
        elif self.llmd_pooled is not None:
            model = self.llmd_pooled
        if model is None or model.mean_x is None:
            return 0.0

        expected_dim = int(model.mean_x.shape[0])
        if feat_arr.shape[-1] == expected_dim:
            vec = feat_arr
        elif feat_arr.shape[-1] >= 1680:
            vec = slice_llmd_features(feat_arr, self.config.llmd_slice)
        else:
            return 0.0
        return float(model.score(vec))

    def update_step(
        self,
        step: int,
        action: np.ndarray,
        eef_pos: np.ndarray,
        gripper_qpos: np.ndarray,
    ) -> WatchdogDecision:
        """Update kinematic rolling buffers at each simulation step."""
        self._eef_hist.append(np.asarray(eef_pos, dtype=np.float64).copy())
        gq = np.asarray(gripper_qpos, dtype=np.float64)
        width = float(gq[0] - gq[1]) if len(gq) >= 2 else float(gq[0])
        act_grip = float(action[6]) if len(action) >= 7 else 0.0

        disp_w = 1.0
        path_w = 0.0
        stall_score = 0.0
        osc_ratio = 0.0

        if len(self._eef_hist) >= self.config.kin_window + 1:
            pts = np.stack(list(self._eef_hist), axis=0)
            disp_w = float(np.linalg.norm(pts[-1] - pts[0]))
            path_w = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
            stall_score = 1.0 / max(disp_w, self.config.disp_floor)
            osc_gate = min(self.config.osc_disp_gate, self.config.osc_strict_disp_gate)
            if disp_w < osc_gate:
                osc_ratio = path_w / max(disp_w, self.config.disp_floor)

        is_empty_close = (
            act_grip > self.config.empty_grasp_action_thresh
            and width < self.config.empty_grasp_width_thresh
            and (len(self._eef_hist) < self.config.kin_window + 1 or disp_w < self.config.empty_grasp_disp_gate)
        )
        self._empty_grasp_streak = self._empty_grasp_streak + 1 if is_empty_close else 0

        self._last_kin_scores = {
            "disp_w": disp_w,
            "path_w": path_w,
            "stall_score": stall_score,
            "osc_ratio": osc_ratio,
            "empty_grasp_streak": float(self._empty_grasp_streak),
        }
        self._latest_scores.update(self._last_kin_scores)
        return WatchdogDecision(triggered=False, reason="ok", scores=dict(self._latest_scores), step=int(step))

    def update_chunk(
        self,
        step: int,
        chunk_50x7: np.ndarray,
        llmd_feat_1680: np.ndarray | None = None,
        task_id: int | None = None,
    ) -> WatchdogDecision:
        """Evaluate ACC, LLMD (if provided & calibrated), and kinematics at replanning."""
        self._replan_count += 1
        acc_delta, acc_traj = 0.0, 0.0
        if self._prev_chunk is not None:
            acc_delta, acc_traj = compute_acc_scores(
                self._prev_chunk,
                chunk_50x7,
                stride=self.config.acc_replan_stride,
                overlap=self.config.acc_overlap_steps,
                vel_floor=self.config.acc_vel_floor,
                traj_floor=self.config.acc_traj_floor,
            )
        self._prev_chunk = np.asarray(chunk_50x7, dtype=np.float64).copy()

        llmd_available = (llmd_feat_1680 is not None) and (
            (self.llmd_pooled is not None) or bool(self.llmd_per_task)
        )
        llmd_dist = self.score_llmd(llmd_feat_1680, task_id=task_id) if llmd_available else 0.0
        acc_val = acc_traj if self.config.acc_mode == "acc_traj" else acc_delta

        scores = dict(self._last_kin_scores)
        scores.update(
            {
                "acc_delta": acc_delta,
                "acc_traj": acc_traj,
                "acc": acc_val,
                "llmd": llmd_dist,
            }
        )

        acc_ratio = (
            acc_val / self.config.acc_thresh
            if (self.config.use_acc and np.isfinite(self.config.acc_thresh) and self._replan_count >= self.config.min_replans_for_acc)
            else 0.0
        )
        llmd_ratio = (
            llmd_dist / self.config.llmd_thresh
            if (self.config.use_llmd and llmd_available and np.isfinite(self.config.llmd_thresh))
            else 0.0
        )
        stall_ratio = (
            scores["stall_score"] / self.config.kin_stall_thresh
            if (self.config.use_kin and np.isfinite(self.config.kin_stall_thresh) and step >= self.config.warmup_steps)
            else 0.0
        )
        empty_ratio = (
            scores["empty_grasp_streak"] / self.config.kin_empty_thresh
            if (self.config.use_kin and np.isfinite(self.config.kin_empty_thresh) and step >= self.config.warmup_steps)
            else 0.0
        )
        osc_ratio_norm = (
            scores["osc_ratio"] / self.config.kin_osc_thresh
            if (self.config.use_kin and np.isfinite(self.config.kin_osc_thresh) and step >= self.config.warmup_steps)
            else 0.0
        )

        ratios = {
            "ACC": acc_ratio,
            "LLMD": llmd_ratio,
            "Stall": stall_ratio,
            "Gripper": empty_ratio,
            "Osc": osc_ratio_norm,
        }
        best_reason = max(ratios, key=lambda k: ratios[k])
        fused_score = float(ratios[best_reason])
        scores["fused_score"] = fused_score
        self._latest_scores = scores

        in_warmup = step < self.config.warmup_steps
        in_cooldown = step < self._cooldown_until_step

        if not in_warmup and not in_cooldown and fused_score > self.config.fused_thresh:
            self._consec_anomalies += 1
        else:
            self._consec_anomalies = 0

        non_llmd_max = max(acc_ratio, stall_ratio, empty_ratio, osc_ratio_norm)
        llmd_only = (best_reason == "LLMD") and (non_llmd_max <= self.config.fused_thresh)
        kin_core_max = max(stall_ratio, empty_ratio)
        acc_early = (best_reason == "ACC") and (kin_core_max <= self.config.fused_thresh)
        osc_dom = (best_reason == "Osc") and (max(acc_ratio, stall_ratio, empty_ratio) <= self.config.fused_thresh)
        disp_w = float(scores.get("disp_w", 1.0))

        req_persistence = self.config.persistence_replans
        if llmd_only and step < self._post_recovery_until_step:
            req_persistence = max(req_persistence, self.config.post_recovery_llmd_persistence)
        if llmd_only and disp_w >= self.config.llmd_progress_disp_gate:
            req_persistence = max(req_persistence, self.config.llmd_active_persistence)
        if acc_early and step < self.config.early_acc_cutoff_step:
            req_persistence = max(req_persistence, self.config.early_acc_persistence)
        if osc_dom:
            req_persistence = max(req_persistence, self.config.osc_persistence)

        triggered = (not in_warmup) and (not in_cooldown) and (self._consec_anomalies >= req_persistence)
        if triggered:
            self._cooldown_until_step = int(step) + self.config.cooldown_steps
            self._consec_anomalies = 0
            reason = best_reason
        else:
            reason = "ok"

        return WatchdogDecision(triggered=triggered, reason=reason, scores=dict(scores), step=int(step))

    def save(self, out_dir: str | Path) -> None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "config.json").write_text(json.dumps(asdict(self.config), indent=2), encoding="utf-8")

        arrays: dict[str, np.ndarray] = {}
        if self.llmd_pooled is not None:
            arrays.update(self.llmd_pooled.to_state_dict("pooled__"))
        task_ids = sorted(self.llmd_per_task.keys())
        arrays["task_ids"] = np.asarray(task_ids, dtype=np.int32)
        for tid in task_ids:
            arrays.update(self.llmd_per_task[tid].to_state_dict(f"task_{tid}__"))
        np.savez_compressed(out_path / "calibration.npz", **arrays)

    @classmethod
    def load(cls, out_dir: str | Path) -> FailureWatchdog:
        out_path = Path(out_dir)
        cfg_dict = json.loads((out_path / "config.json").read_text(encoding="utf-8"))
        wd = cls(WatchdogConfig(**cfg_dict))
        with np.load(out_path / "calibration.npz", allow_pickle=False) as data:
            if "pooled__mean_x" in data:
                wd.llmd_pooled = LedoitWolfMahalanobis.from_state_dict(data, "pooled__")
            for tid in data["task_ids"].tolist():
                prefix = f"task_{int(tid)}__"
                if f"{prefix}mean_x" in data:
                    wd.llmd_per_task[int(tid)] = LedoitWolfMahalanobis.from_state_dict(data, prefix)
        return wd
