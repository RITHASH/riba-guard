"""Strict Leave-One-Episode-Out (LOEO) offline benchmark & calibration for FailureWatchdog."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402

from src.watchdog import (  # noqa: E402
    FailureWatchdog,
    LedoitWolfMahalanobis,
    WatchdogConfig,
    compute_acc_scores,
    slice_llmd_features,
)

HORIZONS = ("full", "t320", "t240")


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank/trapezoidal AUROC for binary labels in {0, 1}."""
    y = np.asarray(labels, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    # Keep only the last occurrence of tied scores for exact trapezoidal curve
    distinct = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tpr = np.r_[0.0, tps[distinct] / float(n_pos)]
    fpr = np.r_[0.0, fps[distinct] / float(n_neg)]
    return float(np.trapezoid(tpr, fpr))


def load_dataset(telemetry_dir: Path) -> list[dict[str, Any]]:
    manifest = json.loads((telemetry_dir / "manifest.json").read_text(encoding="utf-8"))
    episodes: list[dict[str, Any]] = []
    for ep_meta in manifest["episodes"]:
        with np.load(ep_meta["npz_path"], allow_pickle=False) as d:
            episodes.append(
                {
                    "task_id": int(d["task_id"]),
                    "init_state_id": int(d["init_state_id"]),
                    "success": bool(d["success"]),
                    "total_steps": int(d["total_steps"]),
                    "action_chunks": np.array(d["action_chunks"], copy=True),
                    "executed_actions": np.array(d["executed_actions"], copy=True),
                    "replan_steps": np.array(d["replan_steps"], copy=True),
                    "eef_pos": np.array(d["eef_pos"], copy=True),
                    "gripper_qpos": np.array(d["gripper_qpos"], copy=True),
                    "llmd_features": np.array(d["llmd_features"], copy=True),
                }
            )
    return episodes


def extract_raw_traces(
    ep: dict[str, Any],
    *,
    warmup_steps: int = 60,
    kin_window: int = 60,
    disp_floor: float = 1e-4,
    empty_width: float = 0.006,
    empty_act: float = 0.5,
    empty_disp_gate: float = 0.025,
    osc_disp_gate: float = 0.025,
) -> dict[str, np.ndarray]:
    """Compute causal per-replan signal traces on one episode (independent of LLMD fit)."""
    T = ep["total_steps"]
    eef = ep["eef_pos"]
    grip = ep["gripper_qpos"]
    act = ep["executed_actions"]
    chunks = ep["action_chunks"]
    replans = ep["replan_steps"]

    step_dists = np.linalg.norm(np.diff(eef, axis=0), axis=1)
    width = grip[:, 0] - grip[:, 1]

    disp_w = np.ones(T, dtype=np.float64)
    path_w = np.zeros(T, dtype=np.float64)
    stall_step = np.zeros(T, dtype=np.float64)
    osc_step = np.zeros(T, dtype=np.float64)
    empty_step = np.zeros(T, dtype=np.float64)

    streak = 0
    for t in range(T):
        if t >= kin_window:
            dw = float(np.linalg.norm(eef[t] - eef[t - kin_window]))
            pw = float(np.sum(step_dists[t - kin_window : t]))
            disp_w[t] = dw
            path_w[t] = pw
            if t >= warmup_steps:
                stall_step[t] = 1.0 / max(dw, disp_floor)
                if dw < osc_disp_gate:
                    osc_step[t] = pw / max(dw, disp_floor)
        is_empty = (
            act[t, 6] > empty_act
            and width[t] < empty_width
            and (t < kin_window or disp_w[t] < empty_disp_gate)
        )
        streak = streak + 1 if is_empty else 0
        if t >= warmup_steps:
            empty_step[t] = float(streak)

    R = len(replans)
    acc_delta = np.zeros(R, dtype=np.float64)
    acc_traj = np.zeros(R, dtype=np.float64)
    stall_rep = np.zeros(R, dtype=np.float64)
    osc_rep = np.zeros(R, dtype=np.float64)
    empty_rep = np.zeros(R, dtype=np.float64)

    for k in range(R):
        t = int(replans[k])
        if k >= 1 and t >= warmup_steps:
            ad, at = compute_acc_scores(chunks[k - 1], chunks[k])
            acc_delta[k] = ad
            acc_traj[k] = at
        stall_rep[k] = stall_step[t]
        osc_rep[k] = osc_step[t]
        empty_rep[k] = empty_step[t]

    return {
        "replan_steps": replans,
        "acc_delta": acc_delta,
        "acc_traj": acc_traj,
        "stall": stall_rep,
        "osc": osc_rep,
        "empty": empty_rep,
    }


def persistence_series(values: np.ndarray, persistence: int) -> np.ndarray:
    """Causal rolling min over last `persistence` replans (score >= tau iff all last `m` >= tau)."""
    if persistence <= 1:
        return values.copy()
    out = np.zeros_like(values)
    for k in range(len(values)):
        start = max(0, k - persistence + 1)
        if k - start + 1 == persistence:
            out[k] = float(np.min(values[start : k + 1]))
    return out


def horizon_slice(replan_steps: np.ndarray, horizon: str) -> slice:
    if horizon == "full":
        return slice(None)
    cap = 320 if horizon == "t320" else 240
    idx = int(np.searchsorted(replan_steps, cap, side="right"))
    return slice(0, max(1, idx))


def fit_fold_llmd(
    train_succ: list[dict[str, Any]],
    *,
    llmd_slice: str,
    llmd_scope: str,
    pca_dim: int,
    ridge: float = 1e-6,
) -> tuple[LedoitWolfMahalanobis, dict[int, LedoitWolfMahalanobis]]:
    all_mats = [slice_llmd_features(ep["llmd_features"], llmd_slice) for ep in train_succ]
    pooled_model = LedoitWolfMahalanobis().fit(np.concatenate(all_mats, axis=0), pca_dim=pca_dim, ridge=ridge)

    per_task_models: dict[int, LedoitWolfMahalanobis] = {}
    if llmd_scope == "per_task":
        by_task: dict[int, list[np.ndarray]] = {}
        for ep in train_succ:
            by_task.setdefault(ep["task_id"], []).append(slice_llmd_features(ep["llmd_features"], llmd_slice))
        for tid, mats in by_task.items():
            mat = np.concatenate(mats, axis=0)
            if mat.shape[0] >= 3:
                per_task_models[tid] = LedoitWolfMahalanobis().fit(mat, pca_dim=pca_dim, ridge=ridge)
    return pooled_model, per_task_models


def score_ep_llmd(
    ep: dict[str, Any],
    pooled_model: LedoitWolfMahalanobis,
    per_task_models: dict[int, LedoitWolfMahalanobis],
    *,
    llmd_slice: str,
    llmd_scope: str,
    warmup_steps: int = 60,
) -> np.ndarray:
    vec = slice_llmd_features(ep["llmd_features"], llmd_slice)
    model = per_task_models[ep["task_id"]] if (llmd_scope == "per_task" and ep["task_id"] in per_task_models) else pooled_model
    raw = model.score(vec)
    mask = ep["replan_steps"] >= warmup_steps
    return np.where(mask, raw, 0.0)


def calibrate_threshold(
    train_succ_peaks: list[float],
    target_fpr: float,
    *,
    min_floor: float = 1e-6,
) -> float:
    """Strictly normal-only quantile threshold targeting <= target_fpr on training successes."""
    arr = np.sort(np.asarray(train_succ_peaks, dtype=np.float64))
    if len(arr) == 0:
        return float("inf")
    # Allow at most floor(target_fpr * N) training false positives
    max_fp = int(np.floor(target_fpr * len(arr)))
    idx = len(arr) - 1 - max_fp
    if idx < 0:
        tau = float(arr[0])
    elif max_fp == 0:
        tau = float(arr[-1] * (1.0 + 1e-6) + 1e-9)
    else:
        tau = float(0.5 * (arr[idx] + arr[min(idx + 1, len(arr) - 1)]))
    return max(tau, float(min_floor))


def run_loeo_single_detector(
    episodes: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    *,
    name: str,
    kind: str,
    persistence: int = 2,
    llmd_slice: str = "expert_suffix",
    llmd_scope: str = "per_task",
    pca_dim: int = 16,
    warmup_steps: int = 60,
) -> dict[str, Any]:
    """Run strict 50-fold LOEO evaluation for one single signal detector."""
    n_eps = len(episodes)
    labels = np.array([0 if ep["success"] else 1 for ep in episodes], dtype=np.int32)

    oof_scores: dict[str, np.ndarray] = {h: np.zeros(n_eps, dtype=np.float64) for h in HORIZONS}
    oof_trig_5: dict[str, list[int | None]] = {h: [None] * n_eps for h in HORIZONS}
    oof_trig_10: dict[str, list[int | None]] = {h: [None] * n_eps for h in HORIZONS}

    # Precompute non-LLMD traces for speed; LLMD must be re-fitted per fold
    for i in range(n_eps):
        train_idx = [j for j in range(n_eps) if j != i]
        train_succ_idx = [j for j in train_idx if episodes[j]["success"]]

        if kind == "llmd":
            pooled_m, per_task_m = fit_fold_llmd(
                [episodes[j] for j in train_succ_idx],
                llmd_slice=llmd_slice,
                llmd_scope=llmd_scope,
                pca_dim=pca_dim,
            )

            def _get_series(idx: int) -> np.ndarray:
                raw = score_ep_llmd(
                    episodes[idx],
                    pooled_m,
                    per_task_m,
                    llmd_slice=llmd_slice,
                    llmd_scope=llmd_scope,
                    warmup_steps=warmup_steps,
                )
                return persistence_series(raw, persistence)
        else:
            def _get_series(idx: int) -> np.ndarray:
                return persistence_series(traces[idx][kind], persistence)

        test_series = _get_series(i)
        train_succ_series = {j: _get_series(j) for j in train_succ_idx}

        for h in HORIZONS:
            sl_test = horizon_slice(episodes[i]["replan_steps"], h)
            s_test_h = test_series[sl_test]
            oof_scores[h][i] = float(np.max(s_test_h)) if len(s_test_h) else 0.0

            train_peaks = []
            for j in train_succ_idx:
                sl_j = horizon_slice(episodes[j]["replan_steps"], h)
                sj = train_succ_series[j][sl_j]
                train_peaks.append(float(np.max(sj)) if len(sj) else 0.0)

            min_fl = 20.0 if kind == "empty" else (2.0 if kind == "osc" else 1e-4)
            tau_5 = calibrate_threshold(train_peaks, 0.05, min_floor=min_fl)
            tau_10 = calibrate_threshold(train_peaks, 0.10, min_floor=min_fl)

            hits_5 = np.flatnonzero(s_test_h > tau_5)
            if len(hits_5) > 0:
                oof_trig_5[h][i] = int(episodes[i]["replan_steps"][hits_5[0]])

            hits_10 = np.flatnonzero(s_test_h > tau_10)
            if len(hits_10) > 0:
                oof_trig_10[h][i] = int(episodes[i]["replan_steps"][hits_10[0]])

    return _summarize_detector_result(name, labels, oof_scores, oof_trig_5, oof_trig_10)


def run_loeo_fused_detector(
    episodes: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    *,
    name: str,
    use_acc: bool,
    use_llmd: bool,
    use_kin: bool,
    acc_kind: str = "acc_traj",
    llmd_slice: str = "expert_suffix",
    llmd_scope: str = "per_task",
    pca_dim: int = 16,
    persistence: int = 2,
    warmup_steps: int = 60,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run strict 50-fold LOEO evaluation for fused combinations using OOF normal-calibrated ratios."""
    n_eps = len(episodes)
    labels = np.array([0 if ep["success"] else 1 for ep in episodes], dtype=np.int32)

    oof_scores: dict[str, np.ndarray] = {h: np.zeros(n_eps, dtype=np.float64) for h in HORIZONS}
    oof_trig_5: dict[str, list[int | None]] = {h: [None] * n_eps for h in HORIZONS}
    oof_trig_10: dict[str, list[int | None]] = {h: [None] * n_eps for h in HORIZONS}
    fail_diagnostics: list[dict[str, Any]] = []

    for i in range(n_eps):
        train_succ_idx = [j for j in range(n_eps) if j != i and episodes[j]["success"]]
        pooled_m, per_task_m = fit_fold_llmd(
            [episodes[j] for j in train_succ_idx],
            llmd_slice=llmd_slice,
            llmd_scope=llmd_scope,
            pca_dim=pca_dim,
        )

        # Build per-component persistent series for train_succ and held-out ep i
        comp_names = []
        if use_acc:
            comp_names.append(("ACC", acc_kind))
        if use_llmd:
            comp_names.append(("LLMD", "llmd"))
        if use_kin:
            comp_names.extend([("Stall", "stall"), ("Gripper", "empty"), ("Osc", "osc")])

        def _ep_comp_series(idx: int) -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {}
            for cname, ckey in comp_names:
                if ckey == "llmd":
                    raw = score_ep_llmd(
                        episodes[idx],
                        pooled_m,
                        per_task_m,
                        llmd_slice=llmd_slice,
                        llmd_scope=llmd_scope,
                        warmup_steps=warmup_steps,
                    )
                else:
                    raw = traces[idx][ckey]
                out[cname] = persistence_series(raw, persistence)
            return out

        test_comps = _ep_comp_series(i)
        train_comps = {j: _ep_comp_series(j) for j in train_succ_idx}

        # Calibrate each component's normal scale at horizon t320 (or matching horizon)
        for h in HORIZONS:
            sl_test = horizon_slice(episodes[i]["replan_steps"], h)
            # Base component thresholds calibrated strictly on training successes at a strict 2.5% per-signal quantile
            # then combined via max ratio and calibrated on fused peaks to hit <=5% and <=10% OOF FPR.
            comp_taus: dict[str, float] = {}
            for cname, _ in comp_names:
                peaks = []
                for j in train_succ_idx:
                    sl_j = horizon_slice(episodes[j]["replan_steps"], h)
                    sj = train_comps[j][cname][sl_j]
                    peaks.append(float(np.max(sj)) if len(sj) else 0.0)
                min_fl = 20.0 if cname == "Gripper" else (2.0 if cname == "Osc" else 1e-4)
                comp_taus[cname] = calibrate_threshold(peaks, 0.025, min_floor=min_fl)

            def _fused_series(comp_map: dict[str, np.ndarray], sl: slice) -> tuple[np.ndarray, list[str]]:
                mats = []
                cnames = [cn for cn, _ in comp_names]
                for cn in cnames:
                    mats.append(comp_map[cn][sl] / comp_taus[cn])
                stacked = np.stack(mats, axis=0)  # (C, R_h)
                fused_vals = np.max(stacked, axis=0)
                best_idx = np.argmax(stacked, axis=0)
                reasons = [cnames[int(bi)] for bi in best_idx]
                return fused_vals, reasons

            fused_test, reasons_test = _fused_series(test_comps, sl_test)
            oof_scores[h][i] = float(np.max(fused_test)) if len(fused_test) else 0.0

            train_fused_peaks = []
            for j in train_succ_idx:
                sl_j = horizon_slice(episodes[j]["replan_steps"], h)
                fj, _ = _fused_series(train_comps[j], sl_j)
                train_fused_peaks.append(float(np.max(fj)) if len(fj) else 0.0)

            tau_5 = calibrate_threshold(train_fused_peaks, 0.05, min_floor=1e-4)
            tau_10 = calibrate_threshold(train_fused_peaks, 0.10, min_floor=1e-4)

            hits_5 = np.flatnonzero(fused_test > tau_5)
            if len(hits_5) > 0:
                oof_trig_5[h][i] = int(episodes[i]["replan_steps"][hits_5[0]])

            hits_10 = np.flatnonzero(fused_test > tau_10)
            if len(hits_10) > 0:
                oof_trig_10[h][i] = int(episodes[i]["replan_steps"][hits_10[0]])

            if h == "full" and not episodes[i]["success"]:
                trig_step = oof_trig_5["full"][i]
                trig_reason = reasons_test[int(hits_5[0])] if len(hits_5) > 0 else "NONE"
                fail_diagnostics.append(
                    {
                        "task_id": episodes[i]["task_id"],
                        "init_state_id": episodes[i]["init_state_id"],
                        "earliest_trigger_step": trig_step,
                        "reason": trig_reason,
                        "steps_left_before_520": (520 - trig_step) if trig_step is not None else 0,
                    }
                )

    return _summarize_detector_result(name, labels, oof_scores, oof_trig_5, oof_trig_10), fail_diagnostics


def _summarize_detector_result(
    name: str,
    labels: np.ndarray,
    oof_scores: dict[str, np.ndarray],
    oof_trig_5: dict[str, list[int | None]],
    oof_trig_10: dict[str, list[int | None]],
) -> dict[str, Any]:
    fail_mask = labels == 1
    succ_mask = labels == 0
    n_fail = int(np.sum(fail_mask))
    n_succ = int(np.sum(succ_mask))

    t320_trig_5 = [oof_trig_5["t320"][idx] for idx in range(len(labels))]
    t320_trig_10 = [oof_trig_10["t320"][idx] for idx in range(len(labels))]

    tp_5 = sum(1 for idx in np.flatnonzero(fail_mask) if t320_trig_5[idx] is not None)
    fp_5 = sum(1 for idx in np.flatnonzero(succ_mask) if t320_trig_5[idx] is not None)
    tp_10 = sum(1 for idx in np.flatnonzero(fail_mask) if t320_trig_10[idx] is not None)
    fp_10 = sum(1 for idx in np.flatnonzero(succ_mask) if t320_trig_10[idx] is not None)

    fail_steps_full = [oof_trig_5["full"][idx] for idx in np.flatnonzero(fail_mask) if oof_trig_5["full"][idx] is not None]
    med_trig = float(np.median(fail_steps_full)) if fail_steps_full else None

    return {
        "name": name,
        "auroc_full": round(compute_auroc(labels, oof_scores["full"]), 4),
        "auroc_t320": round(compute_auroc(labels, oof_scores["t320"]), 4),
        "auroc_t240": round(compute_auroc(labels, oof_scores["t240"]), 4),
        "recall_5fpr_t320": round(100.0 * tp_5 / max(1, n_fail), 1),
        "tp_5fpr_t320": tp_5,
        "fp_5fpr_t320": fp_5,
        "n_succ": n_succ,
        "n_fail": n_fail,
        "recall_10fpr_t320": round(100.0 * tp_10 / max(1, n_fail), 1),
        "tp_10fpr_t320": tp_10,
        "fp_10fpr_t320": fp_10,
        "median_trigger_step_fails": med_trig,
    }


def benchmark_online_latency(wd: FailureWatchdog, sample_ep: dict[str, Any]) -> tuple[float, float]:
    """Measure average CPU latency (ms/step and ms/replan) of live `FailureWatchdog`."""
    wd.reset(sample_ep["task_id"])
    T = sample_ep["total_steps"]
    eef = sample_ep["eef_pos"]
    grip = sample_ep["gripper_qpos"]
    act = sample_ep["executed_actions"]
    chunks = sample_ep["action_chunks"]
    replans = sample_ep["replan_steps"]
    llmd = sample_ep["llmd_features"]

    step_times = []
    replan_times = []
    rep_map = {int(t): k for k, t in enumerate(replans)}

    # Warmup one pass
    for t in range(T):
        t0 = time.perf_counter()
        wd.update_step(t, act[t], eef[t], grip[t])
        step_times.append((time.perf_counter() - t0) * 1000.0)
        if t in rep_map:
            k = rep_map[t]
            t1 = time.perf_counter()
            wd.update_chunk(t, chunks[k], llmd[k], task_id=sample_ep["task_id"])
            replan_times.append((time.perf_counter() - t1) * 1000.0)

    return float(np.mean(step_times)), float(np.mean(replan_times))


def fit_and_save_best(
    episodes: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    *,
    out_dir: Path,
    acc_kind: str,
    llmd_slice: str,
    llmd_scope: str,
    pca_dim: int,
    use_acc: bool,
    use_llmd: bool,
    use_kin: bool,
    persistence: int = 2,
    warmup_steps: int = 60,
    target_fpr: float = 0.05,
) -> FailureWatchdog:
    """Fit winning watchdog on all 35 successful episodes (calibrated on t<=320 normal peaks) and save."""
    succ_idx = [i for i, ep in enumerate(episodes) if ep["success"]]
    features_by_task: dict[int, list[np.ndarray]] = {}
    for i in succ_idx:
        features_by_task.setdefault(episodes[i]["task_id"], []).append(episodes[i]["llmd_features"])

    cfg = WatchdogConfig(
        warmup_steps=warmup_steps,
        persistence_replans=persistence,
        acc_mode=acc_kind,
        llmd_slice=llmd_slice,
        llmd_scope=llmd_scope,
        llmd_pca_dim=pca_dim,
        use_acc=use_acc,
        use_llmd=use_llmd,
        use_kin=use_kin,
    )
    wd = FailureWatchdog(cfg)
    wd.fit_llmd(features_by_task)

    # Calibrate component thresholds strictly on normal episodes
    acc_peaks, llmd_peaks, stall_peaks, empty_peaks, osc_peaks = [], [], [], [], []
    for i in succ_idx:
        sl = horizon_slice(episodes[i]["replan_steps"], "t320")
        if use_acc:
            acc_peaks.append(float(np.max(persistence_series(traces[i][acc_kind], persistence)[sl])))
        if use_llmd:
            raw_llmd = score_ep_llmd(
                episodes[i],
                wd.llmd_pooled,  # type: ignore[arg-type]
                wd.llmd_per_task,
                llmd_slice=llmd_slice,
                llmd_scope=llmd_scope,
                warmup_steps=warmup_steps,
            )
            llmd_peaks.append(float(np.max(persistence_series(raw_llmd, persistence)[sl])))
        if use_kin:
            stall_peaks.append(float(np.max(persistence_series(traces[i]["stall"], persistence)[sl])))
            empty_peaks.append(float(np.max(persistence_series(traces[i]["empty"], persistence)[sl])))
            osc_peaks.append(float(np.max(persistence_series(traces[i]["osc"], persistence)[sl])))

    if use_acc:
        cfg.acc_thresh = calibrate_threshold(acc_peaks, 0.025, min_floor=1e-4)
    if use_llmd:
        cfg.llmd_thresh = calibrate_threshold(llmd_peaks, 0.025, min_floor=1e-4)
    if use_kin:
        cfg.kin_stall_thresh = calibrate_threshold(stall_peaks, 0.025, min_floor=1e-4)
        cfg.kin_empty_thresh = calibrate_threshold(empty_peaks, 0.025, min_floor=20.0)
        cfg.kin_osc_thresh = calibrate_threshold(osc_peaks, 0.025, min_floor=2.0)

    # Calibrate fused threshold on normal episodes
    fused_peaks = []
    for i in succ_idx:
        sl = horizon_slice(episodes[i]["replan_steps"], "t320")
        ratios = []
        if use_acc:
            ratios.append(persistence_series(traces[i][acc_kind], persistence)[sl] / cfg.acc_thresh)
        if use_llmd:
            raw_llmd = score_ep_llmd(
                episodes[i],
                wd.llmd_pooled,  # type: ignore[arg-type]
                wd.llmd_per_task,
                llmd_slice=llmd_slice,
                llmd_scope=llmd_scope,
                warmup_steps=warmup_steps,
            )
            ratios.append(persistence_series(raw_llmd, persistence)[sl] / cfg.llmd_thresh)
        if use_kin:
            ratios.append(persistence_series(traces[i]["stall"], persistence)[sl] / cfg.kin_stall_thresh)
            ratios.append(persistence_series(traces[i]["empty"], persistence)[sl] / cfg.kin_empty_thresh)
            ratios.append(persistence_series(traces[i]["osc"], persistence)[sl] / cfg.kin_osc_thresh)
        fused_peaks.append(float(np.max(np.stack(ratios, axis=0))))

    cfg.fused_thresh = calibrate_threshold(fused_peaks, target_fpr)
    wd.save(out_dir)
    return wd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--telemetry-dir", type=Path, default=_REPO_ROOT / "outputs" / "telemetry" / "baseline_50")
    ap.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "outputs" / "watchdog")
    args = ap.parse_args()

    episodes = load_dataset(args.telemetry_dir)
    traces = [extract_raw_traces(ep) for ep in episodes]

    configs_single = [
        ("ACC delta (m=2)", dict(kind="acc_delta", persistence=2)),
        ("ACC traj (m=2)", dict(kind="acc_traj", persistence=2)),
        ("LLMD vlm per_task pca=16", dict(kind="llmd", llmd_slice="vlm_prefix", llmd_scope="per_task", pca_dim=16, persistence=2)),
        ("LLMD vlm pooled pca=32", dict(kind="llmd", llmd_slice="vlm_prefix", llmd_scope="pooled", pca_dim=32, persistence=2)),
        ("LLMD expert per_task pca=16", dict(kind="llmd", llmd_slice="expert_suffix", llmd_scope="per_task", pca_dim=16, persistence=2)),
        ("LLMD expert per_task pca=32", dict(kind="llmd", llmd_slice="expert_suffix", llmd_scope="per_task", pca_dim=32, persistence=2)),
        ("LLMD expert pooled pca=32", dict(kind="llmd", llmd_slice="expert_suffix", llmd_scope="pooled", pca_dim=32, persistence=2)),
        ("LLMD concat per_task pca=16", dict(kind="llmd", llmd_slice="concat", llmd_scope="per_task", pca_dim=16, persistence=2)),
        ("LLMD concat pooled pca=32", dict(kind="llmd", llmd_slice="concat", llmd_scope="pooled", pca_dim=32, persistence=2)),
        ("Kin Stall (disp60, m=2)", dict(kind="stall", persistence=2)),
        ("Kin Osc (path/disp, m=2)", dict(kind="osc", persistence=2)),
        ("Kin EmptyGrasp (gated, m=2)", dict(kind="empty", persistence=2)),
    ]

    results = []
    for label, kw in configs_single:
        results.append(run_loeo_single_detector(episodes, traces, name=label, **kw))

    # Pick best single LLMD & ACC variants based on AUROC (t<=320)
    best_llmd_candidates = [
        ("expert_suffix", "per_task", 16),
        ("expert_suffix", "per_task", 32),
        ("expert_suffix", "pooled", 32),
        ("vlm_prefix", "per_task", 16),
        ("concat", "per_task", 16),
    ]
    best_llmd_cfg = max(
        best_llmd_candidates,
        key=lambda c: next(
            r["auroc_t320"]
            for r in results
            if r["name"] == f"LLMD {'vlm' if c[0]=='vlm_prefix' else ('expert' if c[0]=='expert_suffix' else 'concat')} {c[1]} pca={c[2]}"
        ),
    )
    best_acc_kind = "acc_traj" if results[1]["auroc_t320"] >= results[0]["auroc_t320"] else "acc_delta"

    fused_specs = [
        ("Fused: ACC(traj) + LLMD", dict(acc_kind="acc_traj", use_acc=True, use_llmd=True, use_kin=False)),
        ("Fused: ACC(delta) + LLMD", dict(acc_kind="acc_delta", use_acc=True, use_llmd=True, use_kin=False)),
        ("Fused: ACC(traj) + Kin", dict(acc_kind="acc_traj", use_acc=True, use_llmd=False, use_kin=True)),
        ("Fused: ACC(delta) + Kin", dict(acc_kind="acc_delta", use_acc=True, use_llmd=False, use_kin=True)),
        ("Fused: LLMD + Kin", dict(acc_kind="acc_traj", use_acc=False, use_llmd=True, use_kin=True)),
        ("Fused: ACC(traj) + LLMD + Kin", dict(acc_kind="acc_traj", use_acc=True, use_llmd=True, use_kin=True)),
        ("Fused: ACC(delta) + LLMD + Kin", dict(acc_kind="acc_delta", use_acc=True, use_llmd=True, use_kin=True)),
    ]

    fused_diagnostics_map: dict[str, list[dict[str, Any]]] = {}
    for label, flags in fused_specs:
        res, diag = run_loeo_fused_detector(
            episodes,
            traces,
            name=label,
            llmd_slice=best_llmd_cfg[0],
            llmd_scope=best_llmd_cfg[1],
            pca_dim=best_llmd_cfg[2],
            **flags,
        )
        results.append(res)
        fused_diagnostics_map[label] = diag

    print("=== STRICT LOEO ABLATION TABLE ===")
    hdr = (
        "Detector | AUROC (Full) | AUROC (t<=320) | AUROC (t<=240) | "
        "Recall @ <=5% FPR (t<=320) | FP (/35) @ <=5% | Recall @ <=10% FPR (t<=320) | FP (/35) @ <=10% | Median Trig (Fails)"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        med = f"{r['median_trigger_step_fails']:.0f}" if r["median_trigger_step_fails"] is not None else "N/A"
        print(
            f"{r['name']} | {r['auroc_full']:.4f} | {r['auroc_t320']:.4f} | {r['auroc_t240']:.4f} | "
            f"{r['tp_5fpr_t320']}/{r['n_fail']} ({r['recall_5fpr_t320']:.1f}%) | {r['fp_5fpr_t320']}/{r['n_succ']} | "
            f"{r['tp_10fpr_t320']}/{r['n_fail']} ({r['recall_10fpr_t320']:.1f}%) | {r['fp_10fpr_t320']}/{r['n_succ']} | {med}"
        )

    # Select winning fused configuration (prioritize Recall @ <=5% FPR t<=320, then AUROC t<=320, then low FP)
    best_fused = max(
        [r for r in results if r["name"].startswith("Fused:")],
        key=lambda r: (r["recall_5fpr_t320"], r["auroc_t320"], r["auroc_full"], -r["fp_5fpr_t320"]),
    )
    winner_name = best_fused["name"]
    winner_flags = dict(fused_specs)[winner_name]
    winner_acc_kind = winner_flags.pop("acc_kind", best_acc_kind)

    print(f"\n=== 15-FAILURE DIAGNOSTIC TABLE ({winner_name}) ===")
    dhdr = "Task | Ep | Earliest Trigger Step | Trigger Reason | Steps Left Before 520"
    print(dhdr)
    print("-" * len(dhdr))
    for d in fused_diagnostics_map[winner_name]:
        t_str = str(d["earliest_trigger_step"]) if d["earliest_trigger_step"] is not None else "MISS"
        print(f"{d['task_id']} | {d['init_state_id']} | {t_str} | {d['reason']} | {d['steps_left_before_520']}")

    wd = fit_and_save_best(
        episodes,
        traces,
        out_dir=args.out_dir,
        acc_kind=winner_acc_kind,
        llmd_slice=best_llmd_cfg[0],
        llmd_scope=best_llmd_cfg[1],
        pca_dim=best_llmd_cfg[2],
        **winner_flags,
    )
    loaded_wd = FailureWatchdog.load(args.out_dir)
    ms_step, ms_replan = benchmark_online_latency(loaded_wd, episodes[0])

    report = {
        "winner": winner_name,
        "best_acc_kind": winner_acc_kind,
        "best_llmd": {"slice": best_llmd_cfg[0], "scope": best_llmd_cfg[1], "pca_dim": best_llmd_cfg[2]},
        "latency_ms_per_step": round(ms_step, 4),
        "latency_ms_per_replan": round(ms_replan, 4),
        "ablation": results,
        "failure_diagnostics": fused_diagnostics_map[winner_name],
    }
    (args.out_dir / "benchmark_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\nSaved calibrated watchdog to {args.out_dir} | Winner={winner_name} | "
        f"Online CPU latency: {ms_step:.4f} ms/step, {ms_replan:.4f} ms/replan"
    )


if __name__ == "__main__":
    main()
