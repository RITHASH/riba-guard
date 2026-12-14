"""Staged A/B Evaluation, Unseen-Seed Generalization, and Split-Screen Demo for Recovery."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.recovery_controller import GuardedRolloutManager, RecoveryConfig, RecoveryController  # noqa: E402
from src.smolvla_runner import EpisodeResult, SmolVLALiberoRunner  # noqa: E402
from src.watchdog import FailureWatchdog  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from lerobot.utils.io_utils import write_video  # noqa: E402


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_recovery_unit_tests(runner: SmolVLALiberoRunner | None = None, wd: FailureWatchdog | None = None) -> None:
    """Fast deterministic unit tests for 6-DOF RecoveryController, Watchdog, live wrist un-twist, and parity."""
    if wd is None:
        wd = FailureWatchdog.load(_REPO_ROOT / "outputs" / "watchdog")
    rc = RecoveryController()

    # 1. Living Room vs Kitchen relative z_ceiling (empty +0.04, hold +0.05, lift +0.14)
    q_init = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rc.reset(np.array([0.0, 0.0, 0.68], dtype=np.float64), q_init)
    assert rc.start_recovery(100, "ACC", np.array([0.0, 0.0, 0.65]), q_init)
    assert abs(rc._target_z - 0.72) < 1e-6, f"Unexpected Living Room target_z: {rc._target_z}"

    rc.reset(np.array([0.0, 0.0, 1.175], dtype=np.float64), q_init)
    assert rc.start_recovery(100, "LLMD", np.array([0.0, 0.0, 1.05]), q_init)
    assert abs(rc._target_z - 1.19) < 1e-6, f"Unexpected Kitchen target_z: {rc._target_z}"

    # 2. Grasp-aware Case A vs Case B classification (0.007 m min holding width)
    rc.reset(np.array([0.0, 0.0, 0.68]), q_init)
    for _ in range(6):
        rc.record_observation(np.array([0.0, 0.0, 0.55]), np.array([0.039, -0.039]), np.array([0, 0, 0, 0, 0, 0, -1.0]))
    assert rc.classify_holding() is False

    for _ in range(6):
        rc.record_observation(np.array([0.0, 0.0, 0.55]), np.array([0.005, -0.005]), np.array([0, 0, 0, 0, 0, 0, 1.0]))
    assert rc.classify_holding() is True  # 10 mm thin handle held

    for _ in range(6):
        rc.record_observation(np.array([0.0, 0.0, 0.55]), np.array([0.002, -0.002]), np.array([0, 0, 0, 0, 0, 0, 1.0]))
    assert rc.classify_holding() is False  # 4 mm empty closed gripper

    # 3. 6-DOF Home-Hover Manifold Retreat & HOLD partial pull (0.14 m) + Retry 1/2 lateral offsets
    init_xy = np.array([-0.05, 0.00])
    rc.reset(np.array([-0.05, 0.00, 0.68]), q_init)
    t_empty_1 = rc._select_retreat_xy(np.array([-0.05, -0.25]), retry_idx=1, holding=False)
    t_empty_2 = rc._select_retreat_xy(np.array([-0.05, -0.25]), retry_idx=2, holding=False)
    assert abs(t_empty_1[1] - 0.00) < 1e-6 and abs(t_empty_1[0] - (-0.05 - 0.06)) < 1e-6
    assert np.linalg.norm(t_empty_2 - t_empty_1) >= 0.12

    t_hold_1 = rc._select_retreat_xy(np.array([-0.05, -0.33]), retry_idx=1, holding=True)
    assert abs(np.linalg.norm(t_hold_1[:2] - np.array([-0.05, -0.33])) - np.hypot(0.14, 0.05)) < 1e-5

    # 4. Early ACC (m=3 for t < 150) and Osc (m=3) persistence checks + cooldown=80
    rc.reset(np.array([0.0, 0.0, 0.68]), q_init)
    wd.reset(0)
    in_dist_feat = np.zeros(1680, dtype=np.float32)
    if 0 in wd.llmd_per_task:
        in_dist_feat[960:] = wd.llmd_per_task[0].mean_x.astype(np.float32)
    chunk_a = np.zeros((50, 7), dtype=np.float64)
    chunk_b = np.zeros((50, 7), dtype=np.float64)
    chunk_a[:, :3] = -0.5
    chunk_b[:, :3] = 0.5  # opposite directions -> ACC=2.0 > acc_thresh (~1.29)
    wd._prev_chunk = chunk_a.copy()
    wd._replan_count = 1
    d_early1 = wd.update_chunk(100, chunk_b, in_dist_feat, task_id=0)
    wd._prev_chunk = chunk_a.copy()
    d_early2 = wd.update_chunk(110, chunk_b, in_dist_feat, task_id=0)
    assert d_early1.triggered is False and d_early2.triggered is False, "Early ACC triggered before m=3!"
    wd._prev_chunk = chunk_a.copy()
    d_early3 = wd.update_chunk(120, chunk_b, in_dist_feat, task_id=0)
    assert d_early3.triggered is True and d_early3.reason == "ACC", f"Got {d_early3}"

    assert rc.start_recovery(120, "ACC", np.array([0.0, 0.0, 0.55]), q_init) is True
    for s in range(120, 165):
        a = rc.step_action(s, np.array([0.0, 0.0, 0.75]), wd, curr_eef_quat=q_init)
        if a is None:
            end_s = s
            break
    assert not rc.is_recovering
    assert wd._cooldown_until_step == end_s + 80
    assert wd._post_recovery_until_step == end_s + 120
    assert rc.start_recovery(230, "Osc", np.array([0.0, 0.0, 0.55]), q_init) is True
    for s in range(230, 275):
        a = rc.step_action(s, np.array([0.0, 0.0, 0.75]), wd, curr_eef_quat=q_init)
        if a is None:
            break
    assert rc.start_recovery(360, "ACC", np.array([0.0, 0.0, 0.55]), q_init) is False

    # 5. Live 15-step LiberoEnv wrist un-twist verification + 6. Fresh-env deterministic-prefix parity check
    if runner is None:
        runner = SmolVLALiberoRunner(model_dir=_REPO_ROOT / "models" / "smolvla_libero", seed=1000)

    from src.recovery_controller import _quat_ang_deg
    from src.smolvla_runner import _extract_proprio_step

    vec_w = runner._build_vec_env(0)
    try:
        obs_w, _ = vec_w.reset(seed=[1000])
        p0, q0, _, _ = _extract_proprio_step(obs_w)
        for _ in range(10):
            obs_w, _, _, _, _ = vec_w.step(np.array([[0.0, 0.0, 0.0, 0.4, -0.35, 0.3, -1.0]], dtype=np.float32))
        p_tw, q_tw, _, _ = _extract_proprio_step(obs_w)
        err_before = _quat_ang_deg(q_tw, q0)
        assert err_before > 20.0, f"Twist too small: {err_before:.2f}"
        rc_live = RecoveryController()
        rc_live.reset(p0, q0)
        assert rc_live.start_recovery(50, "ACC", p_tw, q_tw)
        for st_i in range(15):
            pc, qc, _, _ = _extract_proprio_step(obs_w)
            act = rc_live.step_action(50 + st_i, pc, wd, curr_eef_quat=qc)
            if act is None:
                break
            obs_w, _, _, _, _ = vec_w.step(act[None, :])
        _, q_after, _, _ = _extract_proprio_step(obs_w)
        err_after = _quat_ang_deg(q_after, q0)
        assert err_after < 8.0, f"Wrist un-twist failed: before={err_before:.2f}, after={err_after:.2f}"
        print(f"[WRIST TEST] LiberoEnv un-twist: {err_before:.2f} deg -> {err_after:.2f} deg (< 8 deg PASS).")
    finally:
        vec_w.close()

    ep_seed = 4002
    ep_base = runner.run_episode(3, 2, seed=ep_seed, max_steps=260, vec_env=None, record_video=False)
    mgr = GuardedRolloutManager(wd, RecoveryController())
    ep_guard = runner.run_episode(
        3, 2, seed=ep_seed, max_steps=260, vec_env=None, callbacks=mgr.build_callbacks(), record_video=False
    )
    t_check = mgr.recovery.events[0].trigger_step if mgr.recovery.events else min(ep_base.total_steps, ep_guard.total_steps)
    act_diff = float(np.max(np.abs(ep_base.executed_actions[:t_check] - ep_guard.executed_actions[:t_check])))
    eef_diff = float(np.max(np.abs(ep_base.eef_pos[: t_check + 1] - ep_guard.eef_pos[: t_check + 1])))
    assert act_diff == 0.0, f"Prefix action mismatch before t={t_check}: {act_diff}"
    assert eef_diff == 0.0, f"Prefix EEF mismatch before t={t_check}: {eef_diff}"
    print(f"[PARITY TEST] Base vs Guarded identical for {t_check} steps (max_act_diff={act_diff}, max_eef_diff={eef_diff}).")

    print("[UNIT TESTS] All 6-DOF RecoveryController, Watchdog, Wrist Un-Twist, & Parity checks PASSED.")


def _guarded_outcome(ep: EpisodeResult) -> tuple[bool, bool]:
    succ_520 = bool(ep.success and ep.success_step >= 0 and ep.success_step < 520)
    succ_650 = bool(ep.success)
    return succ_520, succ_650


def run_stage1_dev(
    runner: SmolVLALiberoRunner,
    wd: FailureWatchdog,
    baseline_manifest: dict[str, Any],
    out_dir: Path,
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> dict[str, Any]:
    """Run paired Base vs. Guarded Stage 1 on the 15 baseline failures + Task 3 ep 1 (FP episode)."""
    stage_dir = out_dir / "stage1_dev"
    vid_dir = stage_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    targets: list[dict[str, Any]] = []
    for rec in baseline_manifest["episodes"]:
        if (not rec["success"]) or (int(rec["task_id"]) == 3 and int(rec["init_state_id"]) == 1):
            targets.append(rec)

    results: list[dict[str, Any]] = []
    for rec in targets:
        tid = int(rec["task_id"])
        ep_id = int(rec["init_state_id"])
        ep_seed = int(seed) + tid * 1000 + ep_id

        ep_base = runner.run_episode(
            task_id=tid,
            init_state_id=ep_id,
            seed=ep_seed,
            max_steps=max_steps,
            vec_env=None,
            callbacks=None,
            record_video=False,
        )
        b520, b650 = _guarded_outcome(ep_base)

        mgr = GuardedRolloutManager(wd, RecoveryController())
        ep_guard = runner.run_episode(
            task_id=tid,
            init_state_id=ep_id,
            seed=ep_seed,
            max_steps=max_steps,
            vec_env=None,
            callbacks=mgr.build_callbacks(),
            record_video=True,
        )
        g520, g650 = _guarded_outcome(ep_guard)
        events = mgr.export_events()
        vid_path = vid_dir / f"task_{tid}_ep_{ep_id:03d}.mp4"
        write_video(str(vid_path), np.stack(ep_guard.video_frames, axis=0), fps=runner.env_cfg.fps)

        row = {
            "task_id": tid,
            "init_state_id": ep_id,
            "seed": ep_seed,
            "base_success_520": b520,
            "base_success_650": b650,
            "base_success_step": int(ep_base.success_step),
            "guarded_success_520": g520,
            "guarded_success_650": g650,
            "guarded_success_step": int(ep_guard.success_step),
            "total_steps": int(ep_guard.total_steps),
            "runtime_s": round(ep_base.runtime_s + ep_guard.runtime_s, 2),
            "retries_used": len(events),
            "events": events,
            "video_path": str(vid_path),
        }
        results.append(row)
        trig_str = "; ".join(f"({e['trigger_step']}, {e['reason']}, {e['mode']})" for e in events) or "None"
        print(
            f"[STAGE 1 PAIRED] task={tid} ep={ep_id} seed={ep_seed} | "
            f"Base(<=520={b520}, <=650={b650}@{ep_base.success_step}) vs "
            f"Guarded(<=520={g520}, <=650={g650}@{ep_guard.success_step}) | "
            f"retries={len(events)} [{trig_str}]"
        )

    print("\n=== STAGE 1: 16-EPISODE PAIRED TABLE (15 BASELINE FAILS + TASK 3 EP 1 FP) ===")
    hdr = "Task | Ep | Base (<=520) | Base (<=650) | Guarded (<=520) | Guarded (<=650) | Triggers (step, reason, mode) | Retries"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        b520_s = f"PASS@{r['base_success_step']}" if r["base_success_520"] else "FAIL"
        b650_s = f"PASS@{r['base_success_step']}" if r["base_success_650"] else "FAIL"
        g520_s = f"PASS@{r['guarded_success_step']}" if r["guarded_success_520"] else "FAIL"
        g650_s = f"PASS@{r['guarded_success_step']}" if r["guarded_success_650"] else "FAIL"
        trig_str = "; ".join(f"({e['trigger_step']}, {e['reason']}, {e['mode']})" for e in r["events"]) or "None"
        print(
            f"{r['task_id']} | {r['init_state_id']} | {b520_s} | {b650_s} | {g520_s} | {g650_s} | "
            f"{trig_str} | {r['retries_used']}"
        )

    b_pass_520 = sum(1 for r in results if r["base_success_520"])
    b_pass_650 = sum(1 for r in results if r["base_success_650"])
    g_pass_520 = sum(1 for r in results if r["guarded_success_520"])
    g_pass_650 = sum(1 for r in results if r["guarded_success_650"])
    rescued_520 = sum(1 for r in results if (not r["base_success_520"]) and r["guarded_success_520"])
    rescued_650 = sum(1 for r in results if (not r["base_success_650"]) and r["guarded_success_650"])
    regressed_650 = sum(1 for r in results if r["base_success_650"] and (not r["guarded_success_650"]))
    payload = {
        "base_pass_520": b_pass_520,
        "base_pass_650": b_pass_650,
        "guarded_pass_520": g_pass_520,
        "guarded_pass_650": g_pass_650,
        "paired_rescued_520": rescued_520,
        "paired_rescued_650": rescued_650,
        "paired_regressed_650": regressed_650,
        "episodes": results,
    }
    write_json(stage_dir / "stage1_results.json", payload)
    print(
        f"\nStage 1 Paired Summary: Base <=520={b_pass_520}/16, <=650={b_pass_650}/16 | "
        f"Guarded <=520={g_pass_520}/16, <=650={g_pass_650}/16 | "
        f"Causal Rescues(<=520={rescued_520}, <=650={rescued_650}), Regressions(<=650)={regressed_650}"
    )
    return payload


def run_stage2_paired_50(
    runner: SmolVLALiberoRunner,
    wd: FailureWatchdog,
    baseline_manifest: dict[str, Any],
    out_dir: Path,
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> dict[str, Any]:
    """Run Stage 2: all 50 paired baseline_50 seeds with Guarded SmolVLA."""
    stage_dir = out_dir / "stage2_paired_50"
    stage_dir.mkdir(parents=True, exist_ok=True)
    out_json = stage_dir / "stage2_results.json"

    by_task: dict[int, list[dict[str, Any]]] = {}
    for rec in baseline_manifest["episodes"]:
        by_task.setdefault(int(rec["task_id"]), []).append(rec)

    all_rows: list[dict[str, Any]] = []
    task_tables: list[dict[str, Any]] = []

    for tid in sorted(by_task.keys()):
        task_rows: list[dict[str, Any]] = []
        for rec in sorted(by_task[tid], key=lambda x: int(x["init_state_id"])):
            ep_id = int(rec["init_state_id"])
            ep_seed = int(seed) + tid * 1000 + ep_id
            ep_base = runner.run_episode(
                task_id=tid,
                init_state_id=ep_id,
                seed=ep_seed,
                max_steps=max_steps,
                vec_env=None,
                callbacks=None,
                record_video=False,
            )
            b520, b650 = _guarded_outcome(ep_base)

            mgr = GuardedRolloutManager(wd, RecoveryController())
            ep = runner.run_episode(
                task_id=tid,
                init_state_id=ep_id,
                seed=ep_seed,
                max_steps=max_steps,
                vec_env=None,
                callbacks=mgr.build_callbacks(),
                record_video=False,
            )
            g520, g650 = _guarded_outcome(ep)
            row = {
                "task_id": tid,
                "task_name": ep.task_name,
                "init_state_id": ep_id,
                "seed": ep_seed,
                "base_success_520": b520,
                "base_success_650": b650,
                "base_success_step": int(ep_base.success_step),
                "guarded_success_520": g520,
                "guarded_success_650": g650,
                "guarded_success_step": int(ep.success_step),
                "total_steps": int(ep.total_steps),
                "runtime_s": round(ep_base.runtime_s + ep.runtime_s, 2),
                "events": mgr.export_events(),
            }
            task_rows.append(row)
            all_rows.append(row)
            print(
                f"[STAGE 2] task={tid} ep={ep_id} seed={ep_seed} base(<=520={b520}, <=650={b650}) -> "
                f"g520={g520} g650={g650} step={ep.success_step} retries={len(row['events'])}"
            )

        b_cnt = sum(1 for r in task_rows if r["base_success_520"])
        g520_cnt = sum(1 for r in task_rows if r["guarded_success_520"])
        g650_cnt = sum(1 for r in task_rows if r["guarded_success_650"])
        rescued = sum(1 for r in task_rows if (not r["base_success_520"]) and r["guarded_success_650"])
        regressed = sum(1 for r in task_rows if r["base_success_520"] and (not r["guarded_success_650"]))
        task_tables.append(
            {
                "task_id": tid,
                "task_name": task_rows[0]["task_name"],
                "n": len(task_rows),
                "base_520": b_cnt,
                "guarded_520": g520_cnt,
                "guarded_650": g650_cnt,
                "rescued": rescued,
                "regressed": regressed,
                "net_uplift_650": g650_cnt - b_cnt,
            }
        )
        write_json(out_json, {"tasks": task_tables, "episodes": all_rows})

    print("\n=== STAGE 2: 50-EPISODE PAIRED A/B TABLE ===")
    hdr = "Task | Base (<=520) | Guarded (<=520) | Guarded (<=650) | Rescued (F->T) | Regressed (T->F) | Net Uplift"
    print(hdr)
    print("-" * len(hdr))
    for ts in task_tables:
        print(
            f"{ts['task_id']} | {ts['base_520']}/{ts['n']} ({100*ts['base_520']/ts['n']:.0f}%) | "
            f"{ts['guarded_520']}/{ts['n']} ({100*ts['guarded_520']/ts['n']:.0f}%) | "
            f"{ts['guarded_650']}/{ts['n']} ({100*ts['guarded_650']/ts['n']:.0f}%) | "
            f"{ts['rescued']} | {ts['regressed']} | {ts['net_uplift_650']:+d}"
        )
    tot_b = sum(t["base_520"] for t in task_tables)
    tot_g520 = sum(t["guarded_520"] for t in task_tables)
    tot_g650 = sum(t["guarded_650"] for t in task_tables)
    tot_res = sum(t["rescued"] for t in task_tables)
    tot_reg = sum(t["regressed"] for t in task_tables)
    print(
        f"ALL | {tot_b}/50 ({2*tot_b:.1f}%) | {tot_g520}/50 ({2*tot_g520:.1f}%) | "
        f"{tot_g650}/50 ({2*tot_g650:.1f}%) | {tot_res} | {tot_reg} | {tot_g650 - tot_b:+d}"
    )
    payload = {"tasks": task_tables, "episodes": all_rows}
    write_json(out_json, payload)
    return payload


def run_stage3_unseen_20(
    runner: SmolVLALiberoRunner,
    wd: FailureWatchdog,
    out_dir: Path,
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> dict[str, Any]:
    """Run Stage 3: 20 unseen seeds (init_states 10..19 on tasks 0 and 4), Base vs Guarded at <=520 & <=650."""
    stage_dir = out_dir / "stage3_unseen_20"
    stage_dir.mkdir(parents=True, exist_ok=True)
    out_json = stage_dir / "stage3_results.json"

    rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for tid in (0, 4):
        task_rows: list[dict[str, Any]] = []
        for init_id in range(10, 20):
            ep_seed = int(seed) + tid * 1000 + init_id
            ep_base = runner.run_episode(
                task_id=tid,
                init_state_id=init_id,
                seed=ep_seed,
                max_steps=max_steps,
                vec_env=None,
                callbacks=None,
                record_video=False,
            )
            b520, b650 = _guarded_outcome(ep_base)

            mgr = GuardedRolloutManager(wd, RecoveryController())
            ep_guard = runner.run_episode(
                task_id=tid,
                init_state_id=init_id,
                seed=ep_seed,
                max_steps=max_steps,
                vec_env=None,
                callbacks=mgr.build_callbacks(),
                record_video=False,
            )
            g520, g650 = _guarded_outcome(ep_guard)

            row = {
                "task_id": tid,
                "init_state_id": init_id,
                "seed": ep_seed,
                "base_520": b520,
                "base_650": b650,
                "base_success_step": int(ep_base.success_step),
                "guarded_520": g520,
                "guarded_650": g650,
                "guarded_success_step": int(ep_guard.success_step),
                "events": mgr.export_events(),
            }
            task_rows.append(row)
            rows.append(row)
            print(
                f"[STAGE 3 UNSEEN] task={tid} init={init_id} "
                f"Base(<=520={b520}, <=650={b650}) vs Guarded(<=520={g520}, <=650={g650}) "
                f"retries={len(row['events'])}"
            )

        summaries.append(
            {
                "task_id": tid,
                "n": 10,
                "base_520": sum(1 for r in task_rows if r["base_520"]),
                "base_650": sum(1 for r in task_rows if r["base_650"]),
                "guarded_520": sum(1 for r in task_rows if r["guarded_520"]),
                "guarded_650": sum(1 for r in task_rows if r["guarded_650"]),
                "rescued_650": sum(1 for r in task_rows if (not r["base_650"]) and r["guarded_650"]),
                "regressed_650": sum(1 for r in task_rows if r["base_650"] and (not r["guarded_650"])),
            }
        )
        write_json(out_json, {"tasks": summaries, "episodes": rows})

    print("\n=== STAGE 3: 20 UNSEEN SEEDS (INIT STATES 10..19, TASKS 0 & 4) ===")
    for s in summaries:
        print(
            f"Task {s['task_id']}: Base <=520={s['base_520']}/10, Base <=650={s['base_650']}/10 | "
            f"Guarded <=520={s['guarded_520']}/10, Guarded <=650={s['guarded_650']}/10 | "
            f"Rescued={s['rescued_650']}, Regressed={s['regressed_650']}"
        )
    return {"tasks": summaries, "episodes": rows}


def _annotate_frame(frame: np.ndarray, title: str, banner: str, color_bgr: tuple[int, int, int]) -> np.ndarray:
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    h, w, _ = img.shape
    bar_h = 46
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:bar_h, :] = (24, 24, 28)
    canvas[bar_h:, :] = img
    cv2.rectangle(canvas, (0, 0), (w, 4), color_bgr, thickness=-1)
    cv2.putText(canvas, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, banner, (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color_bgr, 1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def run_stage4_demo(
    runner: SmolVLALiberoRunner,
    wd: FailureWatchdog,
    out_dir: Path,
    *,
    demo_path: Path,
    max_steps: int = 650,
    seed: int = 1000,
) -> Path:
    """Render side-by-side Base vs Guarded split-screen video for the cleanest rescued episode."""
    candidate: tuple[int, int, int] | None = None
    for json_name in ("stage2_results.json", "stage1_results.json"):
        p = out_dir / ("stage2_paired_50" if "2" in json_name else "stage1_dev") / json_name
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            rescued = [
                r
                for r in data["episodes"]
                if (not r.get("base_success_520", r.get("base_success", False))) and r["guarded_success_650"] and r.get("events")
            ]
            if rescued:
                rescued.sort(key=lambda r: (not r["guarded_success_520"], r["guarded_success_step"]))
                best = rescued[0]
                candidate = (int(best["task_id"]), int(best["init_state_id"]), int(best.get("seed", seed + int(best["init_state_id"]))))
                break

    if candidate is None:
        candidate = (0, 0, seed)

    tid, init_id, ep_seed = candidate
    vec_env = runner._build_vec_env(tid)
    try:
        ep_base = runner.run_episode(task_id=tid, init_state_id=init_id, seed=ep_seed, max_steps=520, vec_env=vec_env, record_video=True)
        mgr = GuardedRolloutManager(wd, RecoveryController())
        ep_guard = runner.run_episode(
            task_id=tid,
            init_state_id=init_id,
            seed=ep_seed,
            max_steps=max_steps,
            vec_env=vec_env,
            callbacks=mgr.build_callbacks(),
            record_video=True,
        )
    finally:
        vec_env.close()

    n_frames = max(len(ep_base.video_frames), len(ep_guard.video_frames))
    labels = ["MONITORING"] + mgr.step_labels
    composite_frames: list[np.ndarray] = []

    for idx in range(n_frames):
        f_b = ep_base.video_frames[min(idx, len(ep_base.video_frames) - 1)]
        b_done = idx >= len(ep_base.video_frames) - 1
        b_banner = f"STEP {min(idx, ep_base.total_steps)} | {'SUCCESS' if (b_done and ep_base.success) else ('TIMEOUT / FAIL' if b_done else 'BASE POLICY')}"
        b_color = (60, 210, 90) if (b_done and ep_base.success) else ((60, 70, 230) if b_done else (200, 200, 200))
        left = _annotate_frame(f_b, f"Base SmolVLA (Task {tid}, Ep {init_id})", b_banner, b_color)

        f_g = ep_guard.video_frames[min(idx, len(ep_guard.video_frames) - 1)]
        lbl = labels[min(idx, len(labels) - 1)]
        if "SUCCESS" in lbl:
            g_color = (60, 220, 90)
        elif "ALERT" in lbl:
            g_color = (40, 80, 255)
        elif "RECOVERING" in lbl:
            g_color = (0, 195, 255)
        elif "RESUMED" in lbl:
            g_color = (240, 200, 50)
        else:
            g_color = (210, 210, 210)
        g_banner = f"STEP {min(idx, ep_guard.total_steps)} | {lbl}"
        right = _annotate_frame(f_g, "SmolVLA + Watchdog + Recovery", g_banner, g_color)

        composite_frames.append(np.concatenate([left, right], axis=1))

    demo_path.parent.mkdir(parents=True, exist_ok=True)
    write_video(str(demo_path), np.stack(composite_frames, axis=0), fps=runner.env_cfg.fps)
    print(f"[STAGE 4] Split-screen demo saved to {demo_path} (Task {tid}, Ep {init_id})")
    return demo_path


def run_key8_paired_check(
    runner: SmolVLALiberoRunner,
    wd: FailureWatchdog,
    out_dir: Path,
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> dict[str, Any]:
    """Run paired Base vs. Guarded check ONLY on the 8 key Task 0 / Task 4 seeds."""
    stage_dir = out_dir / "key8_check"
    vid_dir = stage_dir / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)

    key8_specs = [
        (0, 0, "A (Attractor)"),
        (0, 2, "A (Attractor)"),
        (0, 4, "A (Twist/Regress)"),
        (0, 5, "B+C (Late+Toppled)"),
        (0, 7, "C (Toppled+Twist)"),
        (0, 8, "A (Attractor)"),
        (4, 2, "A (Hold Attractor)"),
        (4, 7, "C (Toppled+Late)"),
    ]

    results: list[dict[str, Any]] = []
    for tid, ep_id, cls_label in key8_specs:
        ep_seed = int(seed) + tid * 1000 + ep_id

        ep_base = runner.run_episode(
            task_id=tid,
            init_state_id=ep_id,
            seed=ep_seed,
            max_steps=max_steps,
            vec_env=None,
            callbacks=None,
            record_video=False,
        )
        b520, b650 = _guarded_outcome(ep_base)

        mgr = GuardedRolloutManager(wd, RecoveryController())
        ep_guard = runner.run_episode(
            task_id=tid,
            init_state_id=ep_id,
            seed=ep_seed,
            max_steps=max_steps,
            vec_env=None,
            callbacks=mgr.build_callbacks(),
            record_video=True,
        )
        g520, g650 = _guarded_outcome(ep_guard)
        events = mgr.export_events()
        vid_path = vid_dir / f"task_{tid}_ep_{ep_id:03d}.mp4"
        write_video(str(vid_path), np.stack(ep_guard.video_frames, axis=0), fps=runner.env_cfg.fps)

        row = {
            "task_id": tid,
            "init_state_id": ep_id,
            "class_label": cls_label,
            "seed": ep_seed,
            "base_success_520": b520,
            "base_success_650": b650,
            "base_success_step": int(ep_base.success_step),
            "guarded_success_520": g520,
            "guarded_success_650": g650,
            "guarded_success_step": int(ep_guard.success_step),
            "total_steps": int(ep_guard.total_steps),
            "runtime_s": round(ep_base.runtime_s + ep_guard.runtime_s, 2),
            "retries_used": len(events),
            "events": events,
            "video_path": str(vid_path),
        }
        results.append(row)
        trig_str = "; ".join(f"({e['trigger_step']}, {e['reason']}, {e['mode']})" for e in events) or "None"
        wrist_str = "; ".join(f"{e['wrist_deg_before']}->{e['wrist_deg_after']}" for e in events) or "—"
        print(
            f"[KEY-8] task={tid} ep={ep_id} ({cls_label}) | "
            f"Base(<=520={b520}, <=650={b650}@{ep_base.success_step}) vs "
            f"Guarded(<=520={g520}, <=650={g650}@{ep_guard.success_step}) | "
            f"wrist={wrist_str} retries={len(events)} [{trig_str}]",
            flush=True,
        )

    print("\n=== KEY 8 SEEDS PAIRED TABLE ===")
    hdr = (
        "Task | Ep | Class | Base (<=520) | Base (<=650) | Guarded (<=520) | Guarded (<=650) | "
        "Wrist Deg (Before->After) | Triggers (step, reason, mode) | Retries"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        b520_s = f"PASS@{r['base_success_step']}" if r["base_success_520"] else "FAIL"
        b650_s = f"PASS@{r['base_success_step']}" if r["base_success_650"] else "FAIL"
        g520_s = f"PASS@{r['guarded_success_step']}" if r["guarded_success_520"] else "FAIL"
        g650_s = f"PASS@{r['guarded_success_step']}" if r["guarded_success_650"] else "FAIL"
        wrist_s = "; ".join(f"{e['wrist_deg_before']}->{e['wrist_deg_after']}" for e in r["events"]) or "—"
        trig_s = "; ".join(f"({e['trigger_step']}, {e['reason']}, {e['mode']})" for e in r["events"]) or "None"
        print(
            f"{r['task_id']} | {r['init_state_id']} | {r['class_label']} | {b520_s} | {b650_s} | "
            f"{g520_s} | {g650_s} | {wrist_s} | {trig_s} | {r['retries_used']}"
        )

    b_520 = sum(1 for r in results if r["base_success_520"])
    b_650 = sum(1 for r in results if r["base_success_650"])
    g_520 = sum(1 for r in results if r["guarded_success_520"])
    g_650 = sum(1 for r in results if r["guarded_success_650"])
    rescued = sum(1 for r in results if (not r["base_success_650"]) and r["guarded_success_650"])
    regressed = sum(1 for r in results if r["base_success_650"] and (not r["guarded_success_650"]))
    payload = {
        "base_pass_520": b_520,
        "base_pass_650": b_650,
        "guarded_pass_520": g_520,
        "guarded_pass_650": g_650,
        "rescued_650": rescued,
        "regressed_650": regressed,
        "episodes": results,
    }
    write_json(stage_dir / "key8_results.json", payload)
    print(
        f"\nKey-8 Summary: Base <=520={b_520}/8, <=650={b_650}/8 | "
        f"Guarded <=520={g_520}/8, <=650={g_650}/8 | Rescued={rescued}, Regressed={regressed}",
        flush=True,
    )
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, choices=[1, 2, 3, 4], default=1)
    ap.add_argument("--key-8", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=_REPO_ROOT / "models" / "smolvla_libero")
    ap.add_argument("--watchdog-dir", type=Path, default=_REPO_ROOT / "outputs" / "watchdog")
    ap.add_argument("--baseline-manifest", type=Path, default=_REPO_ROOT / "outputs" / "telemetry" / "baseline_50" / "manifest.json")
    ap.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "outputs" / "recovery")
    ap.add_argument("--demo-path", type=Path, default=_REPO_ROOT / "outputs" / "demo" / "recovery_splitscreen.mp4")
    ap.add_argument("--max-steps", type=int, default=650)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    if args.unit_test:
        run_recovery_unit_tests()
        if not args.all and not args.key_8 and "--stage" not in sys.argv:
            return

    wd = FailureWatchdog.load(args.watchdog_dir)
    runner = SmolVLALiberoRunner(model_dir=args.model_dir, seed=args.seed)
    baseline_manifest = json.loads(args.baseline_manifest.read_text(encoding="utf-8"))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if args.key_8:
        run_key8_paired_check(runner, wd, args.out_dir, max_steps=args.max_steps, seed=args.seed)
        return

    stages = [1, 2, 3, 4] if args.all else [args.stage]
    for st in stages:
        if st == 1:
            run_stage1_dev(runner, wd, baseline_manifest, args.out_dir, max_steps=args.max_steps, seed=args.seed)
        elif st == 2:
            run_stage2_paired_50(runner, wd, baseline_manifest, args.out_dir, max_steps=args.max_steps, seed=args.seed)
        elif st == 3:
            run_stage3_unseen_20(runner, wd, args.out_dir, max_steps=args.max_steps, seed=args.seed)
        elif st == 4:
            run_stage4_demo(runner, wd, args.out_dir, demo_path=args.demo_path, max_steps=args.max_steps, seed=args.seed)


if __name__ == "__main__":
    main()
