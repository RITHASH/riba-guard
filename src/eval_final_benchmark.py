"""Final Runtime Fault-Tolerant Middleware Benchmark & Showcase Demo Renderer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from lerobot.utils.io_utils import write_video  # noqa: E402

from src.eval_two_track import FAULT_TYPES, FaultInjectorCallbacks, _outcome, _write_json  # noqa: E402
from src.recovery_controller import GuardedRolloutManager, RecoveryConfig, RecoveryController  # noqa: E402
from src.smolvla_runner import EpisodeResult, RolloutCallbacks, SmolVLALiberoRunner  # noqa: E402
from src.watchdog import FailureWatchdog  # noqa: E402


# Exact 15 verified clean passing seeds from Track A
CLEAN_15_SEEDS: list[tuple[int, int]] = [
    (0, 1), (0, 3), (0, 4),
    (1, 0), (1, 2), (1, 3),
    (2, 0), (2, 2), (2, 3),
    (3, 0), (3, 3), (3, 4),
    (4, 0), (4, 3), (4, 9),
]

# Candidate scan order per task to lock 6 clean passing seeds per task (30 total)
CANDIDATE_POOLS: dict[int, list[int]] = {
    0: [1, 3, 4] + [i for i in range(10, 50)],
    1: [0, 2, 3, 1, 4, 5, 6, 7, 9] + [i for i in range(10, 50)],
    2: [0, 2, 3, 4, 5, 6, 7, 8, 9] + [i for i in range(10, 50)],
    3: [0, 3, 4, 1, 2, 5, 6, 7, 8, 9] + [i for i in range(10, 50)],
    4: [0, 3, 9, 1, 5, 8] + [i for i in range(10, 50)],
}

FAULT_DISPLAY_NAME: dict[str, str] = {
    "BUMP_TWIST": "ARM BUMP + ~29 DEG TWIST",
    "GRASP_SLIP": "MID-AIR GRASP SLIP",
    "OBJ_NUDGE": "TARGET OBJECT NUDGE (4.5 CM)",
}


def _load_clean_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    return {}


def _save_clean_cache(cache_path: Path, cache: dict[str, dict[str, Any]]) -> None:
    _write_json(cache_path, cache)


def _get_or_verify_base_clean(
    runner: SmolVLALiberoRunner,
    tid: int,
    ep_id: int,
    cache: dict[str, dict[str, Any]],
    cache_path: Path,
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> dict[str, Any]:
    key = f"{tid}:{ep_id}"
    if key in cache:
        return cache[key]
    ep_seed = int(seed) + tid * 1000 + ep_id
    ep = runner.run_episode(tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, record_video=False)
    s520, s650 = _outcome(ep)
    rec = {
        "task_id": tid,
        "init_state_id": ep_id,
        "seed": ep_seed,
        "task_name": ep.task_name,
        "task_description": ep.task_description,
        "base_clean_520": s520,
        "base_clean_650": s650,
        "base_clean_step": int(ep.success_step),
        "total_steps": int(ep.total_steps),
        "runtime_s": round(float(ep.runtime_s), 2),
    }
    cache[key] = rec
    _save_clean_cache(cache_path, cache)
    print(f"[CLEAN CACHE] task={tid} ep={ep_id} seed={ep_seed} pass={s650}@{ep.success_step}", flush=True)
    return rec


def run_gate_test(
    runner: SmolVLALiberoRunner,
    wd: FailureWatchdog,
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> bool:
    """2-seed surgical gate check: Task 1 ep 3 (OBJ_NUDGE) & Task 3 ep 3 (GRASP_SLIP)."""
    print("=== 2-SEED GATE CHECK (Task 1 ep 3 OBJ_NUDGE & Task 3 ep 3 GRASP_SLIP) ===", flush=True)
    checks = [(1, 3, "OBJ_NUDGE"), (3, 3, "GRASP_SLIP")]
    outcomes: dict[tuple[int, int], dict[str, Any]] = {}

    for tid, ep_id, ftype in checks:
        ep_seed = int(seed) + tid * 1000 + ep_id
        mgr = GuardedRolloutManager(wd, RecoveryController(RecoveryConfig(best_of_k_handoff=1)))
        inner = mgr.build_callbacks()
        trace: list[dict[str, Any]] = []

        def _wrapped_chunk(step: int, chunk: np.ndarray, feat: np.ndarray, obs: dict[str, Any], _in=inner, _tr=trace, _mgr=mgr):
            res = _in.on_chunk_predicted(step, chunk, feat, obs)
            sc = _mgr.watchdog._latest_scores
            if sc and (sc.get("fused_score", 0.0) > 0.9 or 170 <= step <= 230):
                _tr.append(
                    {
                        "step": int(step),
                        "disp_w": round(float(sc.get("disp_w", 1.0)), 4),
                        "llmd": round(float(sc.get("llmd", 0.0)), 2),
                        "acc": round(float(sc.get("acc", 0.0)), 3),
                        "fused": round(float(sc.get("fused_score", 0.0)), 3),
                        "consec": int(_mgr.watchdog._consec_anomalies),
                    }
                )
            return res

        cbs_log = RolloutCallbacks(
            on_episode_start=inner.on_episode_start,
            get_override_action=inner.get_override_action,
            on_chunk_predicted=_wrapped_chunk,
            on_step_executed=inner.on_step_executed,
        )
        fi = FaultInjectorCallbacks(runner, ftype, inner=cbs_log)
        ep = runner.run_episode(tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, callbacks=fi.build(), record_video=False)
        events = mgr.export_events()
        outcomes[(tid, ep_id)] = {"success": bool(ep.success), "step": int(ep.success_step), "events": events}
        trig_str = "; ".join(f"({e['trigger_step']}, {e['reason']}, {e['mode']})" for e in events) or "None"
        print(f"[GATE] task={tid} ep={ep_id} fault={ftype}@{fi.fault_start_step} -> pass={ep.success}@{ep.success_step} events=[{trig_str}]", flush=True)
        print(f"[GATE TRACE 170..230 / high fused]: {trace[:10]}", flush=True)

    ok_1_3 = outcomes[(1, 3)]["success"]
    ok_3_3 = outcomes[(3, 3)]["success"]
    print(f"[GATE RESULT] Task 1 ep 3 PASS={ok_1_3} | Task 3 ep 3 PASS={ok_3_3}", flush=True)
    return bool(ok_1_3 and ok_3_3)


def run_clean_15_check(
    runner: SmolVLALiberoRunner,
    wd: FailureWatchdog,
    bench_dir: Path,
    cache: dict[str, dict[str, Any]],
    cache_path: Path,
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> dict[str, Any]:
    """Run Clean Zero-Regression Sanity Check across the 15 unperturbed passing seeds."""
    out_json = bench_dir / "clean_15_results.json"
    if out_json.exists():
        existing = json.loads(out_json.read_text(encoding="utf-8"))
        if len(existing.get("episodes", [])) == 15:
            print(f"[CLEAN 15] Loaded completed checkpoint ({existing['guarded_clean_650']}/15).", flush=True)
            return existing

    rows: list[dict[str, Any]] = []
    if out_json.exists():
        rows = json.loads(out_json.read_text(encoding="utf-8")).get("episodes", [])
    done_keys = {(int(r["task_id"]), int(r["init_state_id"])) for r in rows}

    for tid, ep_id in CLEAN_15_SEEDS:
        if (tid, ep_id) in done_keys:
            continue
        base_rec = _get_or_verify_base_clean(runner, tid, ep_id, cache, cache_path, max_steps=max_steps, seed=seed)
        ep_seed = int(base_rec["seed"])

        mgr = GuardedRolloutManager(wd, RecoveryController(RecoveryConfig(best_of_k_handoff=1)))
        ep_guard = runner.run_episode(
            tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, callbacks=mgr.build_callbacks(), record_video=False
        )
        g520, g650 = _outcome(ep_guard)
        events = mgr.export_events()
        if len(events) == 0 and bool(base_rec["base_clean_650"]):
            assert g650 is True, f"0-retry Clean regression on ({tid}, {ep_id})!"
            step_delta = int(ep_guard.success_step) - int(base_rec["base_clean_step"])
            if abs(step_delta) > 15:
                print(
                    f"[CLEAN 15 WARN] 0-retry step delta={step_delta:+d} on ({tid}, {ep_id}): "
                    f"Base@{base_rec['base_clean_step']} vs Guarded@{ep_guard.success_step}",
                    flush=True,
                )

        row = {
            "task_id": tid,
            "init_state_id": ep_id,
            "seed": ep_seed,
            "base_clean_520": bool(base_rec["base_clean_520"]),
            "base_clean_650": bool(base_rec["base_clean_650"]),
            "base_clean_step": int(base_rec["base_clean_step"]),
            "guarded_clean_520": g520,
            "guarded_clean_650": g650,
            "guarded_clean_step": int(ep_guard.success_step),
            "step_delta": int(ep_guard.success_step) - int(base_rec["base_clean_step"]),
            "retries_used": len(events),
            "events": events,
            "regressed": bool(base_rec["base_clean_650"] and not g650),
        }
        rows.append(row)
        _write_json(out_json, {"episodes": rows})
        print(
            f"[CLEAN 15] task={tid} ep={ep_id} | Base={base_rec['base_clean_650']}@{base_rec['base_clean_step']} vs "
            f"Guarded={g650}@{ep_guard.success_step} retries={len(events)}",
            flush=True,
        )

    b520 = sum(1 for r in rows if r["base_clean_520"])
    b650 = sum(1 for r in rows if r["base_clean_650"])
    g520 = sum(1 for r in rows if r["guarded_clean_520"])
    g650 = sum(1 for r in rows if r["guarded_clean_650"])
    reg = sum(1 for r in rows if r["regressed"])
    payload = {
        "n": len(rows),
        "base_clean_520": b520,
        "base_clean_650": b650,
        "guarded_clean_520": g520,
        "guarded_clean_650": g650,
        "regressed": reg,
        "episodes": rows,
    }
    _write_json(out_json, payload)
    print(f"\n[CLEAN 15 SUMMARY] Base={b650}/15 (<=520: {b520}/15) | Guarded={g650}/15 (<=520: {g520}/15) | Regressed={reg}", flush=True)
    return payload


def select_30_clean_seeds(
    runner: SmolVLALiberoRunner,
    cache: dict[str, dict[str, Any]],
    cache_path: Path,
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> list[dict[str, Any]]:
    """Select 6 verified Base-Clean passing seeds per task (30 total) reusing cache."""
    selected: list[dict[str, Any]] = []
    # Balance 2 seeds per fault type per task: [BUMP, GRASP, OBJ_NUDGE, BUMP, GRASP, OBJ_NUDGE]
    for tid in range(5):
        task_ok: list[dict[str, Any]] = []
        for ep_id in CANDIDATE_POOLS[tid]:
            rec = _get_or_verify_base_clean(runner, tid, ep_id, cache, cache_path, max_steps=max_steps, seed=seed)
            if rec["base_clean_650"]:
                ftype = FAULT_TYPES[len(task_ok) % 3]
                task_ok.append(
                    {
                        "task_id": tid,
                        "init_state_id": ep_id,
                        "seed": int(rec["seed"]),
                        "task_name": rec["task_name"],
                        "task_description": rec["task_description"],
                        "fault_type": ftype,
                        "base_clean_520": bool(rec["base_clean_520"]),
                        "base_clean_650": bool(rec["base_clean_650"]),
                        "base_clean_step": int(rec["base_clean_step"]),
                    }
                )
            if len(task_ok) == 6:
                break
        if len(task_ok) < 6:
            raise RuntimeError(f"Only found {len(task_ok)}/6 passing seeds for task {tid}")
        selected.extend(task_ok)
    return selected


def run_fault_30_benchmark(
    runner: SmolVLALiberoRunner,
    wd: FailureWatchdog,
    bench_dir: Path,
    cache: dict[str, dict[str, Any]],
    cache_path: Path,
    clean_payload: dict[str, Any],
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> dict[str, Any]:
    """Run Expanded 30-Episode Runtime Fault Benchmark (10 BUMP_TWIST, 10 GRASP_SLIP, 10 OBJ_NUDGE)."""
    out_json = bench_dir / "fault_30_results.json"
    seeds_json = bench_dir / "fault_30_seeds.json"

    if seeds_json.exists():
        plan = json.loads(seeds_json.read_text(encoding="utf-8"))["seeds"]
    else:
        plan = select_30_clean_seeds(runner, cache, cache_path, max_steps=max_steps, seed=seed)
        _write_json(seeds_json, {"seeds": plan})

    rows: list[dict[str, Any]] = []
    if out_json.exists():
        rows = json.loads(out_json.read_text(encoding="utf-8")).get("episodes", [])
    done_keys = {(int(r["task_id"]), int(r["init_state_id"]), str(r["fault_type"])) for r in rows}

    for item in plan:
        tid = int(item["task_id"])
        ep_id = int(item["init_state_id"])
        ep_seed = int(item["seed"])
        ftype = str(item["fault_type"])
        if (tid, ep_id, ftype) in done_keys:
            continue

        fi_base = FaultInjectorCallbacks(runner, ftype, inner=None)
        ep_base = runner.run_episode(
            tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, callbacks=fi_base.build(), record_video=False
        )
        b520, b650 = _outcome(ep_base)

        mgr = GuardedRolloutManager(wd, RecoveryController(RecoveryConfig(best_of_k_handoff=1)))
        fi_guard = FaultInjectorCallbacks(runner, ftype, inner=mgr.build_callbacks())
        ep_guard = runner.run_episode(
            tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, callbacks=fi_guard.build(), record_video=False
        )
        g520, g650 = _outcome(ep_guard)
        events = mgr.export_events()

        assert fi_base.fault_start_step == fi_guard.fault_start_step, (
            f"Fault mismatch on ({tid}, {ep_id}, {ftype}): {fi_base.fault_start_step} vs {fi_guard.fault_start_step}"
        )

        row = {
            "task_id": tid,
            "init_state_id": ep_id,
            "seed": ep_seed,
            "task_name": item["task_name"],
            "task_description": item["task_description"],
            "fault_type": ftype,
            "fault_start_step": int(fi_guard.fault_start_step),
            "obj_upright": bool(fi_guard.obj_upright_after_fault),
            "max_obj_tilt_deg": round(float(fi_guard.max_obj_tilt_deg), 1),
            "base_fault_520": b520,
            "base_fault_650": b650,
            "base_fault_step": int(ep_base.success_step),
            "guarded_fault_520": g520,
            "guarded_fault_650": g650,
            "guarded_fault_step": int(ep_guard.success_step),
            "rescued_650": bool((not b650) and g650),
            "regressed_650": bool(b650 and (not g650)),
            "events": events,
            "fault_meta": fi_guard.fault_meta,
        }
        rows.append(row)
        _write_json(out_json, {"episodes": rows})
        trig_str = "; ".join(f"({e['trigger_step']}, {e['reason']}, {e['mode']})" for e in events) or "None"
        wrist_str = "; ".join(f"{e['wrist_deg_before']}->{e['wrist_deg_after']}" for e in events) or "—"
        print(
            f"[FAULT 30] task={tid} ep={ep_id} fault={ftype}@{row['fault_start_step']} upright={row['obj_upright']} | "
            f"Base(<=520={b520}, <=650={b650}@{ep_base.success_step}) vs "
            f"Guarded(<=520={g520}, <=650={g650}@{ep_guard.success_step}) | "
            f"wrist={wrist_str} [{trig_str}] rescued={row['rescued_650']}",
            flush=True,
        )

    def _agg(sub: list[dict[str, Any]], b520_k: str, b650_k: str, g520_k: str, g650_k: str) -> dict[str, Any]:
        n = len(sub)
        b5 = sum(1 for r in sub if r[b520_k])
        b6 = sum(1 for r in sub if r[b650_k])
        g5 = sum(1 for r in sub if r[g520_k])
        g6 = sum(1 for r in sub if r[g650_k])
        res = sum(1 for r in sub if (not r[b650_k]) and r[g650_k])
        reg = sum(1 for r in sub if r[b650_k] and (not r[g650_k]))
        return {
            "n": n,
            "base_520": b5,
            "base_650": b6,
            "guarded_520": g5,
            "guarded_650": g6,
            "rescued_650": res,
            "regressed_650": reg,
            "net_uplift_650": g6 - b6,
        }

    cats: dict[str, dict[str, Any]] = {
        "Clean Baseline": _agg(clean_payload["episodes"], "base_clean_520", "base_clean_650", "guarded_clean_520", "guarded_clean_650"),
    }
    for ft in FAULT_TYPES:
        cats[ft] = _agg([r for r in rows if r["fault_type"] == ft], "base_fault_520", "base_fault_650", "guarded_fault_520", "guarded_fault_650")
    cats["All Faults Overall"] = _agg(rows, "base_fault_520", "base_fault_650", "guarded_fault_520", "guarded_fault_650")

    print("\n=== FINAL BENCHMARK SUMMARY TABLE ===")
    hdr = "Category | N | Base (<=520) | Base (<=650) | Guarded (<=520) | Guarded (<=650) | Rescued | Regressed | Net Uplift"
    print(hdr)
    print("-" * len(hdr))
    for name, st in cats.items():
        n = max(1, st["n"])
        print(
            f"{name} | {st['n']} | {st['base_520']}/{st['n']} ({100*st['base_520']/n:.1f}%) | "
            f"{st['base_650']}/{st['n']} ({100*st['base_650']/n:.1f}%) | "
            f"{st['guarded_520']}/{st['n']} ({100*st['guarded_520']/n:.1f}%) | "
            f"{st['guarded_650']}/{st['n']} ({100*st['guarded_650']/n:.1f}%) | "
            f"{st['rescued_650']} | {st['regressed_650']} | {st['net_uplift_650']:+d}"
        )

    payload = {"categories": cats, "episodes": rows}
    _write_json(out_json, payload)
    return payload


def _draw_split_frame(
    frame: np.ndarray,
    header_line: str,
    status_line: str,
    accent_bgr: tuple[int, int, int],
) -> np.ndarray:
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    h, w, _ = img.shape
    bar_h = 54
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:bar_h, :] = (20, 22, 26)
    canvas[bar_h:, :] = img
    cv2.rectangle(canvas, (0, 0), (w, 4), accent_bgr, thickness=-1)
    cv2.putText(canvas, header_line[:46], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, status_line[:46], (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, accent_bgr, 1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _select_top3_demo_cases(fault_payload: dict[str, Any]) -> list[dict[str, Any]]:
    rescued = [r for r in fault_payload.get("episodes", []) if r.get("rescued_650") and r.get("events")]
    rescued.sort(key=lambda r: (not r.get("guarded_fault_520", False), r.get("guarded_fault_step", 999)))
    chosen: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, int, str]] = set()
    seen_signals: set[str] = set()
    seen_faults: set[str] = set()

    # Pass 1: maximize diversity of watchdog signal & fault type
    for r in rescued:
        sig = str(r["events"][0]["reason"])
        ft = str(r["fault_type"])
        key = (int(r["task_id"]), int(r["init_state_id"]), ft)
        if sig not in seen_signals or ft not in seen_faults:
            chosen.append(r)
            seen_keys.add(key)
            seen_signals.add(sig)
            seen_faults.add(ft)
        if len(chosen) == 3:
            break

    # Pass 2: fill up to 3 if fewer than 3 unique signals/faults
    for r in rescued:
        if len(chosen) >= 3:
            break
        key = (int(r["task_id"]), int(r["init_state_id"]), str(r["fault_type"]))
        if key not in seen_keys:
            chosen.append(r)
            seen_keys.add(key)
    return chosen


def render_showcase_demo(
    runner: SmolVLALiberoRunner,
    wd: FailureWatchdog,
    fault_payload: dict[str, Any],
    demo_dir: Path,
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> dict[str, Any]:
    """Render synchronized 3-clip split-screen showcase video with universal H.264 codec."""
    selected = _select_top3_demo_cases(fault_payload)
    if not selected:
        raise RuntimeError("No rescued episodes available to render showcase demo.")

    clips_dir = demo_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    all_frames: list[np.ndarray] = []
    clip_records: list[dict[str, Any]] = []

    for clip_i, item in enumerate(selected, start=1):
        tid = int(item["task_id"])
        ep_id = int(item["init_state_id"])
        ep_seed = int(item.get("seed", seed + tid * 1000 + ep_id))
        ftype = str(item["fault_type"])

        fi_base = FaultInjectorCallbacks(runner, ftype, inner=None)
        ep_base = runner.run_episode(
            tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, callbacks=fi_base.build(), record_video=True
        )

        mgr = GuardedRolloutManager(wd, RecoveryController(RecoveryConfig(best_of_k_handoff=1)))
        fi_guard = FaultInjectorCallbacks(runner, ftype, inner=mgr.build_callbacks())
        ep_guard = runner.run_episode(
            tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, callbacks=fi_guard.build(), record_video=True
        )

        f_step = int(fi_guard.fault_start_step)
        f_dur = 8 if ftype == "BUMP_TWIST" else (6 if ftype == "GRASP_SLIP" else 1)
        g_labels = ["MONITORING"] + list(mgr.step_labels)
        n_frames = max(len(ep_base.video_frames), len(ep_guard.video_frames))
        fault_banner = FAULT_DISPLAY_NAME.get(ftype, ftype)
        task_short = str(item.get("task_description", f"Task {tid}")).capitalize()

        clip_frames: list[np.ndarray] = []
        for idx in range(n_frames):
            # Left: Base SmolVLA + Fault
            fb = ep_base.video_frames[min(idx, len(ep_base.video_frames) - 1)]
            b_done = idx >= len(ep_base.video_frames) - 1
            if b_done:
                b_stat = "SUCCESS" if ep_base.success else "STALLED / TIMEOUT (FAIL)"
                b_col = (70, 215, 95) if ep_base.success else (60, 70, 235)
            elif f_step <= idx < f_step + f_dur + 8:
                b_stat = f"FAULT INJECTED (@{f_step})"
                b_col = (50, 140, 255)
            elif idx >= f_step + f_dur + 8:
                b_stat = "DEGRADED / STALLED"
                b_col = (80, 110, 230)
            else:
                b_stat = "RUNNING"
                b_col = (210, 210, 210)
            left = _draw_split_frame(fb, f"BASE SMOLVLA | {fault_banner}", f"STEP {min(idx, ep_base.total_steps)} | {b_stat}", b_col)

            # Right: Guarded SmolVLA + Fault
            fg = ep_guard.video_frames[min(idx, len(ep_guard.video_frames) - 1)]
            raw_lbl = g_labels[min(idx, len(g_labels) - 1)]
            if "SUCCESS" in raw_lbl:
                r_stat, r_col = "SUCCESS", (70, 225, 95)
            elif f_step <= idx < f_step + f_dur:
                r_stat, r_col = f"FAULT INJECTED (@{f_step})", (50, 140, 255)
            elif "ALERT" in raw_lbl:
                r_stat, r_col = raw_lbl, (40, 90, 255)
            elif "RECOVERING" in raw_lbl:
                r_stat, r_col = "6-DOF RECOVERY", (0, 200, 255)
            elif "RESUMED" in raw_lbl:
                r_stat, r_col = "RESUMED POLICY", (245, 200, 50)
            else:
                r_stat, r_col = "MONITORING", (210, 210, 210)
            right = _draw_split_frame(
                fg, f"GUARDED (WATCHDOG + 6-DOF) | T{tid}-E{ep_id}", f"STEP {min(idx, ep_guard.total_steps)} | {r_stat}", r_col
            )

            pair = np.concatenate([left, right], axis=1)
            # Add thin top banner with task description
            ph, pw, _ = pair.shape
            top_h = 28
            full = np.zeros((ph + top_h, pw, 3), dtype=np.uint8)
            full[:top_h, :] = (14, 15, 18)
            full[top_h:, :] = pair
            full_bgr = cv2.cvtColor(full, cv2.COLOR_RGB2BGR)
            cv2.putText(
                full_bgr,
                f"Clip {clip_i}/3 | Task {tid}: {task_short[:68]}",
                (10, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (225, 235, 245),
                1,
                cv2.LINE_AA,
            )
            clip_frames.append(cv2.cvtColor(full_bgr, cv2.COLOR_BGR2RGB))

        # Append brief 1-second hold at end of clip
        clip_frames.extend([clip_frames[-1]] * runner.env_cfg.fps)
        clip_path = clips_dir / f"clip_{clip_i}_task{tid}_ep{ep_id}_{ftype.lower()}.mp4"
        write_video(clip_path, clip_frames, fps=runner.env_cfg.fps)
        all_frames.extend(clip_frames)
        clip_records.append(
            {
                "clip_idx": clip_i,
                "task_id": tid,
                "init_state_id": ep_id,
                "fault_type": ftype,
                "base_pass": bool(ep_base.success),
                "guarded_pass": bool(ep_guard.success),
                "guarded_step": int(ep_guard.success_step),
                "events": mgr.export_events(),
                "clip_path": str(clip_path),
            }
        )
        print(f"[DEMO CLIP {clip_i}] Saved {clip_path} ({len(clip_frames)} frames)", flush=True)

    showcase_path = demo_dir / "fault_recovery_showcase.mp4"
    write_video(showcase_path, all_frames, fps=runner.env_cfg.fps)
    print(f"[DEMO SHOWCASE] Saved concatenated showcase to {showcase_path} ({len(all_frames)} frames)", flush=True)
    return {"showcase_path": str(showcase_path), "clips": clip_records}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate-test", action="store_true")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--fault30", action="store_true")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--sync-watchdog-config", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=_REPO_ROOT / "models" / "smolvla_libero")
    ap.add_argument("--watchdog-dir", type=Path, default=_REPO_ROOT / "outputs" / "watchdog")
    ap.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "outputs" / "recovery" / "final_benchmark")
    ap.add_argument("--demo-dir", type=Path, default=_REPO_ROOT / "outputs" / "demo")
    ap.add_argument("--max-steps", type=int, default=650)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    wd = FailureWatchdog.load(args.watchdog_dir)
    runner = SmolVLALiberoRunner(model_dir=args.model_dir, seed=args.seed)

    if args.gate_test:
        passed = run_gate_test(runner, wd, max_steps=args.max_steps, seed=args.seed)
        if passed and args.sync_watchdog_config:
            cfg_path = args.watchdog_dir / "config.json"
            cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_data["llmd_progress_disp_gate"] = float(wd.config.llmd_progress_disp_gate)
            cfg_data["llmd_active_persistence"] = int(wd.config.llmd_active_persistence)
            cfg_data["cooldown_steps"] = int(wd.config.cooldown_steps)
            _write_json(cfg_path, cfg_data)
            print(f"[CONFIG SYNC] Updated {cfg_path} without modifying calibration.npz.", flush=True)
        if not passed:
            sys.exit(2)
        if not args.all and not args.clean and not args.fault30 and not args.demo:
            return

    cache_path = args.out_dir / "clean_cache.json"
    cache = _load_clean_cache(cache_path)

    clean_payload: dict[str, Any] = {"episodes": []}
    if args.clean or args.all or args.fault30:
        clean_payload = run_clean_15_check(
            runner, wd, args.out_dir, cache, cache_path, max_steps=args.max_steps, seed=args.seed
        )

    fault_payload: dict[str, Any] = {"episodes": []}
    if args.fault30 or args.all:
        fault_payload = run_fault_30_benchmark(
            runner, wd, args.out_dir, cache, cache_path, clean_payload, max_steps=args.max_steps, seed=args.seed
        )
    elif (args.out_dir / "fault_30_results.json").exists():
        fault_payload = json.loads((args.out_dir / "fault_30_results.json").read_text(encoding="utf-8"))

    if args.demo or args.all:
        render_showcase_demo(runner, wd, fault_payload, args.demo_dir, max_steps=args.max_steps, seed=args.seed)


if __name__ == "__main__":
    main()
