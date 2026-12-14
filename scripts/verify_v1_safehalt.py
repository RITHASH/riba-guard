"""3-Episode Live Verification of Tier-2 SAFE_HALT & Failure Flywheel on LIBERO."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402

from src.eval_two_track import FaultInjectorCallbacks  # noqa: E402
from src.recovery_controller import GuardedRolloutManager, RecoveryConfig, RecoveryController  # noqa: E402
from src.smolvla_runner import SmolVLALiberoRunner  # noqa: E402
from riba_guard import FailureRecorder, FailureWatchdog  # noqa: E402


def main() -> None:
    bundle_root = _REPO_ROOT / "outputs" / "failure_bundles"
    # Clean fresh bundle outputs for the 3 verification runs
    for sub in bundle_root.glob("verify_*"):
        if sub.is_dir():
            shutil.rmtree(sub, ignore_errors=True)

    wd = FailureWatchdog.load(_REPO_ROOT / "outputs" / "watchdog")
    runner = SmolVLALiberoRunner(_REPO_ROOT / "models" / "smolvla_libero", seed=1000)

    def _run_guarded(tid: int, ep_id: int, fault_type: str | None, tag: str, max_steps: int = 650) -> dict[str, Any]:
        ep_seed = 1000 + tid * 1000 + ep_id
        rc = RecoveryController(RecoveryConfig(enable_safe_halt=True, best_of_k_handoff=1))
        rec = FailureRecorder(bundle_root, pre_window=60, fps=runner.env_cfg.fps)
        mgr = GuardedRolloutManager(wd, rc, recorder=rec, episode_id=tag)
        cbs = mgr.build_callbacks()
        if fault_type is not None:
            cbs = FaultInjectorCallbacks(runner, fault_type, inner=cbs).build()

        ep = runner.run_episode(tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, callbacks=cbs, record_video=False)
        bpath = mgr.finalize_recorder_on_end(success=ep.success, episode_id=tag)
        events = mgr.export_events()
        halted = rc.is_halted
        steps_saved = max(0, max_steps - ep.total_steps) if halted else 0
        return {
            "tag": tag,
            "task_id": tid,
            "init_state_id": ep_id,
            "seed": ep_seed,
            "fault_type": fault_type,
            "success": bool(ep.success),
            "success_step": int(ep.success_step),
            "total_steps": int(ep.total_steps),
            "max_steps": max_steps,
            "halted": bool(halted),
            "steps_saved": int(steps_saved),
            "retries_used": int(rc.retries_used),
            "events": events,
            "bundle_path": str(bpath) if bpath is not None else None,
        }

    # 1. Passing seed -> MONITORING -> SUCCESS, 0 alerts, 0 bundles
    res_pass = _run_guarded(0, 1, None, "verify_pass_t0_ep1")
    assert res_pass["success"] is True and res_pass["retries_used"] == 0 and res_pass["bundle_path"] is None, res_pass
    print(f"[VERIFY 1/3 PASSING] steps={res_pass['total_steps']} retries=0 halted=False bundle=None", flush=True)

    # 2. Rescued BUMP_TWIST seed -> ALERT -> 6-DOF RECOVERY -> SUCCESS, 0 bundles
    res_rescue = _run_guarded(1, 1, "BUMP_TWIST", "verify_rescue_t1_ep1_bump_twist")
    assert res_rescue["success"] is True and res_rescue["retries_used"] == 1 and res_rescue["bundle_path"] is None, res_rescue
    print(
        f"[VERIFY 2/3 RESCUED] pass@{res_rescue['success_step']} events={[(e['trigger_step'], e['reason'], e['mode']) for e in res_rescue['events']]} bundle=None",
        flush=True,
    )

    # 3. Unrecoverable BUMP_TWIST seed -> RETRY 1 -> RETRY 2 -> TIER-2 SAFE_HALT (<650) + Bundle Export
    candidates = [(3, 0), (1, 0), (0, 10), (4, 1)]
    res_halt: dict[str, Any] | None = None
    for tid, ep_id in candidates:
        tag = f"verify_safehalt_t{tid}_ep{ep_id}_bump_twist"
        cand = _run_guarded(tid, ep_id, "BUMP_TWIST", tag)
        print(
            f"[VERIFY 3/3 CANDIDATE] task={tid} ep={ep_id} steps={cand['total_steps']}/650 halted={cand['halted']} "
            f"events={[(e['trigger_step'], e['reason'], e['mode']) for e in cand['events']]} bundle={cand['bundle_path']}",
            flush=True,
        )
        if cand["halted"] and cand["total_steps"] < 650 and cand["bundle_path"] is not None:
            res_halt = cand
            break
        # Clean up non-halted bundle if candidate didn't trigger 3rd halt
        if cand["bundle_path"]:
            shutil.rmtree(cand["bundle_path"], ignore_errors=True)

    assert res_halt is not None, "No candidate reached early Tier-2 SAFE_HALT < 650 steps!"
    bp = Path(res_halt["bundle_path"])
    for fname in ("failure_report.json", "trace.npz", "incident.mp4"):
        fpath = bp / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing/empty bundle file: {fpath}"

    rep = json.loads((bp / "failure_report.json").read_text(encoding="utf-8"))
    npz = np.load(bp / "trace.npz")
    summary = {
        "passing": res_pass,
        "rescued": res_rescue,
        "safe_halt": res_halt,
        "bundle_verification": {
            "dir": str(bp),
            "failure_report_bytes": (bp / "failure_report.json").stat().st_size,
            "trace_npz_bytes": (bp / "trace.npz").stat().st_size,
            "incident_mp4_bytes": (bp / "incident.mp4").stat().st_size,
            "trace_keys": list(npz.files),
            "steps_recorded": int(rep["steps_recorded"]),
            "safe_halted": bool(rep["safe_halted"]),
        },
    }
    out_summary = _REPO_ROOT / "outputs" / "recovery" / "v1_safehalt_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[SAFE HALT VERIFIED] Seed=({res_halt['task_id']}, {res_halt['init_state_id']}) halted@{res_halt['total_steps']}/650 "
        f"(saved {res_halt['steps_saved']} steps) -> bundle={bp} ({rep['steps_recorded']} steps recorded)",
        flush=True,
    )


if __name__ == "__main__":
    main()
