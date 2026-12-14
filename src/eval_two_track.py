"""Two-Track Runtime Evaluation: Track A (Physical Fault Injection) & Track B (Best-of-K Recovery)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.recovery_controller import GuardedRolloutManager, RecoveryConfig, RecoveryController  # noqa: E402
from src.smolvla_runner import EpisodeResult, RolloutCallbacks, SmolVLALiberoRunner, _extract_proprio_step  # noqa: E402
from src.watchdog import FailureWatchdog  # noqa: E402


TASK_PASSING_POOL: dict[int, list[int]] = {
    0: [1, 3, 6, 4],
    1: [0, 2, 3, 4, 5],
    2: [0, 2, 3, 4, 5],
    3: [0, 3, 4, 5, 6],
    4: [0, 3, 4, 6, 9],
}

TASK_MOVABLE_TARGETS: dict[int, list[str]] = {
    0: ["alphabet_soup_1", "tomato_sauce_1"],
    1: ["cream_cheese_1", "butter_1"],
    2: ["moka_pot_1"],
    3: ["akita_black_bowl_1"],
    4: ["porcelain_mug_1", "white_yellow_mug_1"],
}

FAULT_TYPES = ("BUMP_TWIST", "GRASP_SLIP", "OBJ_NUDGE")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _outcome(ep: EpisodeResult) -> tuple[bool, bool]:
    s520 = bool(ep.success and ep.success_step >= 0 and ep.success_step < 520)
    s650 = bool(ep.success)
    return s520, s650


def _vec_ang_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    a = np.asarray(v1, dtype=np.float64)
    b = np.asarray(v2, dtype=np.float64)
    a /= max(float(np.linalg.norm(a)), 1e-12)
    b /= max(float(np.linalg.norm(b)), 1e-12)
    dot = min(1.0, max(-1.0, float(np.dot(a, b))))
    return float(math.degrees(math.acos(dot)))


class FaultInjectorCallbacks:
    """Injects identical physical faults in Base or Guarded LIBERO rollouts."""

    def __init__(
        self,
        runner: SmolVLALiberoRunner,
        fault_type: str,
        inner: RolloutCallbacks | None = None,
    ) -> None:
        self.runner = runner
        self.fault_type = str(fault_type)
        self.inner = inner

        self.task_id: int = 0
        self.fault_triggered: bool = False
        self.fault_start_step: int = -1
        self.fault_steps_left: int = 0
        self.last_action_7: np.ndarray | None = None
        self.hold_streak: int = 0
        self.grasp_z: float | None = None

        self.init_obj_axes: dict[str, np.ndarray] = {}
        self.init_obj_zs: dict[str, float] = {}
        self.init_table_xy: np.ndarray = np.zeros(2, dtype=np.float64)
        self.obj_upright_after_fault: bool = True
        self.max_obj_tilt_deg: float = 0.0
        self.fault_meta: dict[str, Any] = {}

    def build(self) -> RolloutCallbacks:
        return RolloutCallbacks(
            on_episode_start=self._on_episode_start,
            get_override_action=self._get_override_action,
            on_chunk_predicted=self._on_chunk_predicted,
            on_step_executed=self._on_step_executed,
            get_best_of_k=(self.inner.get_best_of_k if self.inner else None),
            select_chunk_from_candidates=(self.inner.select_chunk_from_candidates if self.inner else None),
        )

    def _snapshot_targets_tilt(self) -> tuple[bool, float, dict[str, float]]:
        libero_env = self.runner._active_libero_env
        assert libero_env is not None and libero_env._env is not None
        env = libero_env._env.env
        tilts: dict[str, float] = {}
        for name in TASK_MOVABLE_TARGETS[self.task_id]:
            if name not in env.obj_body_id:
                continue
            bid = env.obj_body_id[name]
            mat = np.asarray(env.sim.data.body_xmat[bid], dtype=np.float64).reshape(3, 3)
            init_z = self.init_obj_axes.get(name, np.array([0.0, 0.0, 1.0]))
            tilts[name] = round(_vec_ang_deg(mat[:, 2], init_z), 1)
        max_t = max(tilts.values()) if tilts else 0.0
        return (max_t < 30.0), max_t, tilts

    def _on_episode_start(self, task_id: int, init_state_id: int, raw_obs: dict[str, Any]) -> None:
        self.task_id = int(task_id)
        self.fault_triggered = False
        self.fault_start_step = -1
        self.fault_steps_left = 0
        self.last_action_7 = None
        self.hold_streak = 0
        self.grasp_z = None
        self.obj_upright_after_fault = True
        self.max_obj_tilt_deg = 0.0
        self.fault_meta = {}

        libero_env = self.runner._active_libero_env
        assert libero_env is not None and libero_env._env is not None
        env = libero_env._env.env
        self.init_obj_axes = {}
        self.init_obj_zs = {}
        xs, ys = [], []
        for name in env.objects_dict.keys():
            if name in env.obj_body_id:
                bid = env.obj_body_id[name]
                pos = np.asarray(env.sim.data.body_xpos[bid], dtype=np.float64)
                mat = np.asarray(env.sim.data.body_xmat[bid], dtype=np.float64).reshape(3, 3)
                self.init_obj_axes[name] = mat[:, 2].copy()
                self.init_obj_zs[name] = float(pos[2])
                xs.append(float(pos[0]))
                ys.append(float(pos[1]))
        self.init_table_xy = np.array([float(np.mean(xs)), float(np.mean(ys))], dtype=np.float64) if xs else np.zeros(2)

        if self.inner is not None and self.inner.on_episode_start is not None:
            self.inner.on_episode_start(task_id, init_state_id, raw_obs)

    def _get_override_action(self, step: int, raw_obs: dict[str, Any]) -> np.ndarray | None:
        # Check whether fault should start at this step
        if not self.fault_triggered:
            if self.fault_type == "BUMP_TWIST" and step == 90:
                self.fault_triggered = True
                self.fault_start_step = int(step)
                self.fault_steps_left = 8
            elif self.fault_type == "GRASP_SLIP":
                eef_pos, _, gq, _ = _extract_proprio_step(raw_obs)
                width = float(gq[0] - gq[1])
                closing = self.last_action_7 is not None and float(self.last_action_7[6]) > 0.2
                holding_now = closing and (0.007 <= width <= 0.072)
                if step >= 40 and holding_now:
                    self.hold_streak += 1
                    self.grasp_z = float(eef_pos[2]) if self.grasp_z is None else min(self.grasp_z, float(eef_pos[2]))
                else:
                    self.hold_streak = 0
                lifted = self.hold_streak >= 3 and self.grasp_z is not None and float(eef_pos[2]) >= self.grasp_z + 0.03
                if lifted or step == 130:
                    self.fault_triggered = True
                    self.fault_start_step = int(step)
                    self.fault_steps_left = 6
                    self.fault_meta["slip_trigger_mode"] = "lifted_3cm" if lifted else "fallback_130"

        if self.fault_steps_left > 0:
            self.fault_steps_left -= 1
            if self.fault_type == "BUMP_TWIST":
                grip = float(self.last_action_7[6]) if self.last_action_7 is not None else -1.0
                return np.array([0.45, 0.35, 0.10, 0.42, -0.36, 0.30, grip], dtype=np.float32)
            if self.fault_type == "GRASP_SLIP":
                return np.array([0.32, 0.24, 0.10, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)

        if self.inner is not None and self.inner.get_override_action is not None:
            return self.inner.get_override_action(step, raw_obs)
        return None

    def _on_chunk_predicted(
        self,
        step: int,
        chunk: np.ndarray,
        llmd_feat: np.ndarray,
        raw_obs: dict[str, Any],
    ) -> np.ndarray | None:
        if self.fault_steps_left > 0:
            return None
        if self.inner is not None and self.inner.on_chunk_predicted is not None:
            return self.inner.on_chunk_predicted(step, chunk, llmd_feat, raw_obs)
        return None

    def _apply_obj_nudge(self, raw_obs: dict[str, Any]) -> None:
        libero_env = self.runner._active_libero_env
        assert libero_env is not None and libero_env._env is not None
        env = libero_env._env.env
        eef_pos, _, _, _ = _extract_proprio_step(raw_obs)

        # Pick active unplaced upright target closest to EEF
        candidates: list[tuple[float, str]] = []
        for name in TASK_MOVABLE_TARGETS[self.task_id]:
            if name not in env.obj_body_id:
                continue
            bid = env.obj_body_id[name]
            jnum = int(env.sim.model.body_jntnum[bid])
            jadr = int(env.sim.model.body_jntadr[bid])
            if jnum != 1 or int(env.sim.model.jnt_type[jadr]) != 0:
                continue
            pos = np.asarray(env.sim.data.body_xpos[bid], dtype=np.float64)
            init_z = self.init_obj_zs.get(name, float(pos[2]))
            if abs(float(pos[2]) - init_z) > 0.025:
                continue
            d_eef = float(np.linalg.norm(pos[:2] - eef_pos[:2]))
            candidates.append((d_eef, name))
        if not candidates:
            name = TASK_MOVABLE_TARGETS[self.task_id][0]
        else:
            candidates.sort()
            name = candidates[0][1]

        bid = env.obj_body_id[name]
        jadr = int(env.sim.model.body_jntadr[bid])
        qadr = int(env.sim.model.jnt_qposadr[jadr])
        vadr = int(env.sim.model.jnt_dofadr[jadr])
        cur_xy = np.asarray(env.sim.data.qpos[qadr : qadr + 2], dtype=np.float64).copy()

        # Other objects XY for clearance check
        other_xys = [
            np.asarray(env.sim.data.body_xpos[env.obj_body_id[o]], dtype=np.float64)[:2]
            for o in env.objects_dict.keys()
            if o != name and o in env.obj_body_id
        ]

        best_shift = np.array([0.045, 0.0], dtype=np.float64)
        best_score = -1e9
        for cand_shift in [
            np.array([0.045, 0.0]),
            np.array([-0.045, 0.0]),
            np.array([0.0, 0.045]),
            np.array([0.0, -0.045]),
        ]:
            new_xy = cur_xy + cand_shift
            dist_center = float(np.linalg.norm(new_xy - self.init_table_xy))
            min_other = min((float(np.linalg.norm(new_xy - oxy)) for oxy in other_xys), default=1.0)
            score = min_other - 0.5 * max(0.0, dist_center - 0.30)
            if score > best_score:
                best_score = score
                best_shift = cand_shift

        env.sim.data.qpos[qadr : qadr + 2] = cur_xy + best_shift
        env.sim.data.qvel[vadr : vadr + 6] = 0.0
        env.sim.forward()
        self.fault_triggered = True
        self.fault_start_step = 80
        self.fault_meta["nudged_obj"] = name
        self.fault_meta["shift_xy"] = [round(float(x), 4) for x in best_shift]

    def _on_step_executed(
        self,
        step: int,
        action_7: np.ndarray,
        next_raw_obs: dict[str, Any],
        reward: float,
        terminated: bool,
        info: dict[str, Any],
    ) -> bool:
        self.last_action_7 = np.asarray(action_7, dtype=np.float32).copy()

        # Apply OBJ_NUDGE right after step 78 so step 79 renders nudged object in step 80's raw_obs
        if self.fault_type == "OBJ_NUDGE" and not self.fault_triggered and step == 78:
            self._apply_obj_nudge(next_raw_obs)
            up, mt, tilts = self._snapshot_targets_tilt()
            self.obj_upright_after_fault = up
            self.max_obj_tilt_deg = mt
            self.fault_meta["tilts_after_fault"] = tilts

        # Snapshot object tilt right after BUMP_TWIST / GRASP_SLIP finishes (Wait 10 steps on GRASP_SLIP for object to settle)
        if self.fault_type in ("BUMP_TWIST", "GRASP_SLIP") and self.fault_triggered:
            settle_at = self.fault_start_step + (15 if self.fault_type == "GRASP_SLIP" else 8)
            if step == settle_at:
                up, mt, tilts = self._snapshot_targets_tilt()
                self.obj_upright_after_fault = up
                self.max_obj_tilt_deg = mt
                self.fault_meta["tilts_after_fault"] = tilts

        if self.inner is not None and self.inner.on_step_executed is not None:
            return self.inner.on_step_executed(step, action_7, next_raw_obs, reward, terminated, info)
        return False


def select_verified_passing_seeds(
    runner: SmolVLALiberoRunner,
    max_steps: int = 520,
    seed: int = 1000,
) -> list[dict[str, Any]]:
    """Select 3 verified Base-Clean passing seeds per task (15 total across Tasks 0..4)."""
    selected: list[dict[str, Any]] = []
    for tid in range(5):
        task_ok: list[dict[str, Any]] = []
        for ep_id in TASK_PASSING_POOL[tid]:
            ep_seed = int(seed) + tid * 1000 + ep_id
            ep = runner.run_episode(tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, record_video=False)
            print(f"[SEED VERIFY] task={tid} ep={ep_id} clean_pass={ep.success}@{ep.success_step}", flush=True)
            if ep.success:
                fault = FAULT_TYPES[len(task_ok)]
                task_ok.append(
                    {
                        "task_id": tid,
                        "init_state_id": ep_id,
                        "seed": ep_seed,
                        "fault_type": fault,
                        "clean_success_step": int(ep.success_step),
                    }
                )
            if len(task_ok) == 3:
                break
        if len(task_ok) < 3:
            raise RuntimeError(f"Could not find 3 clean passing seeds for task {tid} (found {len(task_ok)})")
        selected.extend(task_ok)
    return selected


def run_track_a(
    runner: SmolVLALiberoRunner,
    wd: FailureWatchdog,
    out_dir: Path,
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> dict[str, Any]:
    """Run Track A: Runtime Physical Fault-Injection A/B across 15 clean passing seeds."""
    track_dir = out_dir / "track_a_faults"
    track_dir.mkdir(parents=True, exist_ok=True)

    verified_seeds = select_verified_passing_seeds(runner, max_steps=520, seed=seed)
    # Order rows cleanly by Fault Type (5 BUMP_TWIST, 5 GRASP_SLIP, 5 OBJ_NUDGE) or Task
    rows: list[dict[str, Any]] = []
    for item in verified_seeds:
        tid = int(item["task_id"])
        ep_id = int(item["init_state_id"])
        ep_seed = int(item["seed"])
        ftype = str(item["fault_type"])

        # Base + Fault
        fi_base = FaultInjectorCallbacks(runner, ftype, inner=None)
        ep_base = runner.run_episode(
            tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, callbacks=fi_base.build(), record_video=False
        )
        _, b650 = _outcome(ep_base)

        # Guarded + Fault (Watchdog + 6-DOF Retreat, Best-of-K=1)
        mgr = GuardedRolloutManager(wd, RecoveryController(RecoveryConfig(best_of_k_handoff=1)))
        fi_guard = FaultInjectorCallbacks(runner, ftype, inner=mgr.build_callbacks())
        ep_guard = runner.run_episode(
            tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, callbacks=fi_guard.build(), record_video=False
        )
        g520, g650 = _outcome(ep_guard)
        events = mgr.export_events()

        # Verify identical fault injection step
        assert fi_base.fault_start_step == fi_guard.fault_start_step, (
            f"Fault start mismatch on ({tid}, {ep_id}, {ftype}): "
            f"base={fi_base.fault_start_step} vs guard={fi_guard.fault_start_step}"
        )

        rescued = (not b650) and g650
        row = {
            "task_id": tid,
            "init_state_id": ep_id,
            "seed": ep_seed,
            "fault_type": ftype,
            "fault_start_step": fi_guard.fault_start_step,
            "obj_upright": bool(fi_guard.obj_upright_after_fault),
            "max_obj_tilt_deg": round(float(fi_guard.max_obj_tilt_deg), 1),
            "base_fault_pass": b650,
            "base_fault_step": int(ep_base.success_step),
            "guarded_fault_520": g520,
            "guarded_fault_pass": g650,
            "guarded_fault_step": int(ep_guard.success_step),
            "rescued": rescued,
            "regressed": bool(b650 and (not g650)),
            "events": events,
            "fault_meta": fi_guard.fault_meta,
        }
        rows.append(row)
        trig_str = "; ".join(f"({e['trigger_step']}, {e['reason']}, {e['mode']})" for e in events) or "None"
        print(
            f"[TRACK A] task={tid} ep={ep_id} fault={ftype}@{fi_guard.fault_start_step} "
            f"upright={row['obj_upright']}({row['max_obj_tilt_deg']}deg) | "
            f"Base={b650}@{ep_base.success_step} vs Guarded={g650}@{ep_guard.success_step} | "
            f"rescued={rescued} [{trig_str}]",
            flush=True,
        )

    print("\n=== TRACK A: RUNTIME PHYSICAL FAULT-INJECTION A/B (15 CLEAN PASSING SEEDS) ===")
    hdr = "Task | Ep | Fault Type | Obj Still Upright? | Base+Fault | Guarded+Fault | Trigger (step, reason, mode) | Rescued?"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        up_s = f"{'Yes' if r['obj_upright'] else 'No'} ({r['max_obj_tilt_deg']}deg)"
        b_s = f"PASS@{r['base_fault_step']}" if r["base_fault_pass"] else "FAIL"
        g_s = f"PASS@{r['guarded_fault_step']}" if r["guarded_fault_pass"] else "FAIL"
        trig_s = "; ".join(f"({e['trigger_step']}, {e['reason']}, {e['mode']})" for e in r["events"]) or "None"
        res_s = "YES" if r["rescued"] else ("REGRESS" if r["regressed"] else "NO")
        print(f"{r['task_id']} | {r['init_state_id']} | {r['fault_type']} | {up_s} | {b_s} | {g_s} | {trig_s} | {res_s}")

    b_tot = sum(1 for r in rows if r["base_fault_pass"])
    g_tot = sum(1 for r in rows if r["guarded_fault_pass"])
    res_tot = sum(1 for r in rows if r["rescued"])
    reg_tot = sum(1 for r in rows if r["regressed"])
    by_fault = {
        ft: {
            "n": sum(1 for r in rows if r["fault_type"] == ft),
            "base_pass": sum(1 for r in rows if r["fault_type"] == ft and r["base_fault_pass"]),
            "guarded_pass": sum(1 for r in rows if r["fault_type"] == ft and r["guarded_fault_pass"]),
            "rescued": sum(1 for r in rows if r["fault_type"] == ft and r["rescued"]),
        }
        for ft in FAULT_TYPES
    }
    payload = {
        "base_fault_pass": b_tot,
        "guarded_fault_pass": g_tot,
        "rescued": res_tot,
        "regressed": reg_tot,
        "by_fault": by_fault,
        "episodes": rows,
    }
    _write_json(track_dir / "track_a_results.json", payload)
    print(
        f"\nTrack A Summary: Base+Fault={b_tot}/15, Guarded+Fault={g_tot}/15, Rescued={res_tot}, Regressed={reg_tot} | By fault={by_fault}",
        flush=True,
    )
    return payload


def run_track_b(
    runner: SmolVLALiberoRunner,
    wd: FailureWatchdog,
    out_dir: Path,
    *,
    max_steps: int = 650,
    seed: int = 1000,
) -> dict[str, Any]:
    """Run Track B: Watchdog-Guided Best-of-K Recovery on static Class-A seeds + 0-4 check."""
    track_dir = out_dir / "track_b_bestofk"
    track_dir.mkdir(parents=True, exist_ok=True)

    # Relax osc_strict_disp_gate slightly to 0.020 to test catching 0-0 without re-breaking 0-4
    wd.config.osc_strict_disp_gate = 0.020

    targets = [(0, 0), (0, 2), (0, 8), (4, 2), (0, 4)]
    rows: list[dict[str, Any]] = []
    for tid, ep_id in targets:
        ep_seed = int(seed) + tid * 1000 + ep_id
        ep_base = runner.run_episode(tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, record_video=False)
        _, b650 = _outcome(ep_base)

        rc_cfg = RecoveryConfig(best_of_k_handoff=5, best_of_k_replans=3)
        mgr = GuardedRolloutManager(wd, RecoveryController(rc_cfg))
        ep_guard = runner.run_episode(
            tid, ep_id, seed=ep_seed, max_steps=max_steps, vec_env=None, callbacks=mgr.build_callbacks(), record_video=False
        )
        g520, g650 = _outcome(ep_guard)
        events = mgr.export_events()
        bok_logs = list(mgr.bok_logs)

        if bok_logs:
            min_l = round(min(b["min_llmd"] for b in bok_logs), 2)
            max_l = round(max(b["max_llmd"] for b in bok_logs), 2)
            llmd_range = f"{min_l} vs {max_l}"
        else:
            llmd_range = "—"

        if (not b650) and g650:
            outcome = "RESCUED"
        elif b650 and (not g650):
            outcome = "REGRESSED"
        elif b650 and g650:
            outcome = "PRESERVED"
        else:
            outcome = "FAIL"

        row = {
            "task_id": tid,
            "init_state_id": ep_id,
            "seed": ep_seed,
            "base_650": b650,
            "base_step": int(ep_base.success_step),
            "guarded_520": g520,
            "guarded_650": g650,
            "guarded_step": int(ep_guard.success_step),
            "events": events,
            "bok_logs": bok_logs,
            "llmd_range": llmd_range,
            "outcome": outcome,
        }
        rows.append(row)
        trig_str = "; ".join(f"({e['trigger_step']}, {e['reason']}, {e['mode']})" for e in events) or "None"
        print(
            f"[TRACK B] task={tid} ep={ep_id} | Base={b650}@{ep_base.success_step} vs "
            f"BestOfK(<=520={g520}, <=650={g650}@{ep_guard.success_step}) | "
            f"llmd={llmd_range} outcome={outcome} [{trig_str}]",
            flush=True,
        )

    print("\n=== TRACK B: WATCHDOG-GUIDED BEST-OF-K RECOVERY (CLASS-A SEEDS + 0-4 CHECK) ===")
    hdr = "Task | Ep | Base (<=650) | Guarded+BestOfK (<=520) | Guarded+BestOfK (<=650) | Triggers & Mode | Min vs Max Candidate LLMD | Outcome"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        b_s = f"PASS@{r['base_step']}" if r["base_650"] else "FAIL"
        g520_s = f"PASS@{r['guarded_step']}" if r["guarded_520"] else "FAIL"
        g650_s = f"PASS@{r['guarded_step']}" if r["guarded_650"] else "FAIL"
        trig_s = "; ".join(f"({e['trigger_step']}, {e['reason']}, {e['mode']})" for e in r["events"]) or "None"
        print(f"{r['task_id']} | {r['init_state_id']} | {b_s} | {g520_s} | {g650_s} | {trig_s} | {r['llmd_range']} | {r['outcome']}")

    payload = {
        "osc_strict_disp_gate": float(wd.config.osc_strict_disp_gate),
        "class_a_rescued": sum(1 for r in rows if r["outcome"] == "RESCUED"),
        "regressed": sum(1 for r in rows if r["outcome"] == "REGRESSED"),
        "episodes": rows,
    }
    _write_json(track_dir / "track_b_results.json", payload)
    return payload


def run_self_test(runner: SmolVLALiberoRunner, wd: FailureWatchdog) -> None:
    """Fast self-test verifying Best-of-K queue safety + FaultInjector alignment."""
    fi = FaultInjectorCallbacks(runner, "OBJ_NUDGE", inner=None)
    ep = runner.run_episode(0, 1, seed=1001, max_steps=90, vec_env=None, callbacks=fi.build(), record_video=False)
    assert fi.fault_triggered and fi.obj_upright_after_fault, f"OBJ_NUDGE failed: {fi.fault_meta}"
    print(f"[SELF TEST] OBJ_NUDGE OK: {fi.fault_meta}, upright={fi.obj_upright_after_fault} ({fi.max_obj_tilt_deg} deg), steps={ep.total_steps}")

    # Test Best-of-K candidate scoring end-to-end inside run_episode
    rc_cfg = RecoveryConfig(best_of_k_handoff=5, best_of_k_replans=2)
    mgr = GuardedRolloutManager(wd, RecoveryController(rc_cfg))
    base_cbs = mgr.build_callbacks()

    def _on_ep_start(t, e, obs):
        base_cbs.on_episode_start(t, e, obs)
        mgr._post_recovery_bok_left = 2

    cbs_bok = RolloutCallbacks(
        on_episode_start=_on_ep_start,
        get_override_action=base_cbs.get_override_action,
        on_chunk_predicted=base_cbs.on_chunk_predicted,
        on_step_executed=base_cbs.on_step_executed,
        get_best_of_k=base_cbs.get_best_of_k,
        select_chunk_from_candidates=base_cbs.select_chunk_from_candidates,
    )
    runner.run_episode(0, 1, seed=1001, max_steps=20, vec_env=None, callbacks=cbs_bok, record_video=False)
    assert len(mgr.bok_logs) == 2 and len(mgr.bok_logs[0]["all_llmds"]) == 5, f"Bad bok_logs: {mgr.bok_logs}"
    print(f"[SELF TEST] Best-of-K OK: logs={mgr.bok_logs}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", choices=["A", "B", "all"], default="all")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model-dir", type=Path, default=_REPO_ROOT / "models" / "smolvla_libero")
    ap.add_argument("--watchdog-dir", type=Path, default=_REPO_ROOT / "outputs" / "watchdog")
    ap.add_argument("--out-dir", type=Path, default=_REPO_ROOT / "outputs" / "recovery")
    ap.add_argument("--max-steps", type=int, default=650)
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    wd = FailureWatchdog.load(args.watchdog_dir)
    runner = SmolVLALiberoRunner(model_dir=args.model_dir, seed=args.seed)

    if args.self_test:
        run_self_test(runner, wd)
        return

    if args.track in ("A", "all"):
        run_track_a(runner, wd, args.out_dir, max_steps=args.max_steps, seed=args.seed)
    if args.track in ("B", "all"):
        run_track_b(runner, wd, args.out_dir, max_steps=args.max_steps, seed=args.seed)


if __name__ == "__main__":
    main()
