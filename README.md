# Riba (`riba-guard`): Runtime Failure Detection, 6-DOF Recovery, Safe Halt & Failure Flywheel for VLAs

Training-free runtime safety middleware wrapping frozen Vision-Language-Action policies (`SmolVLA` + `LIBERO-Long`), turning silent mid-episode failures into **autonomous 6-DOF recovery** or **safe early halting with full incident bundle capture**.

## Installation

```bash
# Lightweight core SDK (numpy + scipy)
pip install -e .

# Inside an existing offline LeRobot environment:
pip install --no-build-isolation --no-deps -e .
```

## 3-Line SDK Quickstart

```python
from riba_guard import GuardedPolicy

guard = GuardedPolicy(policy, watchdog_dir="outputs/watchdog")  # optional; falls back to ACC + Kin
action, status = guard.select_action(obs, task_id=0)
end_status = guard.observe_step(next_obs, done=done, success=success)
```

Works with both LeRobot/SmolVLA hidden-feature policies (`LLMD + ACC + Kinematics`) and zero-hook black-box chunk policies (`llmd_feat=None` -> `ACC + Kinematics`). See [examples/quickstart_3lines.py](examples/quickstart_3lines.py).

## Architecture

```
  Frozen VLA Policy (action chunks + optional hidden features)
        │
        ▼
┌────────────────────────────────────────────────────────────────┐
│                   GuardedPolicy (riba_guard)                   │
│                                                                │
│  1. FailureWatchdog (0.031 ms/step | 0.062 ms/replan)          │
│     • Signal A: Action Chunk Consistency (acc_delta)           │
│     • Signal B: Per-Task Ledoit-Wolf LLMD (PCA 32-D)           │
│     • Signal C: Rolling disp60 Stall, Osc & Empty-Grasp        │
│                                                                │
│  2. Tier-1: 6-DOF Home-Hover Recovery (max_retries=2)          │
│     • Closed-loop world-frame wrist un-twist (35.6° -> 0.4°)   │
│     • Grasp-aware LIFT_CLEARANCE + Home-Hover RETREAT_WP       │
│                                                                │
│  3. Tier-2: SAFE_HALT (when max_retries exhausted)             │
│     • Safe vertical clearance lift + zero-velocity early halt  │
│                                                                │
│  4. FailureRecorder Flywheel (outputs/failure_bundles/<ep>/)   │
│     • 60-step pre-trigger ring buffer -> failure_report.json,  │
│       trace.npz, and annotated H.264 incident.mp4              │
└────────────────────────────────────────────────────────────────┘
```

## Package Layout

- `riba_guard/` — Installable SDK (`wrapper.py`, `watchdog.py`, `recovery.py`, `flywheel.py`) with zero LIBERO coupling.
- `examples/quickstart_3lines.py` — Minimal synthetic (`< 2s`) and `--libero` integration demo.
- `scripts/verify_v1_safehalt.py` — 3-episode live LIBERO verification of clean pass, Tier-1 rescue, and Tier-2 `SAFE_HALT` + bundle export.
- `scripts/render_launch_demo.py` — Telemetry-upgraded 3-clip H.264 split-screen launch demo renderer.
- `src/` — Reproducible SmolVLA + LIBERO runner (`smolvla_runner.py`), offline LOEO benchmark (`eval_watchdog_offline.py`), and fault-injection suites (`eval_recovery_ab.py`, `eval_two_track.py`, `eval_final_benchmark.py`).

## Verified Benchmarks (`SmolVLA` on `LIBERO-Long` / `libero_10`)

### 1. Offline Watchdog (Strict 50-Fold LOEO on `baseline_50`)
- **Winning Configuration (`Fused: ACC(delta) + LLMD + Kin`):**
  - **AUROC:** `0.9790` (Full), **`0.9371`** (`t <= 320`), `0.8324` (`t <= 240`)
  - **Early Operating Recall (`t <= 320`):** `11/15 (73.3%)` @ `<=5%` OOF-FPR (`2/35` FP); `12/15 (80.0%)` @ `<=10%` OOF-FPR (`2/35` FP), median trigger step `255`
  - **Live Replay Calibration (`outputs/watchdog/`):** `TP = 14/15 (93.3%)`, `FP = 1/35 (2.86%)`
  - **CPU Overhead:** `0.0308 ms/step`, `0.0619 ms/replan`

### 2. Clean Zero-Regression & 30-Episode Runtime Fault Benchmark (`max_steps=650`, fresh `LiberoEnv` per episode)

| Category | N | Base (`<=520`) | Base (`<=650`) | Guarded (`<=520`) | Guarded (`<=650`) | Rescued | Regressed | Net Uplift |
|---|---:|---|---|---|---|---:|---:|---:|
| Clean Baseline (No Fault) | 15 | `15/15 (100.0%)` | `15/15 (100.0%)` | `14/15 (93.3%)` | **`15/15 (100.0%)`** | 0 | **0** | `+0` |
| `BUMP_TWIST` (`t=90`, ~7.7 cm + ~29°) | 10 | `2/10 (20.0%)` | `2/10 (20.0%)` | `4/10 (40.0%)` | **`4/10 (40.0%)`** | **2** | **0** | **`+2`** |
| `GRASP_SLIP` (at +3 cm lift / `t=130`) | 10 | `9/10 (90.0%)` | `9/10 (90.0%)` | `9/10 (90.0%)` | `9/10 (90.0%)` | 0 | **0** | `+0` |
| `OBJ_NUDGE` (`t=80`, 4.5 cm shift) | 10 | `8/10 (80.0%)` | `8/10 (80.0%)` | `8/10 (80.0%)` | `8/10 (80.0%)` | 0 | **0** | `+0` |
| **All Faults Overall** | **30** | `19/30 (63.3%)` | `19/30 (63.3%)` | `21/30 (70.0%)` | **`21/30 (70.0%)`** | **2** | **0** | **`+2`** |

### 3. Tier-2 Safe Halt & Failure Flywheel Verification (`scripts/verify_v1_safehalt.py`)
- **Passing (`Task 0 ep 1`):** `SUCCESS@260`, `0` alerts, `0` bundles exported.
- **Rescued (`Task 1 ep 1`, `BUMP_TWIST`):** `SUCCESS@418` via `(128, LLMD, EMPTY_RETREAT)`, `0` bundles exported.
- **Unrecoverable (`Task 3 ep 0`, `BUMP_TWIST`):** `(168, ACC) -> (300, LLMD) -> (421, LLMD, SAFE_HALT)`, lifted and halted cleanly at **`434/650` steps (saving `216` steps)**, exporting `failure_report.json`, `trace.npz` (`326` steps), and `incident.mp4`.

## Launch Demo Video
- **Full 3-Clip Telemetry Showcase (`libx264`, `yuv420p`, `720x580`, 20 fps, `1867` frames):** [outputs/demo/riba_guard_launch_demo.mp4](outputs/demo/riba_guard_launch_demo.mp4)
  1. Clip 1: `Task 1 ep 1` — `BUMP_TWIST` Rescue via `LLMD` (`PASS@418`, wrist `20.9° -> 0.4°`)
  2. Clip 2: `Task 4 ep 0` — `BUMP_TWIST` Rescue via `Stall` (`HOLD_LIFT_RETREAT -> PASS@450`, wrist `34.3° -> 0.7°`)
  3. Clip 3: `Task 3 ep 0` — Unrecoverable `BUMP_TWIST` -> Tier-2 `SAFE_HALT` (`434/650`) + Failure Bundle Export

### Honest Failure Boundaries
- **Static `t=0` policy blindspots:** On inherent `t=0` blindspots (`0-0, 0-2, 0-8, 4-2`), frozen `SmolVLA` flow-matching resampling (`K=5`) yielded `~0.009` mean abs action delta (`0/4` rescues).
- **Toppled objects:** Cylinders/mugs knocked sideways (`>= 35°–83°` tilt) require policy retraining or dedicated re-orienting skills rather than geometric retreat alone.

## Reproduction Commands

```bash
# 1. Zero-dependency 3-line GuardedPolicy quickstart (< 2s)
python examples/quickstart_3lines.py

# 2. Unit tests, live 15-step LiberoEnv wrist un-twist, and deterministic prefix parity
python -u src/eval_recovery_ab.py --unit-test

# 3. 3-episode live Tier-2 SAFE_HALT & failure flywheel verification
python -u scripts/verify_v1_safehalt.py

# 4. Render telemetry-upgraded 3-clip launch video
python -u scripts/render_launch_demo.py

# 5. Full Clean-15 + Fault-30 paired benchmark suite
python -u src/eval_final_benchmark.py --all --demo --max-steps 650
```

## License

MIT License — see [LICENSE](LICENSE).
