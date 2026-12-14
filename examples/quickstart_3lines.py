"""Minimal 3-line GuardedPolicy integration quickstart (Synthetic <2s mode + --libero mode)."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np

from riba_guard import GuardedPolicy, RecoveryConfig


class MockChunkPolicy:
    """Minimal mock VLA chunking policy requiring zero external frameworks."""

    def predict_action_chunk(self, obs: dict) -> np.ndarray:
        step = int(obs.get("step", 0))
        chunk = np.zeros((50, 7), dtype=np.float32)
        # Flip trajectory wildly after step 80 to simulate policy confusion / ACC trigger
        sign = 1.0 if ((step // 10) % 2 == 0 or step < 70) else -1.0
        chunk[:, 0] = 0.25 * sign
        chunk[:, 6] = -1.0
        return chunk


def run_synthetic_demo() -> None:
    tmp_dir = Path(tempfile.mkdtemp(prefix="riba_guard_demo_"))
    try:
        policy = MockChunkPolicy()
        # 1. Wrap any chunking policy (no calibration file needed -> ACC + Kinematics active)
        guard = GuardedPolicy(
            policy,
            recovery_config=RecoveryConfig(max_retries=2, enable_safe_halt=True, cooldown_steps=20),
            bundle_dir=tmp_dir,
        )

        obs = {"step": 0, "eef_pos": np.array([0.0, 0.0, 0.65]), "gripper_qpos": np.array([0.04, -0.04])}
        guard.reset(obs, task_id=0)

        for step in range(260):
            # 2. Safe action selection (Watchdog + 6-DOF recovery + Tier-2 Safe Halt)
            action, status = guard.select_action(obs, task_id=0)
            if status.triggered:
                print(f"[step {step:03d}] ALERT reason={status.reason} -> mode={status.recovery_mode} (retries={status.retries_used})")

            # Mock kinematics: stuck at trigger zone after step 70
            next_pos = obs["eef_pos"].copy()
            if status.recovery_mode is not None:
                next_pos += 0.03 * action[:3]
            obs = {"step": step + 1, "eef_pos": next_pos, "gripper_qpos": np.array([0.04, -0.04])}

            # 3. Record step telemetry & auto-export failure bundle if halted
            end_status = guard.observe_step(obs, done=(step == 259), success=False, episode_id="mock_episode_01")
            if end_status.should_halt:
                print(
                    f"[step {step:03d}] TIER-2 SAFE_HALT triggered early! Bundle exported: {end_status.bundle_path}"
                )
                assert end_status.bundle_path is not None and (end_status.bundle_path / "failure_report.json").exists()
                break
        print("[QUICKSTART OK] 3-line GuardedPolicy worked end-to-end with llmd_feat=None.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_libero_demo() -> None:
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))
    from src.smolvla_runner import SmolVLALiberoRunner

    runner = SmolVLALiberoRunner(repo_root / "models" / "smolvla_libero", seed=1000)
    vec = runner._build_vec_env(0)
    try:
        raw_obs, _ = vec.reset(seed=[1001])
        guard = GuardedPolicy(watchdog_dir=repo_root / "outputs" / "watchdog", enable_safe_halt=True)
        guard.reset(raw_obs, task_id=0)
        for step in range(320):
            batch = runner._prepare_policy_batch(raw_obs, vec.envs[0].task_description)
            chunk = runner._postprocess_chunk(runner.policy.predict_action_chunk(batch))
            action, status = guard.select_action(raw_obs, action_chunk=chunk, task_id=0)
            raw_obs, _, _, _, info = vec.step(action[None, :])
            succ = bool(info.get("is_success", [False])[0])
            st = guard.observe_step(raw_obs, done=succ, success=succ, episode_id="libero_t0_ep1")
            if succ or st.should_halt:
                print(f"[LIBERO] step={step} state={st.state} retries={st.retries_used} bundle={st.bundle_path}")
                break
    finally:
        vec.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--libero", action="store_true")
    args = ap.parse_args()
    if args.libero:
        run_libero_demo()
    else:
        run_synthetic_demo()
