"""CLI collector for SmolVLA LIBERO-Long baseline rollouts and failure telemetry."""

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

from src.smolvla_runner import EpisodeResult, SmolVLALiberoRunner  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from lerobot.utils.io_utils import write_video  # noqa: E402

REQUIRED_NPZ_KEYS = (
    "action_chunks",
    "executed_actions",
    "replan_steps",
    "eef_pos",
    "eef_quat",
    "gripper_qpos",
    "joint_pos",
    "llmd_features",
    "success",
    "success_step",
    "total_steps",
    "task_id",
    "init_state_id",
    "seed",
    "task_description",
)


def validate_npz(npz_path: Path, expected_task_id: int, expected_init_state: int, expected_seed: int) -> dict[str, Any] | None:
    """Return summary metadata if `npz_path` is intact and matches expected episode identity, else None."""
    if not npz_path.exists():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            for key in REQUIRED_NPZ_KEYS:
                if key not in data:
                    return None
            total_steps = int(data["total_steps"])
            if total_steps <= 0:
                return None
            if int(data["task_id"]) != expected_task_id:
                return None
            if int(data["init_state_id"]) != expected_init_state:
                return None
            if int(data["seed"]) != expected_seed:
                return None
            chunks = data["action_chunks"]
            executed = data["executed_actions"]
            llmd = data["llmd_features"]
            if chunks.ndim != 3 or chunks.shape[1:] != (50, 7):
                return None
            if executed.shape != (total_steps, 7):
                return None
            if llmd.ndim != 2 or llmd.shape != (chunks.shape[0], 1680):
                return None
            for arr_key in ("action_chunks", "executed_actions", "eef_pos", "eef_quat", "gripper_qpos", "joint_pos", "llmd_features"):
                if not np.all(np.isfinite(data[arr_key])):
                    return None
            return {
                "success": bool(data["success"]),
                "success_step": int(data["success_step"]),
                "total_steps": total_steps,
                "num_replans": int(chunks.shape[0]),
                "task_description": str(data["task_description"]),
            }
    except Exception:
        return None


def save_episode_npz(npz_path: Path, ep: EpisodeResult) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_path,
        action_chunks=ep.action_chunks,
        executed_actions=ep.executed_actions,
        replan_steps=ep.replan_steps,
        eef_pos=ep.eef_pos,
        eef_quat=ep.eef_quat,
        gripper_qpos=ep.gripper_qpos,
        joint_pos=ep.joint_pos,
        llmd_features=ep.llmd_features,
        success=np.bool_(ep.success),
        success_step=np.int32(ep.success_step),
        total_steps=np.int32(ep.total_steps),
        task_id=np.int32(ep.task_id),
        init_state_id=np.int32(ep.init_state_id),
        seed=np.int32(ep.seed),
        task_description=np.str_(ep.task_description),
    )
    tmp_path.replace(npz_path)


def write_manifest(manifest_path: Path, payload: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(manifest_path)


def dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024.0 * 1024.0)


def format_summary_table(task_summaries: list[dict[str, Any]]) -> str:
    header = "Task ID | Task Name | Success Rate (X/10) | Avg Steps (Success vs Fail) | Avg Runtime/Ep | Disk Size"
    sep = "-" * len(header)
    lines = [header, sep]
    for ts in task_summaries:
        n_ep = ts["n_episodes"]
        n_succ = ts["n_success"]
        avg_s = f"{ts['avg_steps_success']:.1f}" if ts["avg_steps_success"] is not None else "N/A"
        avg_f = f"{ts['avg_steps_fail']:.1f}" if ts["avg_steps_fail"] is not None else "N/A"
        avg_rt = f"{ts['avg_runtime_s']:.2f}s" if ts["avg_runtime_s"] is not None else "N/A"
        lines.append(
            f"{ts['task_id']} | {ts['task_name']} | {n_succ}/{n_ep} ({ts['success_rate_pct']:.1f}%) | "
            f"{avg_s} vs {avg_f} | {avg_rt} | {ts['disk_size_mb']:.2f} MB"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, default=_REPO_ROOT / "models" / "smolvla_libero")
    ap.add_argument("--task-suite", type=str, default="libero_10")
    ap.add_argument("--task-ids", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--episodes-per-task", type=int, default=10)
    ap.add_argument("--n-action-steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "outputs" / "telemetry" / "baseline_50")
    ap.add_argument("--keep-success-videos", type=int, default=2)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--parity-check", action="store_true", help="Run 2-episode parity check on task_id=0")
    args = ap.parse_args()

    if args.parity_check:
        args.task_ids = [0]
        args.episodes_per_task = 2
        if args.output_dir == _REPO_ROOT / "outputs" / "telemetry" / "baseline_50":
            args.output_dir = _REPO_ROOT / "outputs" / "telemetry" / "parity_2"

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"

    existing_episodes: dict[tuple[int, int], dict[str, Any]] = {}
    if manifest_path.exists() and not args.overwrite:
        try:
            old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for ep_rec in old_manifest.get("episodes", []):
                existing_episodes[(int(ep_rec["task_id"]), int(ep_rec["init_state_id"]))] = ep_rec
        except Exception:
            existing_episodes = {}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_all_start = time.perf_counter()
    runner = SmolVLALiberoRunner(
        model_dir=args.model_dir,
        task_suite_name=args.task_suite,
        n_action_steps=args.n_action_steps,
        seed=args.seed,
    )

    episode_records: list[dict[str, Any]] = []
    task_summaries: list[dict[str, Any]] = []

    for task_id in args.task_ids:
        task_dir = args.output_dir / f"task_{task_id}"
        task_dir.mkdir(parents=True, exist_ok=True)
        task_obj = runner.suite.get_task(task_id)
        task_name = str(task_obj.name)
        task_desc = str(task_obj.language)

        vec_env = None
        succ_videos_kept = 0
        task_ep_records: list[dict[str, Any]] = []

        # Count pre-existing kept success videos if resuming.
        if not args.overwrite:
            for idx in range(args.episodes_per_task):
                vid_path = task_dir / f"ep_{idx:03d}.mp4"
                rec = existing_episodes.get((task_id, idx))
                if vid_path.exists() and rec and rec.get("success"):
                    succ_videos_kept += 1

        try:
            for ep_idx in range(args.episodes_per_task):
                init_state_id = ep_idx
                ep_seed = args.seed + ep_idx
                npz_path = task_dir / f"ep_{ep_idx:03d}.npz"
                vid_path = task_dir / f"ep_{ep_idx:03d}.mp4"

                valid_meta = None if args.overwrite else validate_npz(npz_path, task_id, init_state_id, ep_seed)
                if valid_meta is not None:
                    prev_rec = existing_episodes.get((task_id, ep_idx), {})
                    ep_rec = {
                        "task_id": task_id,
                        "task_name": task_name,
                        "task_description": valid_meta["task_description"],
                        "init_state_id": init_state_id,
                        "seed": ep_seed,
                        "success": valid_meta["success"],
                        "success_step": valid_meta["success_step"],
                        "total_steps": valid_meta["total_steps"],
                        "num_replans": valid_meta["num_replans"],
                        "runtime_s": prev_rec.get("runtime_s"),
                        "npz_path": str(npz_path),
                        "video_path": str(vid_path) if vid_path.exists() else None,
                        "resumed": True,
                    }
                    print(
                        f"[SKIP/VALID] task={task_id} ep={ep_idx} init={init_state_id} "
                        f"success={ep_rec['success']} steps={ep_rec['total_steps']}"
                    )
                    task_ep_records.append(ep_rec)
                    episode_records.append(ep_rec)
                    continue

                if vec_env is None:
                    vec_env = runner._build_vec_env(task_id)

                ep = runner.run_episode(
                    task_id=task_id,
                    init_state_id=init_state_id,
                    seed=ep_seed,
                    vec_env=vec_env,
                    record_video=True,
                )
                save_episode_npz(npz_path, ep)

                saved_video: str | None = None
                if not ep.success or succ_videos_kept < args.keep_success_videos:
                    write_video(str(vid_path), np.stack(ep.video_frames, axis=0), fps=runner.env_cfg.fps)
                    saved_video = str(vid_path)
                    if ep.success:
                        succ_videos_kept += 1
                elif vid_path.exists():
                    vid_path.unlink()

                ep_rec = {
                    "task_id": ep.task_id,
                    "task_name": ep.task_name,
                    "task_description": ep.task_description,
                    "init_state_id": ep.init_state_id,
                    "seed": ep.seed,
                    "success": ep.success,
                    "success_step": ep.success_step,
                    "total_steps": ep.total_steps,
                    "num_replans": int(ep.action_chunks.shape[0]),
                    "runtime_s": round(ep.runtime_s, 3),
                    "npz_path": str(npz_path),
                    "video_path": saved_video,
                    "resumed": False,
                }
                print(
                    f"[DONE] task={task_id} ep={ep_idx} init={init_state_id} "
                    f"success={ep.success} (step={ep.success_step}/{ep.total_steps}) "
                    f"replans={ep.action_chunks.shape[0]} time={ep.runtime_s:.2f}s"
                )
                task_ep_records.append(ep_rec)
                episode_records.append(ep_rec)

                # Incremental crash-safe manifest checkpoint.
                write_manifest(
                    manifest_path,
                    {
                        "task_suite": args.task_suite,
                        "model_dir": str(args.model_dir),
                        "n_action_steps": args.n_action_steps,
                        "base_seed": args.seed,
                        "llmd_vlm_dim": 960,
                        "llmd_expert_dim": 720,
                        "llmd_total_dim": 1680,
                        "episodes": episode_records,
                        "tasks": task_summaries,
                    },
                )
        finally:
            if vec_env is not None:
                vec_env.close()

        succ_steps = [r["total_steps"] for r in task_ep_records if r["success"]]
        fail_steps = [r["total_steps"] for r in task_ep_records if not r["success"]]
        runtimes = [r["runtime_s"] for r in task_ep_records if r["runtime_s"] is not None]
        n_ep = len(task_ep_records)
        n_succ = len(succ_steps)
        task_summaries.append(
            {
                "task_id": task_id,
                "task_name": task_name,
                "task_description": task_desc,
                "n_episodes": n_ep,
                "n_success": n_succ,
                "success_rate_pct": round(100.0 * n_succ / max(1, n_ep), 2),
                "avg_steps_success": round(float(np.mean(succ_steps)), 2) if succ_steps else None,
                "avg_steps_fail": round(float(np.mean(fail_steps)), 2) if fail_steps else None,
                "avg_runtime_s": round(float(np.mean(runtimes)), 2) if runtimes else None,
                "disk_size_mb": round(dir_size_mb(task_dir), 3),
            }
        )

    total_runtime_s = time.perf_counter() - t_all_start
    peak_alloc_mb = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    peak_reserved_mb = torch.cuda.max_memory_reserved() / (1024**2) if torch.cuda.is_available() else 0.0

    final_manifest = {
        "task_suite": args.task_suite,
        "model_dir": str(args.model_dir),
        "n_action_steps": args.n_action_steps,
        "base_seed": args.seed,
        "llmd_vlm_dim": 960,
        "llmd_expert_dim": 720,
        "llmd_total_dim": 1680,
        "total_runtime_s": round(total_runtime_s, 3),
        "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
        "peak_vram_reserved_mb": round(peak_reserved_mb, 2),
        "total_disk_size_mb": round(dir_size_mb(args.output_dir), 3),
        "tasks": task_summaries,
        "episodes": episode_records,
    }
    write_manifest(manifest_path, final_manifest)

    print("\n=== SUMMARY TABLE ===")
    print(format_summary_table(task_summaries))
    print(
        f"\nTotal runtime: {total_runtime_s:.2f}s | "
        f"Peak VRAM allocated: {peak_alloc_mb:.2f} MB ({peak_alloc_mb / 1024:.3f} GiB) | "
        f"Peak VRAM reserved: {peak_reserved_mb:.2f} MB ({peak_reserved_mb / 1024:.3f} GiB) | "
        f"Manifest: {manifest_path}"
    )


if __name__ == "__main__":
    main()
