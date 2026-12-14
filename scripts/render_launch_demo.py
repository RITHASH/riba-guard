"""Telemetry-Upgraded Split-Screen Launch Demo Renderer (`outputs/demo/riba_guard_launch_demo.mp4`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.eval_two_track import FaultInjectorCallbacks  # noqa: E402
from src.recovery_controller import GuardedRolloutManager, RecoveryConfig, RecoveryController  # noqa: E402
from src.smolvla_runner import SmolVLALiberoRunner  # noqa: E402
from riba_guard import FailureWatchdog  # noqa: E402
from riba_guard.flywheel import _write_h264_mp4  # noqa: E402


def _draw_panel_frame(
    frame_rgb: np.ndarray,
    header: str,
    status: str,
    accent_bgr: tuple[int, int, int],
    extra_tag: str = "",
) -> np.ndarray:
    img = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    bar_h = 54
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:bar_h, :] = (20, 22, 26)
    canvas[bar_h:, :] = img
    cv2.rectangle(canvas, (0, 0), (w, 4), accent_bgr, thickness=-1)
    cv2.putText(canvas, header[:44], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, status[:44], (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.43, accent_bgr, 1, cv2.LINE_AA)
    if extra_tag:
        cv2.putText(canvas, extra_tag, (w - 110, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 195, 210), 1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def _draw_sparkline(
    panel_bgr: np.ndarray,
    x0: int,
    y0: int,
    pw: int,
    ph: int,
    values: list[float],
    thresh: float,
    y_max: float,
    title: str,
    curr_val_str: str,
    line_bgr: tuple[int, int, int],
    *,
    is_alert: bool = False,
    thresh_mode: str = "upper",
) -> None:
    border_col = (45, 55, 245) if is_alert else (60, 66, 78)
    bg_col = (28, 22, 34) if is_alert else (24, 27, 34)
    cv2.rectangle(panel_bgr, (x0, y0), (x0 + pw, y0 + ph), bg_col, thickness=-1)
    cv2.rectangle(panel_bgr, (x0, y0), (x0 + pw, y0 + ph), border_col, thickness=(2 if is_alert else 1))

    hdr_col = (70, 90, 255) if is_alert else (210, 220, 235)
    cv2.putText(panel_bgr, title, (x0 + 6, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.39, hdr_col, 1, cv2.LINE_AA)
    cv2.putText(panel_bgr, curr_val_str, (x0 + pw - 68, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.39, hdr_col, 1, cv2.LINE_AA)

    gx0, gx1 = x0 + 6, x0 + pw - 6
    gy0, gy1 = y0 + 24, y0 + ph - 8
    gh = max(1, gy1 - gy0)
    gw = max(1, gx1 - gx0)

    # Dashed red threshold line
    if thresh_mode == "upper":
        t_norm = min(1.0, max(0.0, thresh / max(y_max, 1e-6)))
    else:
        t_norm = min(1.0, max(0.0, thresh / max(y_max, 1e-6)))
    ty = int(gy1 - t_norm * gh)
    for dx in range(gx0, gx1, 8):
        cv2.line(panel_bgr, (dx, ty), (min(gx1, dx + 4), ty), (50, 55, 235), 1)

    if len(values) >= 2:
        win = values[-80:]
        pts = []
        for i, v in enumerate(win):
            px = int(gx0 + (i / max(1, len(win) - 1)) * gw)
            vn = min(1.0, max(0.0, float(v) / max(y_max, 1e-6)))
            py = int(gy1 - vn * gh)
            pts.append((px, py))
        cv2.polylines(panel_bgr, [np.array(pts, dtype=np.int32)], False, line_bgr, 2, cv2.LINE_AA)
        cv2.circle(panel_bgr, pts[-1], 3, (50, 65, 255) if is_alert else line_bgr, -1)


def _draw_telemetry_strip(
    width: int,
    tele_hist: list[dict[str, Any]],
    wd: FailureWatchdog,
    active_alert_reason: str | None,
) -> np.ndarray:
    strip_h = 136
    panel = np.zeros((strip_h, width, 3), dtype=np.uint8)
    panel[:, :] = (16, 18, 22)
    cv2.line(panel, (0, 0), (width, 0), (58, 64, 76), 1)

    pad = 8
    box_w = (width - 5 * pad) // 4
    box_h = strip_h - 2 * pad

    acc_norm = [t["acc"] / max(wd.config.acc_thresh, 1e-6) for t in tele_hist]
    llmd_norm = [t["llmd"] / max(wd.config.llmd_thresh, 1e-6) for t in tele_hist]
    disp_vals = [min(0.25, t["disp_w"]) for t in tele_hist]
    latest = tele_hist[-1] if tele_hist else {"acc": 0.0, "llmd": 0.0, "disp_w": 1.0, "wrist_tilt_deg": 0.0}

    _draw_sparkline(
        panel, pad, pad, box_w, box_h,
        acc_norm, thresh=1.0, y_max=2.2,
        title="ACC (ratio)", curr_val_str=f"{acc_norm[-1] if acc_norm else 0.0:.2f}",
        line_bgr=(240, 200, 70), is_alert=(active_alert_reason == "ACC"),
    )
    _draw_sparkline(
        panel, 2 * pad + box_w, pad, box_w, box_h,
        llmd_norm, thresh=1.0, y_max=1.8,
        title="LLMD (ratio)", curr_val_str=f"{llmd_norm[-1] if llmd_norm else 0.0:.2f}",
        line_bgr=(230, 145, 255), is_alert=(active_alert_reason == "LLMD"),
    )
    _draw_sparkline(
        panel, 3 * pad + 2 * box_w, pad, box_w, box_h,
        disp_vals, thresh=wd.config.stall_disp_thresh, y_max=0.25,
        title="disp60 (m)", curr_val_str=f"{latest['disp_w']:.3f}m",
        line_bgr=(80, 225, 165), is_alert=(active_alert_reason in ("Stall", "Osc", "Gripper")),
        thresh_mode="lower",
    )

    # Box 4: Live Wrist Tilt Gauge
    x4 = 4 * pad + 3 * box_w
    tilt = float(latest["wrist_tilt_deg"])
    tilt_alert = tilt >= 18.0
    cv2.rectangle(panel, (x4, pad), (x4 + box_w, pad + box_h), (28, 22, 34) if tilt_alert else (24, 27, 34), -1)
    cv2.rectangle(panel, (x4, pad), (x4 + box_w, pad + box_h), (45, 55, 245) if tilt_alert else (60, 66, 78), 2 if tilt_alert else 1)
    cv2.putText(panel, "WRIST TILT (deg)", (x4 + 8, pad + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (210, 220, 235), 1, cv2.LINE_AA)
    tilt_col = (55, 85, 255) if tilt >= 18.0 else ((0, 205, 255) if tilt >= 6.0 else (80, 230, 110))
    cv2.putText(panel, f"{tilt:5.1f} deg", (x4 + 12, pad + 60), cv2.FONT_HERSHEY_SIMPLEX, 0.72, tilt_col, 2, cv2.LINE_AA)
    # Gauge bar (0..60 deg)
    bx0, bx1 = x4 + 10, x4 + box_w - 10
    by0, by1 = pad + 82, pad + 98
    cv2.rectangle(panel, (bx0, by0), (bx1, by1), (45, 48, 56), -1)
    fill_w = int(min(1.0, tilt / 60.0) * (bx1 - bx0))
    if fill_w > 0:
        cv2.rectangle(panel, (bx0, by0), (bx0 + fill_w, by1), tilt_col, -1)
    cv2.putText(panel, "Target < 5.0 deg", (x4 + 10, pad + 114), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (150, 160, 175), 1, cv2.LINE_AA)

    return cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)


def main() -> None:
    wd = FailureWatchdog.load(_REPO_ROOT / "outputs" / "watchdog")
    runner = SmolVLALiberoRunner(_REPO_ROOT / "models" / "smolvla_libero", seed=1000)

    # Determine confirmed Tier-2 SAFE_HALT seed from Step 2 verification if present
    safehalt_summary = _REPO_ROOT / "outputs" / "recovery" / "v1_safehalt_summary.json"
    if safehalt_summary.exists():
        sh = json.loads(safehalt_summary.read_text(encoding="utf-8"))["safe_halt"]
        sh_tid, sh_ep = int(sh["task_id"]), int(sh["init_state_id"])
    else:
        sh_tid, sh_ep = 3, 0

    clips_spec = [
        {"task_id": 1, "init_state_id": 1, "fault_type": "BUMP_TWIST", "safe_halt": True, "tag": "llmd_rescue"},
        {"task_id": 4, "init_state_id": 0, "fault_type": "BUMP_TWIST", "safe_halt": True, "tag": "stall_rescue"},
        {"task_id": sh_tid, "init_state_id": sh_ep, "fault_type": "BUMP_TWIST", "safe_halt": True, "tag": "tier2_safe_halt"},
    ]

    demo_dir = _REPO_ROOT / "outputs" / "demo"
    clips_dir = demo_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    all_frames: list[np.ndarray] = []
    manifest: list[dict[str, Any]] = []

    for clip_i, spec in enumerate(clips_spec, start=1):
        tid = spec["task_id"]
        ep_id = spec["init_state_id"]
        ep_seed = 1000 + tid * 1000 + ep_id
        ftype = spec["fault_type"]

        fi_base = FaultInjectorCallbacks(runner, ftype, inner=None)
        ep_base = runner.run_episode(
            tid, ep_id, seed=ep_seed, max_steps=650, vec_env=None, callbacks=fi_base.build(), record_video=True
        )

        rc = RecoveryController(RecoveryConfig(enable_safe_halt=spec["safe_halt"], best_of_k_handoff=1))
        mgr = GuardedRolloutManager(wd, rc)
        fi_guard = FaultInjectorCallbacks(runner, ftype, inner=mgr.build_callbacks())
        ep_guard = runner.run_episode(
            tid, ep_id, seed=ep_seed, max_steps=650, vec_env=None, callbacks=fi_guard.build(), record_video=True
        )

        f_step = int(fi_guard.fault_start_step)
        f_dur = 8
        # For Tier-2 Safe Halt clip, show Base continuing slightly past Guarded halt to contrast thrashing vs Safe Halt
        n_frames = min(len(ep_base.video_frames), len(ep_guard.video_frames) + 40) if rc.is_halted else max(
            len(ep_base.video_frames), len(ep_guard.video_frames)
        )
        g_labels = ["MONITORING"] + list(mgr.step_labels)
        g_tele = (
            [{"step": 0, "label": "MONITORING", "wrist_tilt_deg": 0.0, "acc": 0.0, "llmd": 0.0, "disp_w": 0.25, "fused": 0.0}]
            + list(mgr.step_telemetry)
        )
        task_short = ep_guard.task_description.capitalize()
        clip_frames: list[np.ndarray] = []
        active_alert_reason: str | None = None
        alert_hold = 0

        for idx in range(n_frames):
            fb = ep_base.video_frames[min(idx, len(ep_base.video_frames) - 1)]
            b_done = idx >= len(ep_base.video_frames) - 1
            if b_done:
                b_stat = "SUCCESS" if ep_base.success else "TIMEOUT / THRASHING (FAIL)"
                b_col = (70, 215, 95) if ep_base.success else (55, 65, 240)
            elif f_step <= idx < f_step + f_dur + 8:
                b_stat = f"FAULT INJECTED (@{f_step})"
                b_col = (50, 140, 255)
            elif idx >= f_step + f_dur + 8:
                b_stat = "UNRECOVERED / DRIFTING"
                b_col = (80, 110, 235)
            else:
                b_stat = "RUNNING"
                b_col = (210, 210, 210)
            left = _draw_panel_frame(fb, "BASE SMOLVLA | ARM BUMP + ~29 DEG TWIST", f"STEP {min(idx, ep_base.total_steps)} | {b_stat}", b_col)

            fg = ep_guard.video_frames[min(idx, len(ep_guard.video_frames) - 1)]
            raw_lbl = g_labels[min(idx, len(g_labels) - 1)]
            if "ALERT [" in raw_lbl or "SAFE_HALT [" in raw_lbl:
                for sig in ("ACC", "LLMD", "Stall", "Osc", "Gripper"):
                    if sig in raw_lbl:
                        active_alert_reason = sig
                        alert_hold = 28
            elif alert_hold > 0:
                alert_hold -= 1
            else:
                active_alert_reason = None

            if "SUCCESS" in raw_lbl:
                r_stat, r_col = "SUCCESS", (70, 225, 95)
            elif "SAFE_HALTED" in raw_lbl:
                r_stat, r_col = f"TIER-2 SAFE HALT (@{ep_guard.total_steps}) + BUNDLE", (55, 70, 255)
            elif "SAFE_HALT" in raw_lbl:
                r_stat, r_col = raw_lbl, (55, 85, 255)
            elif f_step <= idx < f_step + f_dur:
                r_stat, r_col = f"FAULT INJECTED (@{f_step})", (50, 140, 255)
            elif "ALERT" in raw_lbl:
                r_stat, r_col = raw_lbl, (40, 90, 255)
            elif "RECOVERING" in raw_lbl:
                r_stat, r_col = "6-DOF UN-TWIST + RETREAT", (0, 200, 255)
            elif "RESUMED" in raw_lbl:
                r_stat, r_col = "RESUMED POLICY", (245, 200, 50)
            else:
                r_stat, r_col = "MONITORING", (210, 210, 210)

            right = _draw_panel_frame(
                fg, f"RIBA-GUARD (v0.1.0) | T{tid}-E{ep_id}", f"STEP {min(idx, ep_guard.total_steps)} | {r_stat}", r_col
            )

            pair = np.concatenate([left, right], axis=1)
            pw = pair.shape[1]
            # Guarantee strictly even width
            if pw % 2 != 0:
                pair = pair[:, : pw - 1]
                pw = pair.shape[1]

            top_h = 30
            top = np.zeros((top_h, pw, 3), dtype=np.uint8)
            top[:, :] = (14, 15, 18)
            top_bgr = cv2.cvtColor(top, cv2.COLOR_RGB2BGR)
            cv2.putText(
                top_bgr,
                f"Clip {clip_i}/3 | Task {tid}: {task_short[:68]}",
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                (225, 235, 245),
                1,
                cv2.LINE_AA,
            )
            top_rgb = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2RGB)
            strip = _draw_telemetry_strip(pw, g_tele[: min(idx + 1, len(g_tele))], wd, active_alert_reason)
            full_frame = np.concatenate([top_rgb, pair, strip], axis=0)
            if full_frame.shape[0] % 2 != 0:
                full_frame = full_frame[: full_frame.shape[0] - 1, :]
            clip_frames.append(full_frame)

        clip_frames.extend([clip_frames[-1]] * int(runner.env_cfg.fps * 1.5))
        clip_path = clips_dir / f"launch_clip_{clip_i}_task{tid}_ep{ep_id}_{spec['tag']}.mp4"
        ok = _write_h264_mp4(clip_path, clip_frames, runner.env_cfg.fps)
        assert ok, f"Failed to write H.264 clip {clip_path}"
        all_frames.extend(clip_frames)
        manifest.append(
            {
                "clip_idx": clip_i,
                "tag": spec["tag"],
                "task_id": tid,
                "init_state_id": ep_id,
                "base_success": bool(ep_base.success),
                "guarded_success": bool(ep_guard.success),
                "guarded_halted": bool(rc.is_halted),
                "guarded_steps": int(ep_guard.total_steps),
                "events": mgr.export_events(),
                "clip_path": clip_path.relative_to(_REPO_ROOT).as_posix(),
                "frame_shape": list(clip_frames[0].shape),
            }
        )
        print(f"[LAUNCH CLIP {clip_i}/3] {clip_path} ({len(clip_frames)} frames, shape={clip_frames[0].shape})", flush=True)

    out_video = demo_dir / "riba_guard_launch_demo.mp4"
    ok_all = _write_h264_mp4(out_video, all_frames, runner.env_cfg.fps)
    assert ok_all
    (demo_dir / "launch_demo_manifest.json").write_text(
        json.dumps({"video": out_video.relative_to(_REPO_ROOT).as_posix(), "clips": manifest}, indent=2),
        encoding="utf-8",
    )
    print(f"[LAUNCH DEMO READY] {out_video} ({len(all_frames)} frames, size={out_video.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
