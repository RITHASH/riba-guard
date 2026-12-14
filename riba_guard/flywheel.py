"""Failure Data Flywheel: ring-buffered incident capture and self-contained bundle export."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np


def _write_h264_mp4(path: Path, frames_rgb: list[np.ndarray], fps: int) -> bool:
    """Encode RGB uint8 frames as universal H.264 yuv420p MP4 with even dimensions."""
    if not frames_rgb:
        return False
    try:
        import av
    except ImportError:
        return False

    h, w = frames_rgb[0].shape[:2]
    even_h = h if h % 2 == 0 else h - 1
    even_w = w if w % 2 == 0 else w - 1
    if even_h <= 0 or even_w <= 0:
        return False

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=int(fps))
        stream.width = even_w
        stream.height = even_h
        stream.pix_fmt = "yuv420p"
        for frame_arr in frames_rgb:
            if frame_arr.shape[0] != even_h or frame_arr.shape[1] != even_w:
                frame_arr = frame_arr[:even_h, :even_w]
            frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(frame_arr), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return True


def _annotate_incident_frame(frame_rgb: np.ndarray, step: int, state: str, wrist_tilt_deg: float) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        return frame_rgb

    img = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    bar_h = 36
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:bar_h, :] = (20, 22, 26)
    canvas[bar_h:, :] = img
    if "SAFE_HALT" in state:
        col = (40, 60, 240)
    elif "ALERT" in state or "RECOVER" in state:
        col = (0, 185, 255)
    else:
        col = (210, 210, 210)
    cv2.rectangle(canvas, (0, 0), (w, 3), col, thickness=-1)
    txt = f"STEP {step} | {state} | Tilt={wrist_tilt_deg:.1f}deg"
    cv2.putText(canvas, txt[:52], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


class FailureRecorder:
    """Ring-buffered flywheel exporter writing `failure_report.json`, `trace.npz`, and `incident.mp4`."""

    def __init__(
        self,
        output_dir: str | Path = "outputs/failure_bundles",
        *,
        pre_window: int = 60,
        fps: int = 20,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.pre_window = int(pre_window)
        self.fps = int(fps)
        self._ring: deque[dict[str, Any]] = deque(maxlen=self.pre_window)
        self._trace: list[dict[str, Any]] = []
        self._incident_started: bool = False

    def reset(self) -> None:
        self._ring = deque(maxlen=self.pre_window)
        self._trace = []
        self._incident_started = False

    def mark_incident(self) -> None:
        if not self._incident_started:
            self._incident_started = True
            self._trace.extend(self._ring)
            self._ring.clear()

    def record_step(
        self,
        *,
        step: int,
        eef_pos: np.ndarray,
        eef_quat: np.ndarray | None,
        gripper_qpos: np.ndarray,
        action: np.ndarray,
        wrist_tilt_deg: float,
        state: str,
        scores: dict[str, float] | None,
        frame: np.ndarray | None = None,
    ) -> None:
        sc = scores or {}
        rec = {
            "step": int(step),
            "eef_pos": np.asarray(eef_pos, dtype=np.float32).copy(),
            "eef_quat": (
                np.asarray(eef_quat, dtype=np.float32).copy()
                if eef_quat is not None
                else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            ),
            "gripper_qpos": np.asarray(gripper_qpos, dtype=np.float32).copy(),
            "action": np.asarray(action, dtype=np.float32).copy(),
            "wrist_tilt_deg": float(wrist_tilt_deg),
            "state": str(state),
            "acc": float(sc.get("acc", 0.0)),
            "llmd": float(sc.get("llmd", 0.0)),
            "disp_w": float(sc.get("disp_w", 1.0)),
            "stall_score": float(sc.get("stall_score", 0.0)),
            "osc_ratio": float(sc.get("osc_ratio", 0.0)),
            "fused_score": float(sc.get("fused_score", 0.0)),
            "frame": np.asarray(frame, dtype=np.uint8).copy() if frame is not None else None,
        }
        if self._incident_started:
            self._trace.append(rec)
        else:
            self._ring.append(rec)

    def export_bundle(
        self,
        episode_id: str,
        *,
        success: bool,
        halted: bool,
        events: list[Any],
        extra_meta: dict[str, Any] | None = None,
        force: bool = False,
    ) -> Path | None:
        """Export self-contained failure bundle if halted or failed after alerts; None on clean success."""
        if not force and not halted and (success or not (self._incident_started or events)):
            return None

        if not self._trace and self._ring:
            self._trace.extend(self._ring)
        if not self._trace:
            return None

        bundle_dir = self.output_dir / str(episode_id)
        bundle_dir.mkdir(parents=True, exist_ok=True)

        ev_dicts = [asdict(ev) if hasattr(ev, "__dataclass_fields__") else dict(ev) for ev in events]
        steps = np.asarray([r["step"] for r in self._trace], dtype=np.int32)
        eef_pos = np.stack([r["eef_pos"] for r in self._trace], axis=0).astype(np.float32)
        eef_quat = np.stack([r["eef_quat"] for r in self._trace], axis=0).astype(np.float32)
        gripper_qpos = np.stack([r["gripper_qpos"] for r in self._trace], axis=0).astype(np.float32)
        actions = np.stack([r["action"] for r in self._trace], axis=0).astype(np.float32)
        wrist_tilt = np.asarray([r["wrist_tilt_deg"] for r in self._trace], dtype=np.float32)
        acc = np.asarray([r["acc"] for r in self._trace], dtype=np.float32)
        llmd = np.asarray([r["llmd"] for r in self._trace], dtype=np.float32)
        disp_w = np.asarray([r["disp_w"] for r in self._trace], dtype=np.float32)
        stall_score = np.asarray([r["stall_score"] for r in self._trace], dtype=np.float32)
        osc_ratio = np.asarray([r["osc_ratio"] for r in self._trace], dtype=np.float32)
        fused_score = np.asarray([r["fused_score"] for r in self._trace], dtype=np.float32)

        np.savez_compressed(
            bundle_dir / "trace.npz",
            steps=steps,
            eef_pos=eef_pos,
            eef_quat=eef_quat,
            gripper_qpos=gripper_qpos,
            actions=actions,
            wrist_tilt_deg=wrist_tilt,
            acc=acc,
            llmd=llmd,
            disp_w=disp_w,
            stall_score=stall_score,
            osc_ratio=osc_ratio,
            fused_score=fused_score,
        )

        frames = [
            _annotate_incident_frame(r["frame"], r["step"], r["state"], r["wrist_tilt_deg"])
            for r in self._trace
            if r["frame"] is not None
        ]
        video_written = _write_h264_mp4(bundle_dir / "incident.mp4", frames, self.fps) if frames else False

        report = {
            "episode_id": str(episode_id),
            "success": bool(success),
            "safe_halted": bool(halted),
            "steps_recorded": int(len(self._trace)),
            "step_range": [int(steps[0]), int(steps[-1])],
            "max_wrist_tilt_deg": round(float(np.max(wrist_tilt)), 2),
            "score_peaks": {
                "max_acc": round(float(np.max(acc)), 3),
                "max_llmd": round(float(np.max(llmd)), 3),
                "min_disp_w": round(float(np.min(disp_w)), 4),
                "max_fused": round(float(np.max(fused_score)), 3),
            },
            "events": ev_dicts,
            "files": {
                "trace_npz": "trace.npz",
                "incident_mp4": "incident.mp4" if video_written else None,
            },
            "meta": extra_meta or {},
        }
        (bundle_dir / "failure_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return bundle_dir
