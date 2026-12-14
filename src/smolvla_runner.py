"""Modular SmolVLA + LIBERO rollout engine with full chunk & LLMD telemetry."""

from __future__ import annotations

import os
import random
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# Ensure offline local execution and Windows robosuite/LIBERO compatibility
# before any lerobot/robosuite/libero modules are imported.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import win_robosuite_compat

win_robosuite_compat.apply()

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from libero.libero import benchmark  # noqa: E402
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig  # noqa: E402
from lerobot.envs.libero import LiberoEnv  # noqa: E402
from lerobot.envs.utils import preprocess_observation  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from lerobot.utils.constants import ACTION  # noqa: E402
from lerobot.utils.random_utils import set_seed  # noqa: E402

DEFAULT_RENAME_MAP: dict[str, str] = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


@dataclass
class RolloutCallbacks:
    """Optional hooks for Step 3/4 live failure detection and recovery."""

    on_episode_start: Callable[[int, int, dict[str, Any]], None] | None = None
    get_override_action: Callable[[int, dict[str, Any]], np.ndarray | None] | None = None
    on_chunk_predicted: (
        Callable[[int, np.ndarray, np.ndarray, dict[str, Any]], np.ndarray | None] | None
    ) = None
    on_step_executed: (
        Callable[[int, np.ndarray, dict[str, Any], float, bool, dict[str, Any]], bool] | None
    ) = None
    get_best_of_k: Callable[[int], int] | None = None
    select_chunk_from_candidates: (
        Callable[[int, list[np.ndarray], list[np.ndarray], dict[str, Any]], int] | None
    ) = None


@dataclass
class EpisodeResult:
    """Complete telemetry and video frames collected from a single rollout."""

    task_id: int
    task_name: str
    task_description: str
    init_state_id: int
    seed: int
    success: bool
    success_step: int
    total_steps: int
    runtime_s: float
    action_chunks: np.ndarray
    executed_actions: np.ndarray
    replan_steps: np.ndarray
    eef_pos: np.ndarray
    eef_quat: np.ndarray
    gripper_qpos: np.ndarray
    joint_pos: np.ndarray
    llmd_features: np.ndarray
    video_frames: list[np.ndarray] = field(default_factory=list)


class LLMDFeatureHook:
    """Context manager capturing VLM prefix + final Action-Expert hidden means from `vlm_with_expert.forward`."""

    def __init__(self, policy: SmolVLAPolicy) -> None:
        self._module = policy.model.vlm_with_expert
        self._chunk_size = int(policy.config.chunk_size)
        self._orig_forward: Any = None
        self._vlm_prefix_mean: torch.Tensor | None = None
        self._expert_last_mean: torch.Tensor | None = None

    def __enter__(self) -> LLMDFeatureHook:
        self._orig_forward = self._module.forward

        def _wrapped_forward(*args: Any, **kwargs: Any) -> Any:
            output = self._orig_forward(*args, **kwargs)
            self._capture(args, kwargs, output)
            return output

        self._module.forward = _wrapped_forward
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._orig_forward is not None:
            self._module.forward = self._orig_forward
            self._orig_forward = None

    def reset_step(self) -> None:
        self._vlm_prefix_mean = None
        self._expert_last_mean = None

    def _capture(
        self,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: Any,
    ) -> None:
        outputs_embeds = output[0] if isinstance(output, tuple) else output
        if not isinstance(outputs_embeds, (list, tuple)) or len(outputs_embeds) != 2:
            return

        prefix_out, suffix_out = outputs_embeds

        # Prefix prefill call: inputs_embeds=[prefix_embs, None] -> prefix_out is (B, L_prefix, 960)
        if prefix_out is not None and suffix_out is None:
            att_mask = kwargs.get("attention_mask")
            if att_mask is None and len(args) >= 1:
                att_mask = args[0]

            if (
                isinstance(att_mask, torch.Tensor)
                and att_mask.ndim == 3
                and att_mask.shape[1] == prefix_out.shape[1]
                and att_mask.shape[2] == prefix_out.shape[1]
            ):
                valid_mask = att_mask.diagonal(dim1=1, dim2=2).to(dtype=prefix_out.dtype)
                denom = valid_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
                pooled = (prefix_out * valid_mask.unsqueeze(-1)).sum(dim=1) / denom
            else:
                pooled = prefix_out.mean(dim=1)

            self._vlm_prefix_mean = pooled[0].detach().to(device="cpu", dtype=torch.float32)

        # Euler denoising call: inputs_embeds=[None, suffix_embs] -> suffix_out is (B, chunk_size, 720)
        if suffix_out is not None:
            action_tokens = suffix_out[:, -self._chunk_size :, :]
            pooled_exp = action_tokens.mean(dim=1)
            self._expert_last_mean = pooled_exp[0].detach().to(device="cpu", dtype=torch.float32)

    def pop_feature(self) -> np.ndarray:
        if self._vlm_prefix_mean is None or self._expert_last_mean is None:
            raise RuntimeError(
                "LLMDFeatureHook did not capture both VLM prefix and Action Expert hidden features."
            )
        combined = torch.cat([self._vlm_prefix_mean, self._expert_last_mean], dim=0)
        self.reset_step()
        return combined.to(dtype=torch.float16).numpy()


def _extract_proprio_step(raw_obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract single-step proprioceptive arrays from vectorized LiberoEnv observation."""
    rs = raw_obs["robot_state"]
    eef_pos = np.asarray(rs["eef"]["pos"][0], dtype=np.float32)
    eef_quat = np.asarray(rs["eef"]["quat"][0], dtype=np.float32)
    gripper_qpos = np.asarray(rs["gripper"]["qpos"][0], dtype=np.float32)
    joint_pos = np.asarray(rs["joints"]["pos"][0], dtype=np.float32)
    return eef_pos, eef_quat, gripper_qpos, joint_pos


def _extract_vis_frame(raw_obs: dict[str, Any]) -> np.ndarray:
    """Return upright (H, W, 3) uint8 agentview frame matching LiberoEnv.render()."""
    img = raw_obs["pixels"]["image"][0]
    return np.ascontiguousarray(img[::-1, ::-1])


class SmolVLALiberoRunner:
    """Direct receding-horizon runner for SmolVLA on LIBERO with lerobot-eval parity."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        task_suite_name: str = "libero_10",
        n_action_steps: int = 10,
        device: str = "cuda",
        rename_map: dict[str, str] | None = None,
        seed: int = 1000,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.task_suite_name = task_suite_name
        self.n_action_steps = int(n_action_steps)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.rename_map = dict(DEFAULT_RENAME_MAP if rename_map is None else rename_map)
        self.base_seed = int(seed)

        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = True
        set_seed(self.base_seed)
        self._active_libero_env: LiberoEnv | None = None

        self.policy_cfg = SmolVLAConfig.from_pretrained(str(self.model_dir))
        self.policy_cfg.pretrained_path = self.model_dir
        self.policy_cfg.device = str(self.device)
        self.policy_cfg.n_action_steps = self.n_action_steps

        self.policy = SmolVLAPolicy.from_pretrained(str(self.model_dir), config=self.policy_cfg)
        self.policy.to(self.device)
        self.policy.eval()

        preprocessor_overrides = {
            "device_processor": {"device": str(self.device)},
            "rename_observations_processor": {"rename_map": self.rename_map},
        }
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=self.policy_cfg,
            pretrained_path=str(self.model_dir),
            preprocessor_overrides=preprocessor_overrides,
        )

        self.env_cfg = LiberoEnvConfig(task=self.task_suite_name)
        self.env_preprocessor, self.env_postprocessor = self.env_cfg.get_env_processors()
        self.suite = benchmark.get_benchmark_dict()[self.task_suite_name]()

    def _build_vec_env(self, task_id: int) -> gym.vector.SyncVectorEnv:
        def _make_one() -> LiberoEnv:
            return LiberoEnv(
                task_suite=self.suite,
                task_id=task_id,
                task_suite_name=self.task_suite_name,
                episode_length=self.env_cfg.episode_length,
                camera_name=self.env_cfg.camera_name,
                obs_type=self.env_cfg.obs_type,
                render_mode=self.env_cfg.render_mode,
                observation_height=self.env_cfg.observation_height,
                observation_width=self.env_cfg.observation_width,
                init_states=self.env_cfg.init_states,
                episode_index=0,
                n_envs=1,
                camera_name_mapping=self.env_cfg.camera_name_mapping,
                control_freq=self.env_cfg.fps,
                control_mode=self.env_cfg.control_mode,
                is_libero_plus=self.env_cfg.is_libero_plus,
                hard_reset=self.env_cfg.hard_reset,
            )

        return gym.vector.SyncVectorEnv(
            [_make_one],
            autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP,
        )

    def _prepare_policy_batch(self, raw_obs: dict[str, Any], task_description: str) -> dict[str, Any]:
        obs = preprocess_observation(raw_obs)
        obs["task"] = [task_description]
        obs = self.env_preprocessor(obs)
        obs = self.preprocessor(obs)
        return obs

    def _postprocess_chunk(self, chunk_tensor: torch.Tensor) -> np.ndarray:
        """Unnormalize and env-postprocess a full (1, chunk_size, 7) action chunk."""
        unnorm = self.postprocessor(chunk_tensor)
        transition = self.env_postprocessor({ACTION: unnorm})
        chunk_out = transition[ACTION].detach().to("cpu", dtype=torch.float32).numpy()
        if chunk_out.ndim != 3 or chunk_out.shape[0] != 1:
            raise ValueError(f"Expected unnormalized chunk shape (1, C, D), got {chunk_out.shape}")
        return chunk_out[0]

    def run_episode(
        self,
        task_id: int,
        init_state_id: int,
        *,
        seed: int | None = None,
        max_steps: int | None = None,
        vec_env: gym.vector.SyncVectorEnv | None = None,
        callbacks: RolloutCallbacks | None = None,
        record_video: bool = True,
    ) -> EpisodeResult:
        """Run one closed-loop LIBERO episode with explicit receding-horizon replanning."""
        ep_seed = self.base_seed + int(task_id) * 1000 + int(init_state_id) if seed is None else int(seed)
        owns_env = vec_env is None
        if vec_env is None:
            vec_env = self._build_vec_env(task_id)

        try:
            libero_env: LiberoEnv = vec_env.envs[0]  # type: ignore[assignment]
            libero_env.init_state_id = int(init_state_id)
            task_name = str(libero_env.task)
            task_description = str(libero_env.task_description)
            effective_max_steps = int(libero_env._max_episode_steps if max_steps is None else max_steps)

            # Strict per-episode deterministic seeding for A/B integrity
            random.seed(ep_seed)
            np.random.seed(ep_seed)
            torch.manual_seed(ep_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(ep_seed)

            self.policy.reset()
            raw_obs, _ = vec_env.reset(seed=[ep_seed])
            if getattr(libero_env, "_env", None) is not None and getattr(libero_env._env, "sim", None) is not None:
                libero_env._env.sim.data.qacc_warmstart[:] = 0.0
            self._active_libero_env = libero_env
            if callbacks is not None and callbacks.on_episode_start is not None:
                callbacks.on_episode_start(int(task_id), int(init_state_id), raw_obs)

            t_start = time.perf_counter()
            video_frames: list[np.ndarray] = [_extract_vis_frame(raw_obs)] if record_video else []

            action_chunks: list[np.ndarray] = []
            replan_steps: list[int] = []
            llmd_features: list[np.ndarray] = []
            executed_actions: list[np.ndarray] = []
            eef_pos_list: list[np.ndarray] = []
            eef_quat_list: list[np.ndarray] = []
            gripper_qpos_list: list[np.ndarray] = []
            joint_pos_list: list[np.ndarray] = []

            pending_actions: np.ndarray | None = None
            pending_cursor = 0
            success = False
            success_step = -1
            step_idx = 0

            with LLMDFeatureHook(self.policy) as llmd_hook, torch.inference_mode():
                while step_idx < effective_max_steps:
                    override_step_action: np.ndarray | None = None
                    if callbacks is not None and callbacks.get_override_action is not None:
                        override_step_action = callbacks.get_override_action(step_idx, raw_obs)

                    if override_step_action is not None:
                        # Recovery active: skip SmolVLA GPU inference and force immediate replan afterward
                        pending_actions = None
                        pending_cursor = 0
                        action_vec = np.asarray(override_step_action, dtype=np.float32)
                    else:
                        if pending_actions is None or pending_cursor >= len(pending_actions):
                            batch = self._prepare_policy_batch(raw_obs, task_description)
                            k_cands = 1
                            if (
                                callbacks is not None
                                and callbacks.get_best_of_k is not None
                                and callbacks.select_chunk_from_candidates is not None
                            ):
                                k_cands = max(1, int(callbacks.get_best_of_k(step_idx)))

                            if k_cands > 1:
                                saved_queues = (
                                    {qk: deque(qv, maxlen=qv.maxlen) for qk, qv in self.policy._queues.items()}
                                    if hasattr(self.policy, "_queues") and isinstance(self.policy._queues, dict)
                                    else None
                                )
                                cand_chunks: list[np.ndarray] = []
                                cand_feats: list[np.ndarray] = []
                                final_queues = None
                                for cand_i in range(k_cands):
                                    if saved_queues is not None:
                                        self.policy._queues = {
                                            qk: deque(qv, maxlen=qv.maxlen) for qk, qv in saved_queues.items()
                                        }
                                    llmd_hook.reset_step()
                                    gen_i = torch.Generator(device=self.device).manual_seed(
                                        int(ep_seed) * 1000 + int(step_idx) * 31 + int(cand_i)
                                    )
                                    noise_i = torch.randn(
                                        (1, int(self.policy_cfg.chunk_size), int(self.policy_cfg.max_action_dim)),
                                        generator=gen_i,
                                        device=self.device,
                                        dtype=torch.float32,
                                    )
                                    ct = self.policy.predict_action_chunk(dict(batch), noise=noise_i)
                                    cand_chunks.append(self._postprocess_chunk(ct))
                                    cand_feats.append(llmd_hook.pop_feature())
                                    if cand_i == 0 and hasattr(self.policy, "_queues"):
                                        final_queues = self.policy._queues
                                if final_queues is not None:
                                    self.policy._queues = final_queues
                                best_idx = int(
                                    callbacks.select_chunk_from_candidates(step_idx, cand_chunks, cand_feats, raw_obs)
                                )
                                chunk_np = cand_chunks[best_idx]
                                llmd_feat = cand_feats[best_idx]
                            else:
                                llmd_hook.reset_step()
                                chunk_tensor = self.policy.predict_action_chunk(batch)
                                chunk_np = self._postprocess_chunk(chunk_tensor)
                                llmd_feat = llmd_hook.pop_feature()

                            action_chunks.append(chunk_np.astype(np.float32, copy=False))
                            replan_steps.append(step_idx)
                            llmd_features.append(llmd_feat)

                            override: np.ndarray | None = None
                            if callbacks is not None and callbacks.on_chunk_predicted is not None:
                                override = callbacks.on_chunk_predicted(step_idx, chunk_np, llmd_feat, raw_obs)

                            # Re-check step-level recovery override in case on_chunk_predicted armed recovery
                            if callbacks is not None and callbacks.get_override_action is not None:
                                armed_action = callbacks.get_override_action(step_idx, raw_obs)
                            else:
                                armed_action = None

                            if armed_action is not None:
                                pending_actions = None
                                pending_cursor = 0
                                action_vec = np.asarray(armed_action, dtype=np.float32)
                            elif override is not None:
                                override_arr = np.asarray(override, dtype=np.float32)
                                if override_arr.ndim != 2 or override_arr.shape[1] != chunk_np.shape[1] or len(override_arr) < 1:
                                    raise ValueError(
                                        f"Override actions must have shape (K, {chunk_np.shape[1]}) with K>=1, got {override_arr.shape}"
                                    )
                                pending_actions = override_arr
                                pending_cursor = 0
                                action_vec = np.asarray(pending_actions[pending_cursor], dtype=np.float32)
                                pending_cursor += 1
                            else:
                                pending_actions = chunk_np[: self.n_action_steps]
                                pending_cursor = 0
                                action_vec = np.asarray(pending_actions[pending_cursor], dtype=np.float32)
                                pending_cursor += 1
                        else:
                            action_vec = np.asarray(pending_actions[pending_cursor], dtype=np.float32)
                            pending_cursor += 1

                    eef_pos, eef_quat, gripper_qpos, joint_pos = _extract_proprio_step(raw_obs)
                    eef_pos_list.append(eef_pos)
                    eef_quat_list.append(eef_quat)
                    gripper_qpos_list.append(gripper_qpos)
                    joint_pos_list.append(joint_pos)
                    executed_actions.append(action_vec.copy())

                    raw_obs, reward_arr, terminated_arr, truncated_arr, info = vec_env.step(action_vec[None, :])
                    if record_video:
                        video_frames.append(_extract_vis_frame(raw_obs))

                    if "final_info" in info:
                        final_info = info["final_info"]
                        ep_success = bool(final_info.get("is_success", [False])[0]) if isinstance(final_info, dict) else False
                    elif "is_success" in info:
                        ep_success = bool(info["is_success"][0])
                    else:
                        ep_success = False

                    # Only stop early on success (or if underlying LIBERO done occurred, ignore horizon truncation
                    # when caller explicitly requested max_steps > libero_env._max_episode_steps)
                    env_done = bool(info.get("done", [False])[0]) if "done" in info else False
                    ep_terminated = ep_success or (env_done if max_steps is None else False)
                    if ep_success and success_step < 0:
                        success = True
                        success_step = step_idx

                    should_stop = False
                    if callbacks is not None and callbacks.on_step_executed is not None:
                        should_stop = bool(
                            callbacks.on_step_executed(
                                step_idx,
                                action_vec,
                                raw_obs,
                                float(reward_arr[0]),
                                ep_terminated,
                                info,
                            )
                        )

                    step_idx += 1
                    if ep_terminated or should_stop:
                        break

            runtime_s = time.perf_counter() - t_start
            chunks_arr = (
                np.stack(action_chunks, axis=0).astype(np.float32)
                if action_chunks
                else np.zeros((0, int(self.policy_cfg.chunk_size), 7), dtype=np.float32)
            )
            llmd_arr = (
                np.stack(llmd_features, axis=0).astype(np.float16)
                if llmd_features
                else np.zeros((0, 1680), dtype=np.float16)
            )
            return EpisodeResult(
                task_id=int(task_id),
                task_name=task_name,
                task_description=task_description,
                init_state_id=int(init_state_id),
                seed=int(ep_seed),
                success=bool(success),
                success_step=int(success_step),
                total_steps=int(step_idx),
                runtime_s=float(runtime_s),
                action_chunks=chunks_arr,
                executed_actions=np.stack(executed_actions, axis=0).astype(np.float32),
                replan_steps=np.asarray(replan_steps, dtype=np.int32),
                eef_pos=np.stack(eef_pos_list, axis=0).astype(np.float32),
                eef_quat=np.stack(eef_quat_list, axis=0).astype(np.float32),
                gripper_qpos=np.stack(gripper_qpos_list, axis=0).astype(np.float32),
                joint_pos=np.stack(joint_pos_list, axis=0).astype(np.float32),
                llmd_features=llmd_arr,
                video_frames=video_frames,
            )
        finally:
            self._active_libero_env = None
            if owns_env:
                vec_env.close()
