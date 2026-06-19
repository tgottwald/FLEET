from copy import deepcopy
from typing import Callable

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState

from utils.event_stream_conversion import event_repr_to_image
from utils.make_env import get_width_height_delta

CAPTURE_ENV_ID = 0


@jax.jit
def compute_saliency_map(agent_state, obs, done=None, rng=None):
    """
    Computes the absolute gradient of the Value output w.r.t. the input observation.
    High gradient = this pixel strongly influences the agent's value estimation.
    """

    def cast_to_float(x):
        return x.astype(jnp.float32) if x.dtype != jnp.float32 else x

    obs = jax.tree_util.tree_map(cast_to_float, obs)

    def value_fn_wrt_input(obs_input):
        variables = {"params": agent_state.params}
        if hasattr(agent_state, "extra_variables"):
            variables.update(agent_state.extra_variables)

        _, value = agent_state.apply_fn(variables, obs_input, key=rng)
        return jnp.sum(value)

    grads = jax.grad(value_fn_wrt_input)(obs)

    saliency = jnp.abs(grads["events"])

    saliency = saliency.squeeze(axis=0)
    saliency = saliency.sum(
        axis=-1, keepdims=True
    )

    return saliency


def get_combined_saliency_and_frame(
    agent_state, obs, height, width, done=None, rng=None
):
    """
    Combines the saliency map with the original frame for better visualization.
    """
    saliency_map = compute_saliency_map(agent_state, obs, done, rng)
    saliency_norm = (saliency_map - saliency_map.min()) / (
        saliency_map.max() - saliency_map.min() + 1e-8
    )
    saliency_norm = (saliency_norm * 255.0).astype(np.uint8)

    if saliency_norm.shape[0] != height or saliency_norm.shape[1] != width:
        events = obs["events"].squeeze(axis=0)  # Remove batch dim
        valid_events = events[events[..., 0] >= 0.0]
        if valid_events.shape[0] == 0:
            saliency_norm = np.zeros((height, width, 1), dtype=np.uint8)
        else:
            x = valid_events[..., 1].astype(np.int32)
            y = valid_events[..., 2].astype(np.int32)
            saliency_resized = np.zeros((height, width), dtype=np.uint8)
            np.add.at(
                saliency_resized,
                (y, x),
                saliency_norm[events[..., 0] >= 0.0].squeeze(-1),
            )
            saliency_norm = saliency_resized[..., None]

    event_img = event_repr_to_image(
        obs["events"][0],
        height,
        width,
    )  # H,W, 2

    combined = np.concatenate([event_img, saliency_norm], axis=-1)  # H,W,3
    combined = np.clip(combined, 0, 255).astype(np.uint8)

    return combined


def event_to_frame(obs, height, width):
    event_img = event_repr_to_image(
        obs["events"][0],
        height,
        width,
    )  # H,W, 2

    combined = np.concatenate(
        [event_img, np.zeros((height, width, 1))], axis=-1
    )  # H,W,3
    combined = np.clip(combined, 0, 255).astype(np.uint8)
    return combined


def evaluate_episode(
    eval_env: gym.vector.SyncVectorEnv,
    eval_episodes: int,
    agent_state: TrainState,  # PPOTrainState,
    get_action_fn: Callable[
        [jax.random.PRNGKey, TrainState, TrainState, jnp.ndarray], jnp.ndarray
    ],
    is_idp: bool = False,
    is_event_obs: bool = True,
    capture_video: bool = True,
    capture_raw_events: bool = False,
    capture_camera: bool = False,
    capture_event_camera: bool = False,
    capture_attn_weights: bool = False,
    save_latent_info: bool = False,
    save_path: str = None,
):

    episodic_returns = []
    episode_lengths = []
    bitmaps = []
    camera_bitmaps = []
    event_camera_bitmaps = []
    saliency_maps = []
    raw_event_storage = []
    ep_attn_weights = []
    capture_saliency = False
    ep_events = []
    ep_sparsity = []

    if is_idp:
        ep_pendulum_tip_mean_velocity = []
        ep_pendulum_tip_max_velocity = []
        ep_pendulum_tip_min_velocity = []

    if is_event_obs:
        max_event_width, max_event_height, _ = get_width_height_delta(eval_env)

        capture_saliency = True

    for i in range(eval_episodes):
        obs, _ = eval_env.reset(seed=i)
        key = jax.random.PRNGKey(i)

        done = False
        episodic_return = 0
        episode_length = 0
        num_events = []
        sparsity = []

        while not done:

            if (capture_raw_events) and i == CAPTURE_ENV_ID and "events" in obs:
                # Deepcopy or convert to numpy to ensure we don't store JAX tracers
                raw_event = np.array(obs["events"])
                raw_event_storage.append(raw_event)

            if (
                capture_video
                and i == CAPTURE_ENV_ID
                and capture_camera
                and "rgb" in obs
            ):
                camera_bitmaps.append(obs["rgb"])

            if (
                capture_video
                and i == CAPTURE_ENV_ID
                and capture_event_camera
                and "events" in obs
            ):
                event_camera_bitmaps.append(
                    event_to_frame(obs, max_event_height, max_event_width)
                )

            if (
                capture_video
                and i == CAPTURE_ENV_ID
                and capture_saliency
                and "events" in obs
            ):
                combined = get_combined_saliency_and_frame(
                    agent_state, obs, max_event_height, max_event_width, rng=key
                )
                saliency_maps.append(combined)

            get_action_output = get_action_fn(key, agent_state, obs)

            if len(get_action_output) == 2:
                action, key = get_action_output
            elif len(get_action_output) == 3:
                action, key, attn_weights = get_action_output
            else:
                raise ValueError

            action = np.array(action)
            action = np.clip(
                action, eval_env.action_space.low, eval_env.action_space.high
            )
            next_obs, reward, terminated, truncated, info = eval_env.step(action)

            if is_idp:
                tip_velocity = np.linalg.norm(next_obs["state"][-2:])
                ep_pendulum_tip_mean_velocity.append(tip_velocity)
                ep_pendulum_tip_max_velocity.append(tip_velocity)
                ep_pendulum_tip_min_velocity.append(tip_velocity)

            if "sparsity" in info:
                sparsity.append(info["sparsity"])
            if "true_event_count" in info:
                num_events.append(info["true_event_count"])

            if i == CAPTURE_ENV_ID and capture_video:
                # Ugly workaround to get the video, otherwise not implemented error
                # frame = eval_env.envs[0].render()
                frame = eval_env.render()[0]

                bitmaps.append(frame)

            if i == CAPTURE_ENV_ID and capture_attn_weights:
                ep_attn_weights.append(attn_weights)

            done = terminated or truncated
            episodic_return += reward
            episode_length += 1

            if done:
                print(
                    f"eval_episode={i}, episodic_return={episodic_return}, episode_length={episode_length}"
                )
                episodic_returns.append(episodic_return)
                episode_lengths.append(episode_length)

                if len(num_events) > 0:
                    mean_events = np.sum(num_events) / episode_length
                    std_events = np.std(num_events)
                    max_events = np.max(num_events)
                    min_events = np.min(num_events)
                    print(
                        f"  Events: mean={mean_events}, std={std_events}, max={max_events}, min={min_events}"
                    )
                    ep_events.append((mean_events, std_events, max_events, min_events))
                if len(sparsity) > 0:
                    mean_sparsity = np.sum(sparsity) / episode_length
                    std_sparsity = np.std(sparsity)
                    max_sparsity = np.max(sparsity)
                    min_sparsity = np.min(sparsity)
                    print(
                        f"  Sparsity: mean={mean_sparsity}, std={std_sparsity}, max={max_sparsity}, min={min_sparsity}"
                    )
                    ep_sparsity.append(
                        (mean_sparsity, std_sparsity, max_sparsity, min_sparsity)
                    )

                if is_idp:
                    mean_tip_velocity = np.mean(ep_pendulum_tip_mean_velocity)
                    max_tip_velocity = np.max(ep_pendulum_tip_max_velocity)
                    min_tip_velocity = np.min(ep_pendulum_tip_min_velocity)
                    print(
                        f"  Pendulum Tip Velocity: mean={mean_tip_velocity}, max={max_tip_velocity}, min={min_tip_velocity}"
                    )


                if (
                    i == CAPTURE_ENV_ID
                    and capture_raw_events
                    and capture_attn_weights
                    and save_latent_info
                ):
                    np.savez_compressed(
                        "eval/cached_data/eval_raw_events.npz",
                        events=np.array(raw_event_storage),
                    )
                    print("Saved raw event observations to eval_raw_events.npz")
                    np.savez_compressed(
                        "eval/cached_data/eval_attn_weights.npz",
                        attn_weights=np.array(ep_attn_weights),
                    )
                    print("Saved attn_weights to eval_attn_weights.npz")
                break

            obs = next_obs

    if len(ep_events) > 0:
        ep_mean_events = np.mean([x[0] for x in ep_events])
        ep_std_events = np.mean([x[1] for x in ep_events])
        ep_max_events = np.max([x[2] for x in ep_events])
        ep_min_events = np.min([x[3] for x in ep_events])
        print(
            f"Overall Events across episodes: mean={ep_mean_events}, std={ep_std_events}, max={ep_max_events}, min={ep_min_events}"
        )
    if len(ep_sparsity) > 0:
        ep_mean_sparsity = np.mean([x[0] for x in ep_sparsity])
        ep_std_sparsity = np.mean([x[1] for x in ep_sparsity])
        ep_max_sparsity = np.max([x[2] for x in ep_sparsity])
        ep_min_sparsity = np.min([x[3] for x in ep_sparsity])
        print(
            f"Overall Sparsity across episodes: mean={ep_mean_sparsity}, std={ep_std_sparsity}, max={ep_max_sparsity}, min={ep_min_sparsity}"
        )

    videos = {}
    if capture_video:
        stacked_video = np.stack(bitmaps)
        del bitmaps

        bitmaps = np.transpose(stacked_video, (0, 3, 1, 2))

        videos["video"] = bitmaps

        if len(camera_bitmaps) > 0:
            stacked_camera = np.stack(camera_bitmaps)
            del camera_bitmaps
            camera_bitmaps = np.transpose(stacked_camera.squeeze(1), (0, 3, 1, 2))
            videos["camera"] = camera_bitmaps

        if len(event_camera_bitmaps) > 0:
            stacked_event_camera = np.stack(event_camera_bitmaps)
            del event_camera_bitmaps
            event_camera_bitmaps = np.transpose(stacked_event_camera, (0, 3, 1, 2))
            videos["event_camera"] = event_camera_bitmaps

        if capture_saliency and len(saliency_maps) > 0:
            stacked_saliency = np.stack(saliency_maps)
            del saliency_maps
            saliency_maps = np.transpose(stacked_saliency, (0, 3, 1, 2))
            videos["saliency_maps"] = saliency_maps

    metrics = {
        "episodic_returns": episodic_returns,
        "episode_lengths": episode_lengths,
    }

    if len(ep_events) > 0:
        metrics["event_stats"] = (
            ep_mean_events,
            ep_std_events,
            ep_max_events,
            ep_min_events,
        )
    if len(ep_sparsity) > 0:
        metrics["sparsity_stats"] = (
            ep_mean_sparsity,
            ep_std_sparsity,
            ep_max_sparsity,
            ep_min_sparsity,
        )

    if len(raw_event_storage) > 0:
        videos["raw_events"] = raw_event_storage

    if len(ep_attn_weights) > 0:
        videos["attn_weights"] = attn_weights

    return (
        metrics,
        videos,
    )
