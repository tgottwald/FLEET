import os
import sys

import EventCarEnv
import gymnasium as gym
import numpy as np

from envs.dict_obs_wrapper import ArrayToDictObservationWrapper
from envs.idp_wrapper import InvertedDoublePendulumObsWrapper, RewardScalingWrapper

MUJOCO_RENDER_WIDTH = 128
MUJOCO_RENDER_HEIGHT = 128

ENV_TO_MAX_EPISODE_STEPS = {
    "HalfCheetah-v5": 1000,
}


def _safe_extract_attr(env, attr_name):
    """
    Safely extract an attribute from standard, wrapped, or vectorized environments.
    """
    # 1. Vectorized Env resolution (Gymnasium / SB3 SyncVectorEnv)
    if hasattr(env, "get_attr"):
        try:
            return env.get_attr(attr_name)[0]
        except (AttributeError, IndexError):
            pass

    # 2. Modern Gymnasium wrapper resolution
    if hasattr(env, "get_wrapper_attr"):
        try:
            return env.get_wrapper_attr(attr_name)
        except AttributeError:
            pass

    # 3. Manual fallback traversal for non-compliant wrappers (e.g., TransformReward)
    curr_env = env
    while curr_env is not None:
        if hasattr(curr_env, attr_name):
            return getattr(curr_env, attr_name)

        # Step down the stack
        if hasattr(curr_env, "env"):
            curr_env = curr_env.env
        elif hasattr(curr_env, "envs") and len(curr_env.envs) > 0:
            curr_env = curr_env.envs[0]
        else:
            break

    return None


def get_width_height_delta(env):
    width = _safe_extract_attr(env, "width")
    height = _safe_extract_attr(env, "height")
    dt = _safe_extract_attr(env, "dt")
    return width, height, dt


def get_step_limit(env_id):
    if "InvertedDoublePendulum" in env_id:
        return 5000  # @dt=0.01

    if env_id.startswith("EventCarEnv") and "Racing" in env_id:
        if env_id.endswith("-VeryVeryLong-v1"):
            return 4801  # dt=0.0125 -> 80fps
        elif env_id.endswith("-VeryLong-v1"):
            return 2401  # dt=0.025 -> 40fps
        elif env_id.endswith("-Long-v1"):
            return 1201  # dt=0.05 -> 20fps
        else:
            return 601  # dt=0.1 -> 10fps
    if env_id.startswith("EventCarEnv") and "Parking" in env_id:
        if env_id.endswith("-VeryVeryLong-v1"):
            return 1201  # dt=0.0125 -> 80fps
        elif env_id.endswith("-VeryLong-v1"):
            return 601  # dt=0.025 -> 40fps
        elif env_id.endswith("-Long-v1"):
            return 301  # dt=0.05 -> 20fps
        else:
            return 151  # dt=0.1 -> 10fps
    return ENV_TO_MAX_EPISODE_STEPS.get(env_id, 601)


def modify_gamma(env_id, gamma, step_limit=None):
    if "EventCarEnv" not in env_id and "InvertedDoublePendulum" not in env_id:
        return gamma
    if "EventCarEnv" in env_id and not env_id.startswith("EventCarEnv"):
        raise ValueError(
            "For EventCarEnv environments, please use env_id starting with 'EventCarEnv-', e.g. 'EventCarEnv-Racing-v1'."
        )
    # Modify gamma based on step limit to ensure consistent discounting across environments
    step_limit = step_limit or get_step_limit(env_id)
    if "EventCarEnv" in env_id:
        DEFAULT_STEP_LIMIT = 601
    elif "InvertedDoublePendulum" in env_id:
        DEFAULT_STEP_LIMIT = 1000
    gamma_factor = np.power(gamma, DEFAULT_STEP_LIMIT / step_limit) / gamma
    return min(gamma * gamma_factor, 0.999999999)


def parse_env_tags(env_id: str) -> tuple[str, dict]:
    """Extracts environment modifiers from the env_id string."""
    modifiers = {
        "simulate_event_camera": False,
        "simulate_rgb_camera": False,
        "native_events": False,
    }

    base_id = env_id

    if "EC-" in base_id:
        modifiers["simulate_event_camera"] = True
        base_id = base_id.replace("EC-", "")

    if "RGB-" in base_id:
        modifiers["simulate_rgb_camera"] = True
        base_id = base_id.replace("RGB-", "")

    if "EventCarEnv" in base_id and "Event-" in base_id:
        modifiers["native_events"] = True

    return base_id, modifiers


def make_env(
    env_id,
    seed,
    max_episode_steps=None,
    eval_mode=False,
    wrapper_kwargs={},
    converter_kwargs={},
):
    mujoco_dt = wrapper_kwargs.get("mujoco_dt", None)
    mujoco_render_width = wrapper_kwargs.get("mujoco_render_width", MUJOCO_RENDER_WIDTH)
    mujoco_render_height = wrapper_kwargs.get(
        "mujoco_render_height", MUJOCO_RENDER_HEIGHT
    )
    evae = wrapper_kwargs.get("evae", False)

    base_id, mods = parse_env_tags(env_id)
    _max_episode_steps = max_episode_steps or get_step_limit(base_id)

    def thunk():
        env_kwargs = {}

        if "InvertedDoublePendulum" in base_id:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            env_kwargs.update(
                {
                    "width": mujoco_render_width,
                    "height": mujoco_render_height,
                    "frame_skip": 1,
                    "xml_file": os.path.join(
                        base_dir, "envs", "cfg", "inverted_double_pendulum.xml"
                    ),
                }
            )
            print(
                f"Creating IDP with resolution ({mujoco_render_width}x{mujoco_render_height})"
            )

        render_mode = (
            "rgb_array"
            if (
                eval_mode
                or mods["simulate_event_camera"]
                or mods["simulate_rgb_camera"]
            )
            else None
        )

        env = gym.make(
            base_id,
            max_episode_steps=_max_episode_steps,
            render_mode=render_mode,
            **env_kwargs,
        )

        from envs.property_wrapper import FlattenConfigWrapper

        env = FlattenConfigWrapper(
            env,
            default_width=mujoco_render_width,
            default_height=mujoco_render_height,
            default_dt=mujoco_dt,
        )

        if "InvertedDoublePendulum" in base_id and mujoco_dt is not None:
            env.unwrapped.model.opt.timestep = mujoco_dt

        # Force dict observations
        if not isinstance(env.observation_space, gym.spaces.Dict):
            env = ArrayToDictObservationWrapper(env, key="state")

        if "InvertedDoublePendulum" in base_id and (
            mods["simulate_rgb_camera"] or mods["simulate_event_camera"]
        ):
            env = InvertedDoublePendulumObsWrapper(env)

        if "InvertedDoublePendulum" in base_id:
            env = RewardScalingWrapper(env)

        if mods["simulate_rgb_camera"] or mods["simulate_event_camera"]:
            env = gym.wrappers.AddRenderObservation(
                env, render_only=False, render_key="rgb", obs_key="state"
            )

        if mods["simulate_event_camera"]:
            from envs.event_camera_wrapper import EventCameraWrapper
            from envs.event_stream_wrapper import EventStreamWrapper
            from envs.time_increment_wrapper import TimeIncrementWrapper

            env = EventCameraWrapper(
                env,
                source_key="rgb",
                event_key="events",
                dt=env.get_wrapper_attr("dt"),
                max_events_buffer_size=10000,
            )
            env = TimeIncrementWrapper(env)

            # Drop RGB if only Event Camera is requested
            if not mods["simulate_rgb_camera"]:
                keys_to_keep = [
                    k for k in env.observation_space.spaces.keys() if k != "rgb"
                ]
                env = gym.wrappers.FilterObservation(env, filter_keys=keys_to_keep)

        if mods["simulate_event_camera"] or mods["native_events"]:
            from envs.event_stream_wrapper import EventStreamWrapper

            if "EventCarEnv" in base_id:
                converter_kwargs["height"] = env.unwrapped._config["sensors"]["events"][
                    "height"
                ]
                converter_kwargs["width"] = env.unwrapped._config["sensors"]["events"][
                    "width"
                ]
            else:
                converter_kwargs["height"] = mujoco_render_height
                converter_kwargs["width"] = mujoco_render_width

            env = EventStreamWrapper(env, event_stream_key="events", **converter_kwargs)

        if evae:
            from envs.stacking_wrappers import TimeStackWrapper

            print(
                "E-VAE enabled: Using TimeStackWrapper for 'events' with num_stack=3."
            )
            env = TimeStackWrapper(
                env, num_stack=3, stack_keys=["events"], start_enabled=True
            )

        env = gym.wrappers.RecordEpisodeStatistics(env)
        env.action_space.seed(seed)

        return env

    return thunk
