import collections
from typing import Any, Dict, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class TimeStackWrapper(gym.Wrapper):
    """
    Frame-stack selected keys of a dict observation space by adding a time dimension.

    Includes a toggle `stacking_enabled` to turn stacking on/off dynamically.
    """

    def __init__(
        self,
        env: gym.Env,
        num_stack: int,
        stack_keys: Sequence[str],
        start_enabled: bool = True,
    ):
        super().__init__(env)
        assert isinstance(
            env.observation_space, spaces.Dict
        ), "TimeStackWrapper only works with Dict observation spaces."

        self.num_stack = int(num_stack)
        self.stack_keys = list(stack_keys)

        # External toggle
        self.stacking_enabled = start_enabled

        self._frames: Dict[str, collections.deque] = {
            key: collections.deque(maxlen=self.num_stack) for key in self.stack_keys
        }

        original_spaces: Dict[str, spaces.Space] = env.observation_space.spaces
        new_spaces: Dict[str, spaces.Space] = {}

        for key, space in original_spaces.items():
            if key in self.stack_keys:
                assert isinstance(space, spaces.Box)
                assert len(space.shape) == 2  # (L, D)

                l, d = space.shape
                new_shape = (self.num_stack, l, d)

                low = np.stack([space.low] * self.num_stack, axis=0)
                high = np.stack([space.high] * self.num_stack, axis=0)

                new_spaces[key] = spaces.Box(
                    low=low, high=high, shape=new_shape, dtype=space.dtype
                )
            else:
                new_spaces[key] = space

        self.observation_space = spaces.Dict(new_spaces)

    def reset(self, **kwargs) -> tuple[Dict[str, Any], Dict]:
        obs, info = self.env.reset(**kwargs)

        for key in self.stack_keys:
            if key in obs:
                self._frames[key].clear()
                for _ in range(self.num_stack):
                    self._frames[key].append(np.array(obs[key], copy=True))

        return self._get_stacked_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        for key in self.stack_keys:
            if key in obs:
                self._frames[key].append(np.array(obs[key], copy=False))

        return self._get_stacked_obs(obs), reward, terminated, truncated, info

    def _get_stacked_obs(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = dict(obs)

        for key in self.stack_keys:
            if key not in self._frames:
                continue

            if self.stacking_enabled:
                # Normal temporal stacking: (N, L, D)
                out[key] = np.stack(list(self._frames[key]), axis=0)
            else:
                # Stacking disabled: repeat the CURRENT frame N times
                # to maintain shape (N, L, D) for the model
                current_frame = np.array(obs[key], copy=False)
                out[key] = np.stack([current_frame] * self.num_stack, axis=0)

        return out

    def set_stacking(self, enabled: bool):
        """Public method to toggle stacking behavior."""
        self.stacking_enabled = enabled
