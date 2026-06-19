from __future__ import annotations

from collections.abc import Callable
from typing import Any, SupportsFloat

import numpy as np
import gymnasium as gym
from gymnasium import Env
from gymnasium.core import ActType, ObsType
from gymnasium.vector import VectorEnv, VectorRewardWrapper
from gymnasium.vector.vector_env import ArrayType, VectorEnv, VectorWrapper
from gymnasium.wrappers.utils import RunningMeanStd


class NormalizeReward(VectorWrapper, gym.utils.RecordConstructorArgs):
    def __init__(
        self,
        env: VectorEnv,
        gamma: float = 0.99,
        epsilon: float = 1e-8,
    ):
        """This wrapper will normalize immediate rewards s.t. their exponential moving average has an approximately fixed variance.

        Args:
            env (env): The environment to apply the wrapper
            epsilon (float): A stability parameter
            gamma (float): The discount factor that is used in the exponential moving average.
        """
        gym.utils.RecordConstructorArgs.__init__(self, gamma=gamma, epsilon=epsilon)
        VectorWrapper.__init__(self, env)

        self.return_rms = RunningMeanStd(shape=())
        self.accumulated_reward = np.zeros((self.num_envs,), dtype=np.float32)
        self.gamma = gamma
        self.epsilon = epsilon
        self._update_running_mean = True

    @property
    def update_running_mean(self) -> bool:
        """Property to freeze/continue the running mean calculation of the reward statistics."""
        return self._update_running_mean

    @update_running_mean.setter
    def update_running_mean(self, setting: bool):
        """Sets the property to freeze/continue the running mean calculation of the reward statistics."""
        self._update_running_mean = setting

    def step(
        self, actions: ActType
    ) -> tuple[ObsType, ArrayType, ArrayType, ArrayType, dict[str, Any]]:
        """Steps through the environment, normalizing the reward returned."""
        obs, reward, terminated, truncated, info = super().step(actions)
        self.accumulated_reward = (
            self.accumulated_reward * self.gamma * (1 - terminated) + reward
        )
        return obs, self.normalize(reward), terminated, truncated, info

    def normalize(self, reward: SupportsFloat):
        """Normalizes the rewards with the running mean rewards and their variance."""
        if self._update_running_mean:
            self.return_rms.update(self.accumulated_reward)
        return reward / np.sqrt(self.return_rms.var + self.epsilon)

    def set_attr(self, name: str, value: Any) -> bool:

        if hasattr(self, name):
            setattr(self, name, value)
            return True
        else:
            try:
                return self.env.set_attr(name, value)
            except AttributeError as e:
                raise AttributeError(
                    f"wrapper {self.__class__.__name__} has no attribute {name!r}"
                ) from e
            return False

    def get_attr(self, name: str) -> Any:
        if hasattr(self, name):
            return getattr(self, name)
        else:
            try:
                return self.env.get_attr(name)
            except AttributeError as e:
                raise AttributeError(
                    f"wrapper {self.__class__.__name__} has no attribute {name!r}"
                ) from e


class TransformReward(VectorRewardWrapper):

    def __init__(self, env: VectorEnv, func: Callable[[ArrayType], ArrayType]):
        """Initialize LambdaReward wrapper.

        Args:
            env (Env): The vector environment to wrap
            func: (Callable): The function to apply to reward
        """
        super().__init__(env)

        self.func = func

    def rewards(self, reward: ArrayType) -> ArrayType:
        """Apply function to reward."""
        return self.func(reward)

    def set_attr(self, name: str, value: Any) -> bool:

        if hasattr(self, name):
            setattr(self, name, value)
            return True
        else:
            try:
                return self.env.set_attr(name, value)
            except AttributeError as e:
                raise AttributeError(
                    f"wrapper {self.env.__class__.__name__} has no attribute {name!r}"
                ) from e
            return False

    def get_attr(self, name: str) -> Any:
        if hasattr(self, name):
            return getattr(self, name)
        else:
            try:
                return self.env.get_attr(name)
            except AttributeError as e:
                raise AttributeError(
                    f"wrapper {self.env.__class__.__name__} has no attribute {name!r}"
                ) from e
