from typing import Any, Callable

import numpy as np

import gymnasium as gym
from gymnasium import Space
from gymnasium.core import ObsType
from gymnasium.logger import warn
from gymnasium.vector.vector_env import (
    AutoresetMode,
    VectorEnv,
    VectorObservationWrapper,
)
from gymnasium.wrappers.utils import RunningMeanStd
from gymnasium.vector.utils import batch_space, concatenate, create_empty_array, iterate


class NormalizeObservation(VectorObservationWrapper, gym.utils.RecordConstructorArgs):
    """This wrapper will normalize dict observations s.t. each coordinate is centered with unit variance. (Based on https://gymnasium.farama.org/_modules/gymnasium/wrappers/vector/stateful_observation/#NormalizeObservation)

    The property `_update_running_mean` allows to freeze/continue the running mean calculation of the observation
    statistics. If `True` (default), the `RunningMeanStd` will get updated every step and reset call.
    If `False`, the calculated statistics are used but not updated anymore; this may be used during evaluation.

    Note:
        The normalization depends on past trajectories and observations will not be normalized correctly if the wrapper was
        newly instantiated or the policy was changed recently.
    """

    def __init__(self, env: VectorEnv, epsilon: float = 1e-8):
        """This wrapper will normalize dict observations s.t. each coordinate is centered with unit variance.

        Args:
            env (Env): The environment to apply the wrapper
            epsilon: A stability parameter that is used when scaling the observations.
        """
        gym.utils.RecordConstructorArgs.__init__(self, epsilon=epsilon)
        VectorObservationWrapper.__init__(self, env)

        if "autoreset_mode" not in self.env.metadata:
            warn(
                f"{self} is missing `autoreset_mode` data. Assuming that the vector environment it follows the `NextStep` autoreset api or autoreset is disabled. Read https://farama.org/Vector-Autoreset-Mode for more details."
            )
        else:
            assert self.env.metadata["autoreset_mode"] in {AutoresetMode.NEXT_STEP}

        self._is_dict = isinstance(self.single_observation_space, gym.spaces.Dict)
        if self._is_dict:
            self.obs_rms = {
                key: RunningMeanStd(
                    shape=space.shape,
                    dtype=space.dtype,
                )
                for key, space in self.single_observation_space.spaces.items()
            }
        else:
            self.obs_rms = RunningMeanStd(
                shape=self.single_observation_space.shape,
                dtype=self.single_observation_space.dtype,
            )
        self.epsilon = epsilon
        self._update_running_mean = True

    @property
    def update_running_mean(self) -> bool:
        """Property to freeze/continue the running mean calculation of the observation statistics."""
        return self._update_running_mean

    @update_running_mean.setter
    def update_running_mean(self, setting: bool):
        """Sets the property to freeze/continue the running mean calculation of the observation statistics."""
        self._update_running_mean = setting

    @property
    def obs_rms(self) -> Any:
        """Property to access the running mean/std calculator(s)."""
        return self._obs_rms

    @obs_rms.setter
    def obs_rms(self, value: Any):
        self._obs_rms = value

    def __setattr__(self, name, value):
        return super().__setattr__(name, value)

    def reset(
        self,
        *,
        seed: int | list[int] | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObsType, dict[str, Any]]:
        """Reset function for `NormalizeObservationWrapper` which is disabled for partial resets."""
        assert (
            options is None
            or "reset_mask" not in options
            or np.all(options["reset_mask"])
        )
        return super().reset(seed=seed, options=options)

    def observations(self, observations: ObsType) -> ObsType:
        """Defines the vector observation normalization function.

        Args:
            observations: A vector observation from the environment

        Returns:
            the normalized observation
        """
        if self._is_dict:
            for key in observations:
                if self._update_running_mean:
                    self.obs_rms[key].update(observations[key])
                observations[key] = (
                    observations[key] - self.obs_rms[key].mean
                ) / np.sqrt(self.obs_rms[key].var + self.epsilon)
            return observations
        else:
            if self._update_running_mean:
                self.obs_rms.update(observations)
            return (observations - self.obs_rms.mean) / np.sqrt(
                self.obs_rms.var + self.epsilon
            )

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


class TransformObservation(VectorObservationWrapper):

    def __init__(
        self,
        env: VectorEnv,
        func: Callable[[ObsType], Any],
        observation_space: Space | None = None,
        single_observation_space: Space | None = None,
    ):
        """Constructor for the transform observation wrapper.

        Args:
            env: The vector environment to wrap
            func: A function that will transform the vector observation. If this transformed observation is outside the observation space of ``env.observation_space`` then provide an ``observation_space``.
            observation_space: The observation spaces of the wrapper. If None, then it is computed from ``single_observation_space``. If ``single_observation_space`` is not provided either, then it is assumed to be the same as ``env.observation_space``.
            single_observation_space: The observation space of the non-vectorized environment. If None, then it is assumed the same as ``env.single_observation_space``.
        """
        super().__init__(env)

        if observation_space is None:
            if single_observation_space is not None:
                self.single_observation_space = single_observation_space
                self.observation_space = batch_space(
                    single_observation_space, self.num_envs
                )
        else:
            self.observation_space = observation_space
            if single_observation_space is not None:
                self._single_observation_space = single_observation_space
            # TODO: We could compute single_observation_space from the observation_space if only the latter is provided and avoid the warning below.
        if self.observation_space != batch_space(
            self.single_observation_space, self.num_envs
        ):
            warn(
                f"For {env}, the observation space and the batched single observation space don't match as expected, observation_space={env.observation_space}, batched single_observation_space={batch_space(self.single_observation_space, self.num_envs)}"
            )

        self.func = func

    def observations(self, observations: ObsType) -> ObsType:
        """Apply function to the vector observation."""
        return self.func(observations)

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
        """Gets an attribute from the wrapper and lower environments if `name` doesn't exist in this object.

        Args:
            name: The variable name to get

        Returns:
            The variable with name in wrapper or lower environments
        """
        if hasattr(self, name):
            return getattr(self, name)
        else:
            try:
                return self.env.get_attr(name)
            except AttributeError as e:
                raise AttributeError(
                    f"wrapper {self.env.__class__.__name__} has no attribute {name!r}"
                ) from e
