import gymnasium as gym
import numpy as np


class ArrayToDictObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, key: str = "events"):
        """
        Wraps a standard numpy array observation into a dictionary.

        Args:
            env: The environment to wrap.
            key: The dictionary key to assign the original observation to.
        """
        super().__init__(env)
        self.key = key

        # Redefine the observation space as a Dict containing the original space
        self.observation_space = gym.spaces.Dict({self.key: self.env.observation_space})

    def observation(self, obs):
        """Transforms the array observation into a dictionary."""
        return {self.key: obs.copy() if hasattr(obs, "copy") else obs}
