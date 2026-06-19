import copy

import gymnasium as gym


class InvertedDoublePendulumObsWrapper(gym.ObservationWrapper):
    """Remove every default observation but the joint velocities and forces"""

    def __init__(self, env):
        super(InvertedDoublePendulumObsWrapper, self).__init__(env)

        if isinstance(self.observation_space, gym.spaces.Dict):
            base_space = self.observation_space.spaces["state"]

            modified_state_space = gym.spaces.Box(
                low=base_space.low[5:].copy(),
                high=base_space.high[5:].copy(),
                dtype=base_space.dtype,
            )

            new_spaces = copy.copy(self.observation_space.spaces)
            new_spaces["state"] = modified_state_space
            self.observation_space = gym.spaces.Dict(new_spaces)
        else:
            self.observation_space = gym.spaces.Box(
                low=self.observation_space.low[5:].copy(),
                high=self.observation_space.high[5:].copy(),
                dtype=self.observation_space.dtype,
            )

    def observation(self, observation):
        if isinstance(observation, dict):
            obs_dict = observation.copy()
            obs_dict["state"] = observation["state"][5:].copy()
            return obs_dict

        return observation[5:].copy()


class RewardScalingWrapper(gym.RewardWrapper):
    def __init__(self, env, default_dt=0.05):
        super().__init__(env)
        self.default_dt = default_dt
        if hasattr(self.env.unwrapped, "dt"):
            self.dt = self.env.unwrapped.dt
        else:
            self.dt = 0.01
            print(f"Warning: dt not found. Defaulting to {self.dt}")

    def reward(self, reward):
        # Scale reward: R_scaled = R * (dt/default_dt)
        return reward * self.dt / self.default_dt
