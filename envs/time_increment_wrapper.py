import gymnasium as gym

# from utils.make_env import get_dt


class TimeIncrementWrapper(gym.Wrapper):
    """
    A wrapper that maintains a `time_start` attribute, incrementing it on each
    step by the `dt` value defined in the underlying environment.
    """

    def __init__(self, env):
        super().__init__(env)
        # Initialize time
        # self._dt = get_dt(self.env)
        self._dt = env.get_wrapper_attr("dt")
        self.time_start = 0.0
        # self.time_start = 0.0
        self.time_start = -self._dt

    def _get_dt(self):
        """Safely extract the 'dt' property from the environment stack."""
        if hasattr(self, "get_wrapper_attr"):
            return self.get_wrapper_attr("dt")

        # Fallback for older Gymnasium / Gym versions
        curr_env = self.env
        while True:
            if hasattr(curr_env, "dt"):
                return curr_env.dt
            if not hasattr(curr_env, "env"):
                break
            curr_env = curr_env.env

        raise AttributeError("Could not find 'dt' in the environment stack.")

    def reset(self, **kwargs):
        """Reset the environment and the time tracker."""
        # self.time_start = 0.0
        self.time_start = (
            -self._dt
        )  # Set to -dt so that after the first step, time_start will be 0.0

        return self.env.reset(**kwargs)

    def step(self, action):
        """Take a step and increment the time."""
        self.time_start += self._dt
        results = self.env.step(action)

        # Retrieve dt and increment time
        # dt = self._get_dt()
        # dt = get_dt(self.env)

        return results
