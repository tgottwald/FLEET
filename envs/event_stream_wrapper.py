import gymnasium as gym

from utils.event_stream_conversion import make_event_stream_converter


class EventStreamWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        event_stream_key,
        converter_type="stratified_sampling",
        **converter_kwargs,
    ):
        super(EventStreamWrapper, self).__init__(env)
        self.event_stream_key = event_stream_key
        original_obs_space = env.observation_space

        assert isinstance(
            original_obs_space, gym.spaces.Dict
        ), "Original observation space must be a Dict space."
        assert (
            event_stream_key in original_obs_space.spaces
        ), f"Event stream key '{event_stream_key}' not found in observation space."

        self.converter = make_event_stream_converter(converter_type, **converter_kwargs)

        event_obs_space = gym.spaces.Box(
            low=self.converter.output_range[0],
            high=self.converter.output_range[1],
            shape=self.converter.output_shape,
            dtype=self.converter.output_dtype,
        )

        self.observation_space = gym.spaces.Dict(
            {
                **{
                    k: v
                    for k, v in original_obs_space.spaces.items()
                    if k != event_stream_key
                },
                event_stream_key: event_obs_space,
            }
        )

    def _convert_observation(self, orig_obs, **kwargs):
        """Helper to keep observation logic isolated."""
        event_stream = orig_obs[self.event_stream_key]
        converted_obs = self.converter.convert(event_stream, **kwargs)
        return {
            **{k: v for k, v in orig_obs.items() if k != self.event_stream_key},
            self.event_stream_key: converted_obs,
        }

    def _get_env_time(self):
        """Recursively search for the 'time_start' attribute through the wrapper stack."""
        # Recommended for Gymnasium >= 0.29.0
        if hasattr(self, "get_wrapper_attr"):
            return self.get_wrapper_attr("time_start")

        # Fallback for older Gymnasium / Gym versions
        curr_env = self.env
        while True:
            if hasattr(curr_env, "time_start"):
                return curr_env.time_start
            # Stop if we hit the unwrapped base environment
            if not hasattr(curr_env, "env"):
                break
            # Step down one layer in the wrapper stack
            curr_env = curr_env.env

        raise AttributeError(
            "Could not find the 'time_start' attribute in the base environment or any applied wrappers."
        )

    def step(self, action):
        results = self.env.step(action)
        # t_start = self.env.unwrapped.time
        t_start = self._get_env_time()

        obs = results[0]
        info = results[-1]

        new_obs = self._convert_observation(obs, t_start=t_start, rng=self.np_random)

        if hasattr(self.converter, "true_event_count"):
            info["true_event_count"] = self.converter.true_event_count
        if hasattr(self.converter, "sparsity"):
            info["sparsity"] = self.converter.sparsity

        return (new_obs,) + results[1:-1] + (info,)

    def reset(self, **kwargs):
        results = self.env.reset(**kwargs)
        t_start = self._get_env_time()

        if (
            isinstance(results, tuple)
            and len(results) == 2
            and isinstance(results[1], dict)
        ):
            obs, info = results
            new_obs = self._convert_observation(
                obs, t_start=t_start, rng=self.np_random
            )
            if hasattr(self.converter, "true_event_count"):
                info["true_event_count"] = self.converter.true_event_count
            if hasattr(self.converter, "sparsity"):
                info["sparsity"] = self.converter.sparsity
            return new_obs, info
        else:
            # Older Gym API: returns just obs
            obs = results
            return self._convert_observation(obs, t_start=t_start, rng=self.np_random)
