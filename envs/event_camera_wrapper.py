import cv2 as cv
import gymnasium as gym
import numba
import numpy as np


@numba.jit(fastmath=True)
def generate_events_jit(
    curr_log_img,
    log_state,
    timestamp_state,
    t_start,
    dt,
    thresh_on,
    thresh_off,
    refractory_period,
    out_buffer,
    max_events_buffer,
):
    h, w = curr_log_img.shape
    event_idx = 0

    for y in range(h):
        for x in range(w):
            current_val = curr_log_img[y, x]
            prev_val = log_state[y, x]
            delta = current_val - prev_val

            if delta >= thresh_on:
                polarity = 1.0
                threshold = thresh_on
                n_events = int(delta / threshold)
            elif delta <= -thresh_off:
                polarity = -1.0
                threshold = thresh_off
                n_events = int(-delta / threshold)
            else:
                continue

            if n_events > 0:
                change_amount = n_events * threshold * polarity
                log_state[y, x] += change_amount

                if event_idx + n_events >= max_events_buffer:
                    n_events = max_events_buffer - event_idx

                dt_scale = dt / delta

                for k in range(1, n_events + 1):
                    contrast_cumulative = k * threshold * polarity
                    alpha = contrast_cumulative * dt_scale
                    t_proposed = t_start + alpha
                    t_last = timestamp_state[y, x]

                    if t_proposed < t_last + refractory_period:
                        t_actual = t_last + refractory_period
                        if t_actual > t_start + dt:
                            t_actual = t_start + dt
                    else:
                        t_actual = t_proposed

                    timestamp_state[y, x] = t_actual

                    out_buffer[event_idx, 0] = t_actual
                    out_buffer[event_idx, 1] = float(x)
                    out_buffer[event_idx, 2] = float(y)
                    out_buffer[event_idx, 3] = polarity
                    event_idx += 1

    return event_idx


class EventCameraWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        source_key: str = "rgb",
        event_key: str = "events",
        dt: float = 0.05,
        c_on_mean: float = 0.55,
        c_on_std: float = 0.021,
        c_off_mean: float = 0.41,
        c_off_std: float = 0.021,
        refractory_period_us: int = 100,
        max_events_buffer_size: int = 10000,
        sort_events_by_time: bool = True,
    ):
        super().__init__(env)

        self.source_key = source_key
        self.event_key = event_key
        self.dt = dt
        self.eps = 1e-6

        self.c_on_mean = c_on_mean
        self.c_on_std = c_on_std
        self.c_off_mean = c_off_mean
        self.c_off_std = c_off_std

        self.refractory_period = refractory_period_us * 1e-6
        self.max_events_buffer_size = max_events_buffer_size
        self.sort_events_by_time = sort_events_by_time

        self.event_buffer = np.zeros((max_events_buffer_size, 4), dtype=np.float32)
        self._log_lut = np.log(np.arange(256, dtype=np.float32) + self.eps)

        self._initialized = False
        self.current_time = 0.0

        # Adjust the observation space to reflect the event stream structure
        assert isinstance(
            self.env.observation_space, gym.spaces.Dict
        ), "Observation space must be a Dict."
        obs_space = dict(self.env.observation_space.spaces)

        # Ensure the source key actually exists in the incoming observation space
        if self.source_key not in obs_space:
            raise ValueError(
                f"Source key '{self.source_key}' not found in observation space."
            )

        obs_space[self.event_key] = gym.spaces.Box(
            low=-1.0,
            high=np.inf,
            shape=(self.max_events_buffer_size, 4),
            dtype=np.float32,
        )

        # Note: If source_key == event_key, the image space is gracefully overwritten by the Box above
        self.observation_space = gym.spaces.Dict(obs_space)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)

        new_obs = {k: v.copy() if hasattr(v, "copy") else v for k, v in obs.items()}

        self._initialized = False
        self.current_time = 0.0

        # Dynamically initialize state arrays based on the incoming image resolution
        rgb_img = new_obs[self.source_key]  # <-- READ FROM SOURCE KEY
        h, w = rgb_img.shape[:2]
        self.timestamp_state = np.zeros((h, w), dtype=np.float32)
        self.log_intensity_state = np.zeros((h, w), dtype=np.float32)

        new_obs, num_events = self._process_events(new_obs)
        # NOTE: The event obs shape will be (max_events_buffer_size, 4) regardless of how many events were actually generated during reset
        new_obs[self.event_key] = np.empty((0, 4), dtype=np.float32)
        num_events = 0
        info["num_events"] = num_events

        return new_obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        new_obs = {k: v.copy() if hasattr(v, "copy") else v for k, v in obs.items()}
        new_obs, num_events = self._process_events(new_obs)
        self.current_time += self.dt

        # Expose the true event count in the info dict so downstream buffers know where to slice
        info["true_event_count"] = num_events

        return new_obs, reward, terminated, truncated, info

    def _process_events(self, obs):
        rgb_img = obs[self.source_key]
        gray = cv.cvtColor(rgb_img, cv.COLOR_RGB2GRAY)
        curr_log_img = self._log_lut[gray]

        # Zero out the event buffer for the new step
        self.event_buffer.fill(0.0)

        if not self._initialized:
            self.log_intensity_state[:] = curr_log_img
            self.timestamp_state[:] = self.current_time
            self._initialized = True
            obs[self.event_key] = self.event_buffer.copy()
            return obs, 0

        # Sample noise globally per frame
        thresh_on = self.np_random.normal(self.c_on_mean, self.c_on_std)
        thresh_off = self.np_random.normal(self.c_off_mean, self.c_off_std)
        thresh_on = max(thresh_on, 1e-3)
        thresh_off = max(thresh_off, 1e-3)

        num_events = generate_events_jit(
            curr_log_img=curr_log_img,
            log_state=self.log_intensity_state,
            timestamp_state=self.timestamp_state,
            t_start=self.current_time,
            dt=self.dt,
            thresh_on=thresh_on,
            thresh_off=thresh_off,
            refractory_period=self.refractory_period,
            out_buffer=self.event_buffer,
            max_events_buffer=self.max_events_buffer_size,
        )

        if num_events == 0:
            obs[self.event_key] = np.empty((0, 4), dtype=np.float32)
            return obs, num_events

        valid_events = self.event_buffer[:num_events]

        if self.sort_events_by_time:
            idx = np.argsort(valid_events[:, 0])
            obs[self.event_key] = valid_events[idx]
            return obs, num_events

        obs[self.event_key] = self.event_buffer[:num_events].copy()

        return obs, num_events
