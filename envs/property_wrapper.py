import gymnasium as gym


class FlattenConfigWrapper(gym.Wrapper):
    """
    Extracts width, height, and dt from nested configurations and exposes
    them as top-level scalar attributes. (Needed to have unified interface for IDP and CarEnv)
    """

    def __init__(self, env, default_width=64, default_height=64, default_dt=0.01):
        super().__init__(env)

        # 1. Attempt direct extraction via Gymnasium's stack traversal
        width = self._try_get_attr("width")
        height = self._try_get_attr("height")
        dt = self._try_get_attr("dt")

        # 2. Fallback to _config parsing if any scalar is missing
        if None in (width, height, dt):
            config = self._try_get_attr("_config")
            config_dict = self._parse_config(config)

            if width is None:
                events_config = config_dict.get("sensors", {}).get("events", {})
                width = events_config.get("width", default_width)

            if height is None:
                events_config = config_dict.get("sensors", {}).get("events", {})
                height = events_config.get("height", default_height)

            if dt is None:
                dt = config_dict.get("dt", default_dt)

        # 3. Bind as flat, strictly-typed scalar attributes
        self.width = int(width) if width is not None else default_width
        self.height = int(height) if height is not None else default_height
        self.dt = float(dt) if dt is not None else default_dt

    def _try_get_attr(self, attr_name):
        try:
            return self.env.get_wrapper_attr(attr_name)
        except AttributeError:
            return None

    def _parse_config(self, config):
        if isinstance(config, list) and len(config) > 0:
            config = config[0]
        if isinstance(config, dict):
            return config
        return {}
