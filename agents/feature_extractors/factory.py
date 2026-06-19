from typing import Mapping

import flax

from .composition import ComposedFeatureExtractor, SingleFeatureExtractor
from .configs import FeatureExtractorArgs, OneFEConfig


def build_single_fe(cfg: OneFEConfig):
    match cfg.kind:
        case "identity":
            return cfg.identity.build_ctor()
        case "dead_end":
            return cfg.dead_end.build_ctor()
        case "flat":
            return cfg.flat.build_ctor()
        case "deepset":
            return cfg.deepset.build_ctor()
        case "fleet":
            return cfg.fleet.build_ctor()
        case "nature_cnn":
            return cfg.nature_cnn.build_ctor()
        case "impala_cnn":
            return cfg.impala_cnn.build_ctor()
        case "dmr_cnn":
            return cfg.dmr_cnn.build_ctor()
        case "evae":
            return cfg.evae.build_ctor()
        case _:
            raise ValueError(f"Unknown FE kind: {cfg.kind}")


def make_fe(fe_args: FeatureExtractorArgs, example_obs):
    # Non-dict obs: just one FE
    if not isinstance(example_obs, Mapping):
        return SingleFeatureExtractor(spec=build_single_fe(fe_args.default))

    # Dict obs: per-sensor FEs
    spec = {}
    per_sensor_cfgs = fe_args.per_sensor

    for key in example_obs.keys():
        # Assumes obs keys match field names in PerSensorFEConfig
        # e.g. "state", "cones_set"
        if hasattr(per_sensor_cfgs, key):
            cfg = getattr(per_sensor_cfgs, key)
        else:
            cfg = fe_args.default  # fallback

        spec[key] = build_single_fe(cfg)  # cfg.kind works here

    return ComposedFeatureExtractor(spec=flax.core.freeze(spec))
