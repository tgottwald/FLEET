from dataclasses import dataclass, field
from typing import Literal

from .models.basic import DeadEndFEConfig, FlatFEConfig, PassThroughFEConfig
from .models.cnn import (
    DMRCNNFEConfig,
    ImpalaCNNFEConfig,
    NatureCNNFEConfig,
)
from .models.evae import EVAEFEConfig
from .models.sequences import FLEETFEConfig
from .models.sets import DeepSetFEConfig


@dataclass
class OneFEConfig:
    # What kind of FE to use
    kind: Literal[
        "identity",
        "dead_end",
        "flat",
        "deepset",
        "fleet",
        "nature_cnn",
        "impala_cnn",
        "dmr_cnn",
        "evae",
    ] = "identity"

    # Parameter blocks (only one is used depending on `kind`)
    flat: FlatFEConfig = field(default_factory=FlatFEConfig)
    deepset: DeepSetFEConfig = field(default_factory=DeepSetFEConfig)
    fleet: FLEETFEConfig = field(default_factory=FLEETFEConfig)
    nature_cnn: NatureCNNFEConfig = field(default_factory=NatureCNNFEConfig)
    impala_cnn: ImpalaCNNFEConfig = field(default_factory=ImpalaCNNFEConfig)
    dmr_cnn: DMRCNNFEConfig = field(default_factory=DMRCNNFEConfig)
    identity: PassThroughFEConfig = field(default_factory=PassThroughFEConfig)
    dead_end: DeadEndFEConfig = field(default_factory=DeadEndFEConfig)
    evae: EVAEFEConfig = field(default_factory=EVAEFEConfig)


__all__ = [
    "OneFEConfig",
    "PerSensorFEConfig",
    "FeatureExtractorArgs",
    "FlatFEConfig",
    "DeadEndFEConfig",
    "PassThroughFEConfig",
    "NatureCNNFEConfig",
    "DeepSetFEConfig",
    "FLEETFEConfig",
    "ImpalaCNNFEConfig",
    "DMRCNNFEConfig",
    "EVAEFEConfig",
]


@dataclass
class PerSensorFEConfig:
    cones_set: OneFEConfig = field(default_factory=OneFEConfig)
    state: OneFEConfig = field(default_factory=OneFEConfig)
    lidar_points: OneFEConfig = field(default_factory=OneFEConfig)
    rgb: OneFEConfig = field(default_factory=OneFEConfig)
    events: OneFEConfig = field(default_factory=OneFEConfig)
    npc_set: OneFEConfig = field(default_factory=OneFEConfig)


@dataclass
class FeatureExtractorArgs:
    # non-dict obs or fallback
    default: OneFEConfig = field(default_factory=lambda: OneFEConfig(kind="identity"))
    # per-key overrides for dict obs
    per_sensor: PerSensorFEConfig = field(default_factory=PerSensorFEConfig)
