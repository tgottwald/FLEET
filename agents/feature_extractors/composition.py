from typing import Callable, Optional

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.core.frozen_dict import FrozenDict


class ComposedFeatureExtractor(nn.Module):
    spec: Optional[FrozenDict] = None

    def setup(self):
        """Initialize sub-modules explicitly in setup.
        This ensures the exact same module instances are used for both
        __call__ (inference) and get_aux_loss (training).
        """
        if self.spec is not None:
            # Flax automatically registers modules stored in dictionaries assigned to self
            self.extractors = {
                key: module_ctor()
                for key, module_ctor in self.spec.items()
                if module_ctor is not None
            }
        else:
            self.extractors = {}

    def __call__(self, inp, rng=None, **kwargs):
        inp_dict = FrozenDict(inp)


        if rng is not None:
            keys = sorted(self.extractors.keys())
            rngs = jax.random.split(rng, len(keys))
            rng_map = dict(zip(keys, rngs))
        else:
            rng_map = {k: None for k in self.extractors.keys()}

        x_parts = {}

        # Sort keys to ensure deterministic execution order
        for key in sorted(self.extractors.keys()):
            module = self.extractors[key]

            if key not in inp_dict:
                continue

            obs = inp_dict[key]

            sensor_rng = rng_map.get(key)

            child_kwargs = kwargs.copy()

            # Execute child module with the split RNG
            out = module(obs, rng=sensor_rng, **child_kwargs)

            x_parts[key] = out

        # Deterministic concatenation
        if not x_parts:
            # Handle edge case where input might be empty
            return jnp.zeros((list(inp_dict.values())[0].shape[0], 0)), None

        sorted_keys = sorted(x_parts.keys())
        x = jnp.concatenate([x_parts[k] for k in sorted_keys], axis=-1)

        return x

    def get_aux_loss(self, inp, rng=None, **kwargs):
        """
        Calculates and aggregates auxiliary losses using the pre-initialized instances.
        """
        losses = []

        # Deterministic RNG splitting based on the defined spec
        if rng is not None:
            keys = sorted(self.extractors.keys())
            rngs = jax.random.split(rng, len(keys))
            rng_map = dict(zip(keys, rngs))
        else:
            rng_map = {k: None for k in self.extractors.keys()}

        for key in sorted(self.extractors.keys()):
            module = self.extractors[key]

            # If the sensor data isn't in the input batch, skip it
            if key not in inp:
                continue

            obs = inp[key]
            sensor_rng = rng_map.get(key)

            loss = module.get_aux_loss(obs, rng=sensor_rng, **kwargs)
            losses.append(loss)

        if not losses:
            return 0.0

        return jnp.sum(jnp.stack(losses))


class SingleFeatureExtractor(nn.Module):
    spec: Callable[[], nn.Module]

    @nn.compact
    def __call__(self, inp, **kwargs):
        return self.spec()(inp, **kwargs)
