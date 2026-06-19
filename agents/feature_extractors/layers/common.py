from typing import Any

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp

class FourierFeatureNetwork(nn.Module):
    features: int
    b_scale: float = 1.0
    dtype: Any = jnp.float32

    @staticmethod
    def bias_init(key, shape, dtype) -> jax.Array:
        dtype = jax.dtypes.canonicalize_dtype(dtype)
        return jax.random.uniform(key, shape, dtype, -1.0, 1.0)

    @nn.compact
    def __call__(self, x):
        kernel_init = flax.linen.initializers.normal(stddev=self.b_scale / x.shape[-1])
        return jnp.sin(
            nn.Dense(
                features=self.features,
                kernel_init=kernel_init,
                bias_init=self.bias_init,
                dtype=self.dtype,
            )(x)
            * jnp.pi
        )
