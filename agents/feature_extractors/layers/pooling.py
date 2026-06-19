import jax.numpy as jnp
from flax import linen as nn

class GlobalAveragePooling(nn.Module):

    @nn.compact
    def __call__(self, x, mask=None, axis=-2):
        if mask is None:
            return jnp.mean(x, axis=axis)
        else:
            # Expand mask to broadcast against the hidden dimension
            # mask: (Batch, Seq_Len) -> (Batch, Seq_Len, 1)
            mask_expanded = jnp.expand_dims(mask, axis=-1)

            sum_features = jnp.sum(x * mask_expanded, axis=axis)
            valid_counts = jnp.sum(mask_expanded, axis=axis)

            # Prevent division by zero
            valid_counts = jnp.maximum(valid_counts, 1.0)

            return sum_features / valid_counts

