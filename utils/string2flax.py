import flax.linen as nn
import jax.numpy as jnp


def string2flax(name: str):
    # Datatypes
    if name == "float32":
        return jnp.float32
    elif name == "float16":
        return jnp.float16
    elif name == "bfloat16":
        return jnp.bfloat16
    # Activations
    elif name == "relu":
        return nn.relu
    elif name == "leaky_relu":
        return nn.leaky_relu
    elif name == "gelu":
        return nn.gelu
    elif name == "swish":
        return nn.swish
    elif name == "sigmoid":
        return nn.sigmoid
    elif name == "tanh":
        return nn.tanh
    elif name == "softplus":
        return nn.softplus
    elif name == "selu":
        return nn.selu
    # Initializers
    elif name == "he_normal":
        return nn.initializers.he_normal()
    elif name == "xavier_uniform":
        return nn.initializers.xavier_uniform()
    elif name == "zeros":
        return nn.initializers.zeros()
    elif name == "ones":
        return nn.initializers.ones()
    elif name == "lecun_normal":
        return nn.initializers.lecun_normal()

    else:
        raise ValueError(f"Unknown name: {name}")
