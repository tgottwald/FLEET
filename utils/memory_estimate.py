import jax
from typing import Dict, Any


def estimate_memory_usage(params: Dict[str, Any], heading: str = "Parameter") -> int:
    total_bytes = 0
    total_params = 0
    print(f"------------ {heading} Memory Estimate: ------------")
    for k, v in params.items():
        module_bytes = sum(
            [
                param.size * param.dtype.itemsize
                for param in jax.tree_util.tree_leaves(v)
            ]
        )
        module_params = sum([param.size for param in jax.tree_util.tree_leaves(v)])
        print(
            f"Module: {k}, Memory Usage: {module_bytes / 1e9:.2f} GB, Parameters: {module_params / 1e6:.2f} Million"
        )
        total_bytes += module_bytes
        total_params += module_params
    print(f"Total Parameters: {total_params / 1e6:.2f} Million")
    print(f"Total Memory Usage: {total_bytes / 1e9:.2f} GB")
    return total_bytes
