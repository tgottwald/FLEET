import argparse
import os
import time

# Run all benchmarks (Defaults to GPU if available)
# python unified_profiler.py

# Run only VRAM and Abstract FLOPs (Forces CPU backend to prevent GPU OOMs)
# python unified_profiler.py --vram --flops

# Run only Latency (Requires GPU)
# python unified_profiler.py --latency

# 1. Parse arguments BEFORE importing JAX to set up the backend correctly
parser = argparse.ArgumentParser(description="Profile JAX/Flax feature extractors.")
parser.add_argument("--flops", action="store_true", help="Profile abstract XLA FLOPs")
parser.add_argument(
    "--latency", action="store_true", help="Profile GPU latency and concrete FLOPs"
)
parser.add_argument("--vram", action="store_true", help="Profile backprop VRAM usage")
args = parser.parse_args()

# Default to running all if no specific flags are provided
run_all = not (args.flops or args.latency or args.vram)
if run_all:
    args.flops = args.latency = args.vram = True

# Disable autotuning
os.environ["XLA_FLAGS"] = (
    os.environ.get("XLA_FLAGS", "")
    + " --xla_gpu_autotune_level=0 --xla_gpu_strict_conv_algorithm_picker=false"
)

# Force CPU if we don't need empirical latency to avoid GPU OOMs on massive graphs
if not args.latency:
    os.environ["JAX_PLATFORMS"] = "cpu"

# 2. Import JAX after environment variables are set
import jax
import jax.numpy as jnp

from agents.feature_extractors.models.cnn import DMRCNN, NatureCNN
from agents.feature_extractors.models.sequences import FLEET


def get_xla_flops(model, input_shape):
    """Extracts theoretical FLOPs using abstract shapes."""
    rng = jax.random.PRNGKey(0)
    abstract_input = jax.ShapeDtypeStruct(input_shape, jnp.float32)

    try:
        abstract_variables = jax.eval_shape(model.init, rng, abstract_input)
        apply_jit = jax.jit(model.apply)
        lowered = apply_jit.lower(abstract_variables, abstract_input)
        cost = lowered.compile().cost_analysis()
        return cost.get("flops", 0.0) if cost else 0.0
    except Exception as e:
        print(f"FLOPs analysis failed for {input_shape}: {e}")
        return 0.0


def get_flops_and_time(model, input_shape, num_runs=10):
    """Extracts concrete XLA FLOPs and benchmarks GPU inference latency."""
    rng = jax.random.PRNGKey(0)
    dummy_input = jnp.zeros(input_shape, dtype=jnp.float32)

    try:
        variables = model.init(rng, dummy_input)
        apply_jit = jax.jit(model.apply)

        lowered = apply_jit.lower(variables, dummy_input)
        compiled = lowered.compile()
        cost = compiled.cost_analysis()
        flops = cost.get("flops", 0.0) if cost else 0.0

        # Warm-up
        _ = apply_jit(variables, dummy_input)
        jax.block_until_ready(_)

        start_time = time.perf_counter()
        for _ in range(num_runs):
            out = apply_jit(variables, dummy_input)
            jax.block_until_ready(out)
        end_time = time.perf_counter()

        avg_time_ms = ((end_time - start_time) / num_runs) * 1000.0
        return flops, avg_time_ms
    except Exception as e:
        print(f"Latency analysis failed for {input_shape}: {e}")
        return 0.0, 0.0


def get_training_memory(model, input_shape):
    """Calculates backprop VRAM footprint using abstract shapes."""
    rng = jax.random.PRNGKey(0)
    abstract_input = jax.ShapeDtypeStruct(input_shape, jnp.float32)

    try:
        abstract_variables = jax.eval_shape(model.init, rng, abstract_input)

        def dummy_loss(vars, x):
            return jnp.sum(model.apply(vars, x))

        grad_fn = jax.jit(jax.grad(dummy_loss))
        lowered = grad_fn.lower(abstract_variables, abstract_input)
        mem_stats = lowered.compile().memory_analysis()

        if mem_stats and hasattr(mem_stats, "temp_size_in_bytes"):
            return getattr(mem_stats, "temp_size_in_bytes") / (1024**3)
        return 0.0
    except Exception as e:
        print(f"VRAM analysis failed for {input_shape}: {e}")
        return float("inf")


def generate_ablation():
    print(f"JAX Default Backend: {jax.default_backend().upper()}")
    print(f"Available Devices: {jax.devices()}\n")

    resolutions = [(96, 64), (128, 96), (192, 128), (384, 256)]
    minibatch_size = 320
    cnn_arch = ((32, 8, 1), (64, 4, 2), (64, 3, 1))
    cnn_channels = 10
    num_events = 2048
    num_timing_runs = 10

    results = []

    print("Analyzing Architectures...\n")

    for h, w in resolutions:
        models_to_profile = [
            (
                "NatureCNN",
                NatureCNN(conv_arch=cnn_arch, use_bias=False, force_downscale=False),
                (minibatch_size, h, w, cnn_channels),
            ),
            ("DMRCNN", DMRCNN(use_bias=False), (minibatch_size, h, w, cnn_channels)),
            (
                "EventSeqEnc",
                FLEET(
                    input_height=h,
                    input_width=w,
                    input_delta_t=0.05,
                    coord_embed="rff",
                    temp_embed="rff",
                    rff_time_scale=5.0,
                    rff_space_scale=20.0,
                    hidden_dim=128,
                    num_heads=4,
                    num_layers=1,
                    num_latents=32,
                    aggregation_type="temporal_gating",
                    sow_attn_weights=False,
                    backbone_type="mlp",
                    ignore_polarity=True,
                    dtype="float32",
                ),
                (minibatch_size, num_events, 4),
            ),
        ]

        for arch_name, model, input_shape in models_to_profile:
            metrics = {"Architecture": arch_name, "Resolution": f"{h}x{w}"}

            if args.flops:
                flops = get_xla_flops(model, input_shape)
                metrics["Abstract GFLOPs"] = f"{flops / 1e9:.3f}"

            if args.latency:
                flops, latency = get_flops_and_time(model, input_shape, num_timing_runs)
                metrics["Concrete GFLOPs"] = f"{flops / 1e9:.3f}"
                metrics["Latency (ms)"] = f"{latency:.2f}"

            if args.vram:
                vram = get_training_memory(model, input_shape)
                metrics["VRAM (GB)"] = f"{vram:.2f}" if vram != float("inf") else "OOM"

            results.append(metrics)

            # Prevent accumulation of XLA compilations
            jax.clear_caches()

    # Generate Markdown Table
    if not results:
        return

    headers = list(results[0].keys())
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---" for _ in headers]) + "|")

    for row in results:
        print("| " + " | ".join(str(row[h]) for h in headers) + " |")


if __name__ == "__main__":
    generate_ablation()
