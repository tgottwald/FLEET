import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
import typer
import wandb
from rliable import library as rly
from rliable import metrics as rly_metrics
from rliable import plot_utils
from scipy.signal import savgol_filter
from tqdm import tqdm

"""
RL Evaluation & Visualization Pipeline
======================================

This script handles data fetching from WandB, caching, and generating publication-ready 
plots using `rliable`. It supports IQM, Optimality Gap, Probability of Improvement, 
and Performance Profiles.

Usage:
    Run this script from the terminal using Python.

Commands:
    1. fetch: Downloads data from WandB and caches it as Parquet files.
    2. plot: Generates standard IQM over time plots.
    3. plot-advanced: Generates specialized metrics (Optimality Gap, Time-to-Threshold, etc.).
    4. analyze-convergence: Calculates convergence steps using robust sliding window logic.

Examples:
    # 1. Fetch data for a specific job defined in JOBS list
    python evaluation.py fetch --job-id Delta_t-NatureCNN-Comparison

    # 2. Standard Plotting (IQM)
    #    - Aligns x-axis to 100k intervals
    #    - Hides legend
    python evaluation.py plot --job-id Delta_t-NatureCNN-Comparison --step-interval 100000 --no-legend

    # 3. Advanced Metrics
    #    - Calculates Time-to-Threshold (target reward = 450)
    #    - Compares Probability of Improvement against a baseline
    python evaluation.py plot-advanced \
        --job-id Delta_t-NatureCNN-Comparison \
        --threshold 450 \
        --baseline "dt=0.1-RVT-NatureCNN-EventCamera-PPO_LR(0.0003)"

    # 4. Convergence Analysis
    python evaluation.py analyze-convergence --job-id Delta_t-NatureCNN-Comparison
    
    # 5. Hyperparameter Sweep Plotting
    python evaluation.py plot-sweep \
        --job-id Comparison \
        --param dt \
        --source regex \
        --regex "dt=([\d\.]+)" \
        --series-regex ".*-(PPO|EventRPPOSeqEnc)_.*" \
        --xlabel "$\Delta t$" \
        --reverse

    python evaluation.py plot-sweep \
        --job-id InputFrequency \
        --param dt \
        --source regex \
        --regex "dt=([\d\.]+)" \
        --series-regex "(NatureCNN|EventSeqEnc)" \
        --xlabel "$\Delta t$" \
        --reverse

    python evaluation.py plot-sweep \
        --job-id NumLatents \
        --param dt \
        --source regex \
        --regex "K=([\d\.]+)" \
        --series-regex "(PPO)" \
        --xlabel "Number of Latents $N$" \
        
    python evaluation.py plot-sweep \
        --job-id InputFrequency \
        --param dt \
        --source regex \
        --regex "dt=([\d\.]+)" \
        --series-regex ".*?(NatureCNN|DMRCNN|EventSeqEnc).*" \
        --series-map EventSeqEnc="FLEET (Ours)" \
        --series-map DMRCNN="DMRCNN" \
        --series-map NatureCNN="NatureCNN" \
        --xlabel "$\Delta t$" \
        --reverse

    python evaluation.py plot-resolutions

    # 6. Relative improvement
    python evaluation.py calculate-relative-improvement \
    --job-id Delta_t-NatureCNN-Comparison \
    --baseline "dt=0.1-RVT-NatureCNN-EventCamera-PPO_LR(0.0003)"

Configuration:
    - Edit the `JOBS` list to define new experiments.
    - Edit `LABEL_MAP` and `COLOR_MAP` for consistent styling across plots.
"""

# --- Configuration & Constants ---
CM = 1 / 2.54
TEXT_WIDTH = 15.74776 * CM
FIG_SIZE_DEFAULT = (TEXT_WIDTH, 3.5)
FILE_TYPE = "pdf"
CACHE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "tmp", "cached_data"
)
PLOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp", "plots")

app = typer.Typer()


@dataclass
class EvaluationJob:
    id: str
    wandb_project: str
    run_whitelist: List[str]
    metrics: List[str]
    # Config keys to fetch from wandb config
    config_keys: List[str] = field(default_factory=list)


# --- User Config (Edit this) ---
PERFORMANCE_METRICS = ["eval/ep_rew_mean"]

JOBS = [
    EvaluationJob(
        id="Modules",
        wandb_project="EC-Debug",
        run_whitelist=[
            "dt=0.05-NewN-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-MLP-NewN-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-NoTemp-NewN-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-NoPol-NewN-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="InputFrequency",
        wandb_project="EC-DeltaComparison",
        run_whitelist=[
            "dt=0.1-Short-AdaptedLength-NatureCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Short-AdaptedLength-NatureCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.025-Short-AdaptedLength-NatureCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.1-AdaptedLength-DMRCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-AdaptedLength-DMRCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.025-AdaptedLength-DMRCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.1-Rerun-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.1-SS-Short-AdaptedLength-NoPol-TempG-M=2048-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.1-SS-Short-AdaptedLength-NoPol-TempG-M=4096-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-SS-NoPol-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.025-Rerun-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.025-SS-Short-AdaptedLength-NoPol-TempG-M=2048-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.025-SS-Short-AdaptedLength-NoPol-TempG-M=1024-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="TempGating",
        wandb_project="EC-Debug",
        run_whitelist=[
            "dt=0.05-NewN-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-TempG-NewN-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-TempG-MLP-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="Embedding",
        wandb_project="EC-Embeddings",
        run_whitelist=[
            "dt=0.05-Linear-SS-NoPol-TempG-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Embed-SS-NoPol-TempG-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Fourier-SS-NoPol-TempG-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.05-SS-NoPol-TempG-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-SS-NoPol-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="NumLatents",
        wandb_project="EC-NumLatents",
        run_whitelist=[
            "dt=0.05-K=8-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-K=16-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-SS-NoPol-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-K=64-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-K=128-FLEET-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="SeqLen",
        wandb_project="EC-SeqLen",
        run_whitelist=[
            "dt=0.05-M=512-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-M=1024-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-SS-NoPol-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-M=4096-FLEET-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="Racing",
        wandb_project="EC-Comparison",
        run_whitelist=[
            "dt=0.05-Unstacked-Image-NatureCNN-Camera-PPO_LR(0.0003)",
            "dt=0.05-Short-AdaptedLength-NatureCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-ImpalaCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-SS-BigSetE-NoPol-TempG-M=2048-LFFDS-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Fixed-eVAE-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-DMRCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-SS-NoPol-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="Parking",
        wandb_project="EC-parking",
        run_whitelist=[
            "dt=0.05-Unstacked-Image-NatureCNN-Camera-PPO_LR(0.0003)",
            "dt=0.05-NatureCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Short-AdaptedLength-NatureCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-BigSetE-NoPol-TempG-M=2048-LFFDS-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-ImpalaCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-SS-NoPol-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-DMRCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Fixed-eVAE-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="MLP",
        wandb_project="EC-Debug",
        run_whitelist=[
            "dt=0.05-SS-FixT-TempG-AltMLPBack-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-FixT-TempG-AltMLPBack-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-FixT-AltMLPBack-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-FixT-MLPBack-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-FixT-TempG-MLPBack-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-FixT-TempG-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="Components",
        wandb_project="EC-Components",
        run_whitelist=[
            "dt=0.05-SS-NoCA-NoPol-TempG-M=2048-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Pol-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-SS-NoPol-TempG-Transf-L=2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-SS-NoPol-NoTemp-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Pol-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="Pooling",
        wandb_project="EC-Debug",
        run_whitelist=[
            "dt=0.05-OrthoLat-MLPv5-VRFF-SS-NoPol-TempGV2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-OrthoLat-MLPMix-VRFF-SS-NoPol-TempGV2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Flatten-OrthoLat-MLPv5-VRFF-TempGV2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Weighted-OrthoLat-MLPv5-VRFF-TempGV2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Attn-OrthoLat-MLPv5-VRFF-TempGV2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="Aggregation",
        wandb_project="EC-Aggregation",
        run_whitelist=[
            "dt=0.05-SS-NoPol-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Concat-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Mult-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Sum-FLEET-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="IDP",
        wandb_project="EC-InvertedDoublePendulum",
        run_whitelist=[
            "dt=0.05-Rerun-NewCrop-RGB-Camera-PPO_LR(0.0003)",
            "dt=0.05-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Rerun-NewCrop-LFFDS-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Rerun-NewCrop-DMRCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Rerun-NewCrop-NatureCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Rerun2-NewCrop-ImpalaCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.01-Fixed-Rerun2-NewCrop-eVAE-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="DebugQuery",
        wandb_project="EC-DeltaComparison",
        run_whitelist=[
            "dt=0.05-Rerun-Weighted-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-Rerun-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-SS-NoPol-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="Resolution",
        wandb_project="EC-Resolution",
        run_whitelist=[
            # "dt=0.05-SS-NoPol-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.05-96x64-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.05-128x96-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.05-192x128-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.05-384x256-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.05-128x96-DMRCNN-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.05-192x128-DMRCNN-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.05-128x96-NatureCNN-Event-Camera-PPO_LR(0.0003)",
            # "dt=0.05-192x128-NatureCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-K-384x256-NatureCNN-Event-Camera-PPO_LR(0.0003)",
            "dt=0.05-384x256-DMRCNN-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=[
            "dt",
            "learning_rate",
            "fe_args.per_sensor.events.event_seq_encoder.input_height",
            "fe_args.per_sensor.events.event_seq_encoder.input_width",
        ],
    ),
    EvaluationJob(
        id="Rebuttal",
        wandb_project="Rebuttal",
        run_whitelist=[
            "TempPass-AltRFF-dt=0.05-Racing-FLEET-Event-Camera-PPO_LR(0.0003)",
            "MSB-MLP-AltRFF-dt=0.05-Racing-FLEET-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="FLEETv2",
        wandb_project="FLEET_Improvements",
        run_whitelist=[
            "Baseline-dt=0.05-Racing-FLEET-Event-Camera-PPO_LR(0.0003)",
            "Verif-FiLM-dt=0.05-Racing-FLEET-Event-Camera-PPO_LR(0.0003)",
            "Verif-SplitPol-dt=0.05-Racing-FLEET-Event-Camera-PPO_LR(0.0003)",
            "Ortho-FiLM-dt=0.05-Racing-FLEET-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
    EvaluationJob(
        id="FLEETv2IDP",
        wandb_project="FLEET_Improvements_IDP",
        run_whitelist=[
            "Baseline-dt=0.01-FLEET-PPO_LR(0.0003)",
            "Verif-FiLM-dt=0.01-FLEET-PPO_LR(0.0003)",
            "Verif-SplitPol-dt=0.01-FLEET-PPO_LR(0.0003)",
            "Ortho-FiLM-dt=0.01-FLEET-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
    ),
]

LABEL_MAP = {
    "dt=0.05-NatureCNN-Event-Camera-PPO_LR(0.0003)": r"NatureCNN",
    "dt=0.05-DMRCNN-Event-Camera-PPO_LR(0.0003)": r"DMRCNN",
    "dt=0.05-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"FLEET (Ours)",
    "dt=0.05-ImpalaCNN-Event-Camera-PPO_LR(0.0003)": r"ImpalaCNN",
    "dt=0.1-Short-AdaptedLength-NatureCNN-Event-Camera-PPO_LR(0.0003)": r"NatureCNN ($0.1$)",
    "dt=0.05-Short-AdaptedLength-NatureCNN-Event-Camera-PPO_LR(0.0003)": r"NatureCNN",
    "dt=0.025-Short-AdaptedLength-NatureCNN-Event-Camera-PPO_LR(0.0003)": r"NatureCNN ($0.025$)",
    "dt=0.05-MLP-NewN-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"MLP",
    "dt=0.05-NoTemp-NewN-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"NoTemp",
    "dt=0.05-NoPol-NewN-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"NoPol",
    "dt=0.05-TempG-NewN-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"TemporalGating",
    "dt=0.05-TempG-MLP-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"TemporalGating (MLP)",
    "dt=0.05-NewN-NewC-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"EventSeqEnc",
    "dt=0.05-SS-FixT-TempG-AltMLPBack-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"SS-TG-AltMLP",
    "dt=0.05-FixT-TempG-AltMLPBack-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"PT-TG-AltMLP",
    "dt=0.05-FixT-AltMLPBack-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"PT-AltMLP",
    "dt=0.05-FixT-MLPBack-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"PT-MLP",
    "dt=0.05-FixT-TempG-MLPBack-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"PT-TG-MLP",
    "dt=0.05-FixT-TempG-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"PT-Trans",
    "dt=0.05-SS-NoPol-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"FLEET (Ours)",
    "dt=0.05-SS-NoPol-NoTemp-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"SS-NoPol-NoTemp-Sum-MLP",
    "dt=0.05-SS-NoPol-TempG-Transf-L=2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"SS-NoPol-TempG-Transf",
    "dt=0.05-Unstacked-Image-NatureCNN-Camera-PPO_LR(0.0003)": r"$\mathit{NatureCNN\ (RGB)}$",
    "dt=0.05-SS-BigSetE-NoPol-TempG-M=2048-LFFDS-Event-Camera-PPO_LR(0.0003)": r"LFF-DS",
    "dt=0.05-BigSetE-NoPol-TempG-M=2048-LFFDS-Event-Camera-PPO_LR(0.0003)": r"LFF-DS",
    "dt=0.05-Linear-SS-NoPol-TempG-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"Linear",
    "dt=0.05-Embed-SS-NoPol-TempG-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"Embed",
    "dt=0.05-Fourier-SS-NoPol-TempG-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"Fourier",
    "dt=0.1-AdaptedLength-DMRCNN-Event-Camera-PPO_LR(0.0003)": r"DMRCNN (dt=0.1)",
    "dt=0.05-AdaptedLength-DMRCNN-Event-Camera-PPO_LR(0.0003)": r"DMRCNN (dt=0.05)",
    "dt=0.025-AdaptedLength-DMRCNN-Event-Camera-PPO_LR(0.0003)": r"DMRCNN (dt=0.025)",
    "dt=0.05-SS-MLPv4-NoPol-TempG-M=2048-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"MLPv4",
    "dt=0.05-VariableRFF-SS-NoPol-TempG-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"Fixed RFF",
    "dt=0.05-MLPv5-VariableRFF-SS-NoPol-TempGV2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"MLPv5 + Fixed RFF + TempGv2",
    "dt=0.05-OrthoLat-MLPv5-VRFF-SS-NoPol-TempGV2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"MLPv5 + Fixed RFF + TempGv2+ OrthoLat",
    "dt=0.05-OrthoLat-MLPMix-VRFF-SS-NoPol-TempGV2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"MLPMix",
    "dt=0.05-Flatten-OrthoLat-MLPv5-VRFF-TempGV2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"Flatten",
    "dt=0.05-Weighted-OrthoLat-MLPv5-VRFF-TempGV2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"WeightedPool",
    "dt=0.05-Attn-OrthoLat-MLPv5-VRFF-TempGV2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"AttnPool",
    "dt=0.05-Pol-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"Polarity",
    "dt=0.05-SS-NoCA-NoPol-TempG-M=2048-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"No CA",
    "dt=0.05-Rerun-NewCrop-LFFDS-Event-Camera-PPO_LR(0.0003)": r"LFF-DS",
    "dt=0.05-Rerun-NewCrop-DMRCNN-Event-Camera-PPO_LR(0.0003)": r"DMRCNN",
    "dt=0.05-Rerun-NewCrop-NatureCNN-Event-Camera-PPO_LR(0.0003)": r"NatureCNN",
    "dt=0.05-Rerun2-NewCrop-ImpalaCNN-Event-Camera-PPO_LR(0.0003)": r"ImpalaCNN",
    "dt=0.05-Rerun-NewCrop-RGB-Camera-PPO_LR(0.0003)": r"$\mathit{NatureCNN\ (RGB)}$",
    "dt=0.05-Pol-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": r"Pol (Rerun)",
    "dt=0.05-Fixed-eVAE-Event-Camera-PPO_LR(0.0003)": r"eVAE",
    "dt=0.01-Fixed-Rerun2-NewCrop-eVAE-Event-Camera-PPO_LR(0.0003)": r"eVAE",
    "Baseline-dt=0.05-Racing-FLEET-Event-Camera-PPO_LR(0.0003)": r"Baseline",
    "Verif-FiLM-dt=0.05-Racing-FLEET-Event-Camera-PPO_LR(0.0003)": r"Verif-FiLM",
    "Verif-SplitPol-dt=0.05-Racing-FLEET-Event-Camera-PPO_LR(0.0003)": r"Verif-SplitPol",
    "Ortho-FiLM-dt=0.05-Racing-FLEET-Event-Camera-PPO_LR(0.0003)": r"Ortho-FiLM",
}

LEGEND_ORDER = [
    r"FLEET (Ours)",
    r"NatureCNN",
    r"ImpalaCNN",
    r"LFF-DS",
    r"DMRCNN",
    r"eVAE",
    r"$\mathit{NatureCNN\ (RGB)}$",
]

# 2. Extract rliable's default colorblind palette and map them explicitly
_palette = sns.color_palette("colorblind", n_colors=10)
# 7 is grey
COLOR_MAP = {
    r"FLEET (Ours)": _palette[0],
    r"NatureCNN": _palette[1],
    r"ImpalaCNN": _palette[2],
    r"DMRCNN": _palette[3],
    r"LFF-DS": _palette[4],
    r"eVAE": _palette[5],
    r"$\mathit{NatureCNN\ (RGB)}$": _palette[7],
    # Map any remaining labels to specific indices in _palette
}

METRIC_LABELS = {
    "global_step": r"Environment Steps",
    "eval/ep_rew_mean": r"Episodic Return",
}

# --- Core Logic ---


class DataLoader:
    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def fetch_wandb_data(
        self, job: EvaluationJob, force_refresh: bool = False
    ) -> pd.DataFrame:
        """Fetches data from WandB and caches it as Parquet."""
        cache_path = os.path.join(self.cache_dir, f"{job.id}.parquet")

        if os.path.exists(cache_path) and not force_refresh:
            print(f"Loading cached data for {job.id}...")
            return pd.read_parquet(cache_path)

        print(f"Fetching data from WandB for {job.id}...")
        api = wandb.Api()

        # Optimize query
        filters = {"state": "finished", "group": {"$in": job.run_whitelist}}

        # Note: If run_whitelist contains run names, filter by display_name,
        # if they are groups, filter by group. Assuming Group here based on your usage.
        runs = api.runs(job.wandb_project, filters)

        all_history = []
        fetch_metrics = ["global_step", "_step"] + job.metrics

        for run in tqdm(runs, desc="Processing runs"):
            # Double check name matching if whitelist is strictly run names
            base_name = self._extract_group_name(run.name)
            if base_name not in job.run_whitelist:
                continue

            # Fetch Config
            # cfg_vals = {k: run.config.get(k, np.nan) for k in job.config_keys}
            cfg_vals = {
                k: self._get_nested_config(run.config, k) for k in job.config_keys
            }

            # Fetch History (scan_history is faster for large datasets)
            hist = pd.DataFrame([row for row in run.scan_history(keys=fetch_metrics)])

            hist["run_id"] = run.id
            hist["run_group"] = base_name
            for k, v in cfg_vals.items():
                hist[k] = v

            all_history.append(hist)

        if not all_history:
            raise ValueError(f"No runs found for job {job.id}")

        df = pd.concat(all_history)

        # Optimize types
        for col in ["global_step", "_step"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], downcast="integer")

        df.to_parquet(cache_path, index=False)
        return df

    @staticmethod
    def _extract_group_name(run_name: str) -> str:
        """Assumes format Name_Seed or Name"""
        # Improved regex to handle standard seeding patterns like _1, _s1, _seed1
        return re.sub(r"_s?\d+$", "", run_name)

    @staticmethod
    def _get_nested_config(config: dict, key_path: str, default=np.nan):
        """Traverses a nested dictionary using dot notation."""
        keys = key_path.split(".")
        current = config
        for k in keys:
            if isinstance(current, dict) and k in current:
                current = current[k]
            else:
                return default
        return current


class ConvergenceAnalyzer:
    """Implements improved convergence logic."""

    @staticmethod
    def calculate_robust_convergence(
        series: np.ndarray, window_size: int = 20, variance_threshold: float = 0.05
    ) -> int:
        """
        1. Smooths the curve.
        2. Calculates rolling standard deviation.
        3. Finds where std_dev stays below threshold * range relative to the end.
        """
        if len(series) < window_size:
            return len(series) - 1

        # 1. Smooth signal to remove high-frequency noise (Savitzky-Golay)
        # polyorder 2 or 3 is usually good for RL curves
        y_smooth = savgol_filter(
            series, window_length=min(15, len(series) // 2 * 2 + 1), polyorder=2
        )

        # 2. Calculate normalized rolling standard deviation
        s = pd.Series(y_smooth)
        rolling_std = s.rolling(window=window_size).std()

        # Normalize volatility by the dynamic range of the signal to make threshold agnostic to reward scale
        dynamic_range = np.max(y_smooth) - np.min(y_smooth) + 1e-6
        normalized_volatility = rolling_std / dynamic_range

        # 3. Check Condition: Volatility is low AND we are close to the final value
        # (Optional: check if value is within X% of max to ensure we didn't converge to a local minima early on)
        is_stable = normalized_volatility < variance_threshold

        # Find the LAST time we were unstable, the convergence is the index after that
        unstable_indices = np.where(~is_stable)[0]

        if len(unstable_indices) == 0:
            return 0  # Always stable?

        convergence_idx = unstable_indices[-1] + 1
        return min(convergence_idx, len(series) - 1)


class Visualizer:
    def __init__(self, plot_dir):
        self.plot_dir = plot_dir
        os.makedirs(plot_dir, exist_ok=True)
        plt.rcParams["figure.autolayout"] = True

    def _get_final_scores(self, df: pd.DataFrame, metric: str) -> Dict[str, np.ndarray]:
        """Helper to extract final scalar values for each run."""
        score_dict = {}
        groups = df["run_group"].unique()

        for group in groups:
            group_df = df[df["run_group"] == group]
            # Get the value at the max step for each run_id
            final_vals = []
            for run_id, run_data in group_df.groupby("run_id"):
                valid_data = run_data.dropna(subset=[metric])
                if not valid_data.empty:
                    # Take the last recorded value (assuming sorted by step)
                    final_vals.append(
                        valid_data.sort_values("global_step").iloc[-1][metric]
                    )

            if final_vals:
                # Shape (N_runs, 1) for rliable compatibility
                score_dict[group] = np.array(final_vals).reshape(-1, 1)

        return score_dict

    def _save_stats(self, data: List[dict], filename: str):
        """Helper to save calculated stats to CSV."""
        df = pd.DataFrame(data)
        path = os.path.join(self.plot_dir, filename)
        df.to_csv(path, index=False)
        print(f"Saved stats to {path}")

    # def _get_colors(self, algorithms: List[str]):
    #     """Helper to resolve colors from config or palette."""
    #     colors = {}
    #     fallback = sns.color_palette("colorblind", n_colors=len(algorithms))
    #     for i, algo in enumerate(algorithms):
    #         colors[algo] = COLOR_MAP.get(algo, fallback[i % len(fallback)])
    #     return colors

    def _get_colors(self, algorithms: List[str]):
        """Helper to resolve colors from config or palette."""
        colors = {}
        # Fix the fallback size to 10 so color indices never shift dynamically
        fallback = sns.color_palette("colorblind", n_colors=10)
        for i, algo in enumerate(algorithms):
            colors[algo] = COLOR_MAP.get(algo, fallback[i % len(fallback)])
        return colors

    def _apply_rliable_style(self, ax, xlabel, ylabel, legend=False):
        """
        Replicates rliable.plot_utils._annotate_and_decorate_axis
        to ensure visual consistency (detached spines, font sizes, etc.).
        """
        # 1. Spines & Ticks (from _decorate_axis)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_linewidth(2)
        ax.spines["bottom"].set_linewidth(2)

        # rliable uses very small tick markers (0.1) and large labels
        ax.tick_params(length=0.1, width=0.1, labelsize="xx-large")

        # Detach axes ("outward" by 10 points)
        ax.spines["left"].set_position(("outward", 10))
        ax.spines["bottom"].set_position(("outward", 10))

        # 2. Annotation (from _annotate_and_decorate_axis)
        ax.set_xlabel(xlabel, fontsize="xx-large")
        ax.set_ylabel(ylabel, fontsize="xx-large")
        ax.grid(True, alpha=0.2)

        if legend:
            ax.legend(fontsize="x-large")  # loc="center right"

        return ax

    def plot_iqm_over_steps(
        self,
        df: pd.DataFrame,
        metric: str,
        job_id: str,
        step_interval: int = 100000,
        show_legend: bool = True,
    ):
        """
        Plots IQM with fixed colors, optional legend, and saves stats to CSV.
        """
        # 1. Prepare X-Axis
        max_step = df["global_step"].max()
        common_steps = np.arange(step_interval, max_step + step_interval, step_interval)
        if len(common_steps) < 2:
            common_steps = np.linspace(0, max_step, 200)

        # 2. Interpolate Data
        score_dict = {}
        groups = df["run_group"].unique()

        for group in groups:
            group_df = df[df["run_group"] == group]
            run_ids = group_df["run_id"].unique()

            interp_runs = []
            for r_id in run_ids:
                run_data = group_df[group_df["run_id"] == r_id].sort_values(
                    "global_step"
                )
                run_data = run_data.dropna(subset=[metric])
                if run_data.empty:
                    continue

                y_interp = np.interp(
                    common_steps, run_data["global_step"], run_data[metric]
                )
                interp_runs.append(y_interp)

            if interp_runs:
                score_dict[group] = np.array(interp_runs)

        if not score_dict:
            print(f"No valid data found for metric {metric}")
            return

        # 3. Calculate IQM
        iqm = lambda scores: np.array(
            [
                rly_metrics.aggregate_iqm(scores[..., frame])
                for frame in range(scores.shape[-1])
            ]
        )

        iqm_scores, iqm_cis = rly.get_interval_estimates(score_dict, iqm, reps=5000)

        # 4. Map Labels & Colors
        # display_iqm_scores = {LABEL_MAP.get(k, k): v for k, v in iqm_scores.items()}
        # display_iqm_cis = {LABEL_MAP.get(k, k): v for k, v in iqm_cis.items()}

        # sorted_algos = sorted(display_iqm_scores.keys())
        # final_colors = self._get_colors(sorted_algos)

        display_iqm_scores = {LABEL_MAP.get(k, k): v for k, v in iqm_scores.items()}
        display_iqm_cis = {LABEL_MAP.get(k, k): v for k, v in iqm_cis.items()}

        # Sort based on the predefined LEGEND_ORDER.
        # If an algorithm isn't in the list, it gets pushed to the end alphabetically.
        sorted_algos = sorted(
            display_iqm_scores.keys(),
            key=lambda x: (
                LEGEND_ORDER.index(x) if x in LEGEND_ORDER else float("inf"),
                x,
            ),
        )

        final_colors = self._get_colors(sorted_algos)
        # 5. Save Stats (Using Helper)
        export_data = []
        for algo in sorted_algos:
            scores = display_iqm_scores[algo]
            cis = display_iqm_cis[algo]  # Shape (2, num_steps)

            for i, step in enumerate(common_steps):
                export_data.append(
                    {
                        "Global Step": step,
                        "Algorithm": algo,
                        "Metric": metric,
                        "IQM": scores[i],
                        "CI_Lower": cis[0, i],
                        "CI_Upper": cis[1, i],
                    }
                )

        csv_filename = f"{job_id}_{metric.replace('/', '_')}_stats.csv"
        self._save_stats(export_data, csv_filename)

        # 6. Plotting
        fig, ax = plt.subplots(figsize=FIG_SIZE_DEFAULT)

        plot_utils.plot_sample_efficiency_curve(
            common_steps,
            display_iqm_scores,
            display_iqm_cis,
            algorithms=sorted_algos,
            colors=final_colors,
            xlabel=METRIC_LABELS.get("global_step", "Steps"),
            ylabel=METRIC_LABELS.get(metric, metric),
            ax=ax,
        )

        if not show_legend:
            legend = ax.get_legend()
            if legend:
                legend.remove()
        else:
            ax.legend(loc="upper left", frameon=True, fontsize="small")

        # ax.set_title(f"{job_id}")

        plot_filename = f"{job_id}_{metric.replace('/', '_')}.{FILE_TYPE}"
        save_path = os.path.join(self.plot_dir, plot_filename)
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Saved plot to {save_path}")
        plt.close()

    # --- 2. Optimality Gap ---
    def plot_optimality_gap(
        self,
        df: pd.DataFrame,
        metric: str,
        job_id: str,
        optimality_target: float = None,
    ):
        """
        Plots the Optimality Gap (Optimality - Score).
        If optimality_target is None, infers it from the max observed value in the data.
        """
        score_dict = self._get_final_scores(df, metric)
        if not score_dict:
            return

        # Infer optimality if not provided
        if optimality_target is None:
            all_vals = np.concatenate([v.flatten() for v in score_dict.values()])
            optimality_target = np.max(all_vals)
            print(f"Inferred optimality target: {optimality_target}")

        # Rliable calculation
        # aggregate_optimality_gap calculates: threshold - score
        og_func = lambda scores: np.array(
            [rly_metrics.aggregate_optimality_gap(scores[..., 0], optimality_target)]
        )
        og_scores, og_cis = rly.get_interval_estimates(score_dict, og_func, reps=5000)

        # Labels & Colors
        disp_scores = {LABEL_MAP.get(k, k): v for k, v in og_scores.items()}
        disp_cis = {LABEL_MAP.get(k, k): v for k, v in og_cis.items()}
        algos = sorted(disp_scores.keys())
        colors = self._get_colors(algos)

        # CSV Export
        stats = []
        for algo in algos:
            stats.append(
                {
                    "Algorithm": algo,
                    "Metric": "Optimality Gap",
                    "Target": optimality_target,
                    "Gap_Mean": disp_scores[algo][0],
                    "CI_Lower": disp_cis[algo][0, 0],
                    "CI_Upper": disp_cis[algo][1, 0],
                }
            )
        self._save_stats(stats, f"{job_id}_optimality_gap_stats.csv")

        # Plotting
        fig, ax = plt.subplots(figsize=FIG_SIZE_DEFAULT)
        plot_utils.plot_interval_estimates(
            disp_scores,
            disp_cis,
            metric_names=["Optimality Gap"],
            algorithms=algos,
            colors=colors,
            ax=ax,
        )
        ax.set_title(f"Optimality Gap (Target={optimality_target:.2f})")
        plt.savefig(
            os.path.join(self.plot_dir, f"{job_id}_optimality_gap.{FILE_TYPE}"),
            bbox_inches="tight",
        )
        plt.close()

    # --- 3. Probability of Improvement ---
    def plot_prob_improvement(
        self, df: pd.DataFrame, metric: str, job_id: str, baseline_algo: str = None
    ):
        """
        Plots P(X > Baseline). If baseline is None, picks the first one alphabetically.
        """
        score_dict = self._get_final_scores(df, metric)
        if not score_dict:
            return

        # Normalize keys for logic
        keys = sorted(score_dict.keys())
        if baseline_algo is None:
            baseline_algo = keys[0]

        if baseline_algo not in score_dict:
            print(f"Baseline {baseline_algo} not found in data.")
            return

        baseline_scores = score_dict[baseline_algo]

        # Calculate P(X > Y) for all X against Baseline
        probs, cis = {}, {}
        stats = []

        for algo in keys:
            if algo == baseline_algo:
                continue

            algo_scores = score_dict[algo]
            # Use Rliable's utility
            p_val, ci = rly_metrics.probability_of_improvement(
                algo_scores, baseline_scores, reps=5000
            )

            disp_name = LABEL_MAP.get(algo, algo)
            probs[disp_name] = p_val
            cis[disp_name] = ci

            stats.append(
                {
                    "Algorithm": disp_name,
                    "Baseline": LABEL_MAP.get(baseline_algo, baseline_algo),
                    "Prob_Improvement": p_val,
                    "CI_Lower": ci[0],
                    "CI_Upper": ci[1],
                }
            )

        self._save_stats(stats, f"{job_id}_prob_imp_stats.csv")

        # Plotting
        if probs:
            fig, ax = plt.subplots(figsize=FIG_SIZE_DEFAULT)
            plot_utils.plot_probability_of_improvement(probs, cis, ax=ax)
            ax.set_title(
                f"Probability of Improvement vs {LABEL_MAP.get(baseline_algo, baseline_algo)}"
            )
            plt.savefig(
                os.path.join(self.plot_dir, f"{job_id}_prob_imp.{FILE_TYPE}"),
                bbox_inches="tight",
            )
            plt.close()

    # --- 4. Time to Threshold ---
    def plot_time_to_threshold(
        self, df: pd.DataFrame, metric: str, job_id: str, threshold: float
    ):
        """
        Calculates steps required to reach a reward threshold.
        If not reached, uses max_steps (can be adjusted).
        """
        score_dict = {}
        groups = df["run_group"].unique()

        for group in groups:
            group_df = df[df["run_group"] == group]
            ttt_vals = []

            for run_id, run_data in group_df.groupby("run_id"):
                run_data = run_data.sort_values("global_step")
                # Find first index where metric >= threshold
                reached = run_data[run_data[metric] >= threshold]

                if not reached.empty:
                    ttt_vals.append(reached.iloc[0]["global_step"])
                else:
                    # Penalize if never reached (e.g., max steps + penalty, or just max steps)
                    # Using max steps found in this run
                    ttt_vals.append(run_data["global_step"].max())

            if ttt_vals:
                score_dict[group] = np.array(ttt_vals).reshape(-1, 1)

        # Calculate IQM of Steps
        iqm_func = lambda scores: np.array([rly_metrics.aggregate_iqm(scores[..., 0])])
        iqm_scores, iqm_cis = rly.get_interval_estimates(
            score_dict, iqm_func, reps=5000
        )

        # Labels & Colors
        disp_scores = {LABEL_MAP.get(k, k): v for k, v in iqm_scores.items()}
        disp_cis = {LABEL_MAP.get(k, k): v for k, v in iqm_cis.items()}
        algos = sorted(disp_scores.keys())
        colors = self._get_colors(algos)

        # CSV
        stats = []
        for algo in algos:
            stats.append(
                {
                    "Algorithm": algo,
                    "Threshold": threshold,
                    "Metric": "Time to Threshold (IQM)",
                    "Steps": disp_scores[algo][0],
                    "CI_Lower": disp_cis[algo][0, 0],
                    "CI_Upper": disp_cis[algo][1, 0],
                }
            )
        self._save_stats(stats, f"{job_id}_time_to_threshold_stats.csv")

        # Plot
        fig, ax = plt.subplots(figsize=FIG_SIZE_DEFAULT)
        plot_utils.plot_interval_estimates(
            disp_scores,
            disp_cis,
            metric_names=["Steps to Threshold"],
            algorithms=algos,
            colors=colors,
            ax=ax,
        )
        ax.set_title(f"Time to Threshold (T={threshold})")
        # Format X-axis with K/M suffixes
        ax.xaxis.set_major_formatter(
            ticker.FuncFormatter(
                lambda x, pos: f"{x/1000:.0f}k" if x >= 1000 else f"{x:.0f}"
            )
        )

        plt.savefig(
            os.path.join(self.plot_dir, f"{job_id}_time_to_threshold.{FILE_TYPE}"),
            bbox_inches="tight",
        )
        plt.close()

    # --- 5. Performance Profiles ---
    def plot_performance_profile(self, df: pd.DataFrame, metric: str, job_id: str):
        """
        Plots fraction of runs > tau (normalized score).
        Requires min/max normalization bounds to be meaningful across diverse tasks,
        but for single-task, it acts as a cumulative distribution of scores.
        """
        score_dict = self._get_final_scores(df, metric)
        if not score_dict:
            return

        # Flatten scores for rliable profile
        # Rliable expects dictionary: {algo: [score1, score2, ...]}
        profile_scores = {k: v.flatten() for k, v in score_dict.items()}

        # Labels & Colors
        disp_scores = {LABEL_MAP.get(k, k): v for k, v in profile_scores.items()}
        algos = sorted(disp_scores.keys())
        colors = self._get_colors(algos)

        # Plot
        fig, ax = plt.subplots(figsize=FIG_SIZE_DEFAULT)
        plot_utils.plot_performance_profile(
            disp_scores,
            np.linspace(0.0, 1.0, 100),  # This assumes normalized scores 0-1.
            # If your scores are not 0-1, rliable might just plot raw values on X axis if we don't pass 'tau'
            # Actually rliable calculates profile(tau) = fraction of runs > tau
            # We let rliable handle the X-axis range based on data if we assume raw scores.
            ax=ax,
            colors=colors,
        )
        ax.set_title("Performance Profile")

        # Save raw data for table
        # We manually calculate profile for CSV since rliable plots it directly
        stats = []
        taus = np.linspace(
            np.min([v.min() for v in profile_scores.values()]),
            np.max([v.max() for v in profile_scores.values()]),
            20,
        )

        for algo in algos:
            scores = disp_scores[algo]
            for t in taus:
                fraction = np.mean(scores > t)
                stats.append({"Algorithm": algo, "Tau": t, "Fraction > Tau": fraction})

        self._save_stats(stats, f"{job_id}_perf_profile_stats.csv")

        plt.savefig(
            os.path.join(self.plot_dir, f"{job_id}_perf_profile.{FILE_TYPE}"),
            bbox_inches="tight",
        )
        plt.close()

    # --- 6. Hyperparameter Sweep ---
    def plot_hyperparam_sweep(
        self,
        df: pd.DataFrame,
        metric: str,
        job_id: str,
        param_name: str,
        param_source: str = "config",
        param_regex: str = None,
        series_regex: str = None,
        series_mapping: Optional[Dict[str, str]] = None,
        xlabel: str = None,
        reverse_xaxis: bool = False,
    ):
        """Plots Final IQM vs. a Hyperparameter using consistent rliable styling."""

        score_dict = self._get_final_scores(df, metric)
        if not score_dict:
            return

        # 1. Structure Data
        data_structure = {}
        groups = df["run_group"].unique()

        for group in groups:
            # Extract Param
            param_val = None
            if param_source == "config":
                row = df[df["run_group"] == group].iloc[0]
                if param_name in row:
                    param_val = row[param_name]
            elif param_source == "regex" and param_regex:
                match = re.search(param_regex, group)
                if match:
                    try:
                        param_val = float(match.group(1))
                    except ValueError:
                        param_val = match.group(1)

            if param_val is None:
                continue

            # Extract Series Label
            series_label = "All Runs"
            if series_regex:
                match = re.search(series_regex, group)
                if match:
                    raw_label = match.group(1)
                    # Apply custom mapping, fallback to global LABEL_MAP, then to raw regex match
                    if series_mapping and raw_label in series_mapping:
                        series_label = series_mapping[raw_label]
                    else:
                        series_label = LABEL_MAP.get(raw_label, raw_label)

            if series_label not in data_structure:
                data_structure[series_label] = {}

            # Group scores by param value
            if param_val not in data_structure[series_label]:
                data_structure[series_label][param_val] = []

            # Combine arrays if multiple runs share the exact same hyperparameter
            # (Ensures rliable has enough runs to calculate meaningful IQMs)
            if len(data_structure[series_label][param_val]) == 0:
                data_structure[series_label][param_val] = score_dict[group]
            else:
                data_structure[series_label][param_val] = np.vstack(
                    (data_structure[series_label][param_val], score_dict[group])
                )

        # 2. Compute IQM
        plot_data = {}
        all_param_values = set()
        for series, param_dict in data_structure.items():
            plot_data[series] = {"x": [], "y": [], "lower": [], "upper": []}
            for p in sorted(param_dict.keys()):
                all_param_values.add(p)
                scores = param_dict[p]
                iqm_func = lambda x: np.array([rly_metrics.aggregate_iqm(x[..., 0])])
                res_iqm, res_cis = rly.get_interval_estimates(
                    {"dummy": scores}, iqm_func, reps=2000
                )

                plot_data[series]["x"].append(p)
                plot_data[series]["y"].append(res_iqm["dummy"][0])
                plot_data[series]["lower"].append(res_cis["dummy"][0, 0])
                plot_data[series]["upper"].append(res_cis["dummy"][1, 0])

        # 3. Save Stats
        export_stats = []
        for s, data in plot_data.items():
            for i in range(len(data["x"])):
                export_stats.append(
                    {
                        "Series": s,
                        "Parameter": param_name,
                        "Value": data["x"][i],
                        "IQM": data["y"][i],
                        "CI_Lower": data["lower"][i],
                        "CI_Upper": data["upper"][i],
                    }
                )
        self._save_stats(export_stats, f"{job_id}_sweep_{param_name}_stats.csv")

        # 4. Plotting
        fig, ax = plt.subplots(figsize=FIG_SIZE_DEFAULT)

        # Sort the series based on the predefined LEGEND_ORDER.
        # Fallback to alphabetical if a series is not in the LEGEND_ORDER list.
        sorted_series = sorted(
            plot_data.keys(),
            key=lambda x: (
                LEGEND_ORDER.index(x) if x in LEGEND_ORDER else float("inf"),
                x,
            ),
        )

        # Fetch colors using your existing helper (which checks COLOR_MAP first)
        colors = self._get_colors(sorted_series)

        # Iterate through the sorted series so the plot and legend match the order
        for series in sorted_series:
            data = plot_data[series]
            color = colors.get(series, None)

            ax.plot(
                data["x"], data["y"], marker="o", linewidth=2, label=series, color=color
            )
            ax.fill_between(
                data["x"], data["lower"], data["upper"], color=color, alpha=0.2
            )

        # 5. Apply Rliable Style & Formatting
        sorted_all_params = sorted(list(all_param_values))
        ax.set_xticks(sorted_all_params)

        # Nicer ticks if numeric
        if all(isinstance(x, (int, float)) for x in sorted_all_params):
            ax.set_xticklabels([f"{x:g}" for x in sorted_all_params])

        if reverse_xaxis:
            ax.invert_xaxis()

        # Apply the styling helper
        self._apply_rliable_style(
            ax,
            xlabel=xlabel or param_name,
            ylabel=f"{METRIC_LABELS.get(metric, metric)}",
            # legend=(len(plot_data) > 1 or series_regex),
        )

        # ax.set_title(f"Hyperparameter Sweep: {param_name}", fontsize="xx-large")

        save_path = os.path.join(
            self.plot_dir, f"{job_id}_sweep_{param_name}.{FILE_TYPE}"
        )
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Saved sweep plot to {save_path}")
        plt.close()

    # --- 7. Relative Improvement at Shared Step ---
    def save_relative_improvement(
        self, df: pd.DataFrame, metric: str, job_id: str, baseline_group: str
    ):
        """
        Calculates IQM at the highest shared global step for all groups
        and computes relative improvement % vs the baseline.
        """
        # 1. Identify the Highest Shared Step (Cutoff)
        # We find the maximum step reached by each group, then take the minimum of those maximums.
        groups = df["run_group"].unique()

        if baseline_group not in groups:
            print(
                f"Error: Baseline '{baseline_group}' not found in data. Available groups:\n{list(groups)}"
            )
            return

        group_max_steps = []
        for g in groups:
            # We assume the group's max step is the max of its longest run
            g_max = df[df["run_group"] == g]["global_step"].max()
            group_max_steps.append(g_max)

        cutoff_step = min(group_max_steps)
        print(f"Calculating relative improvement at highest shared step: {cutoff_step}")

        # 2. Interpolate scores at the cutoff step
        scores = {}

        for g in groups:
            group_df = df[df["run_group"] == g]
            run_vals = []

            for r_id in group_df["run_id"].unique():
                run_data = group_df[group_df["run_id"] == r_id].sort_values(
                    "global_step"
                )
                run_data = run_data.dropna(subset=[metric])

                if run_data.empty:
                    continue

                # Linear interpolation to get the exact value at cutoff_step
                # Note: np.interp carries the last value forward if cutoff > max(run),
                # which is standard behavior for runs that terminated early but successfully.
                val = np.interp(cutoff_step, run_data["global_step"], run_data[metric])
                run_vals.append(val)

            if run_vals:
                scores[g] = np.array(run_vals)

        # 3. Calculate IQM and Relative Improvement
        # Helper to calc IQM on a 1D array of scores
        calc_iqm = lambda s: rly_metrics.aggregate_iqm(s)

        baseline_iqm = calc_iqm(scores[baseline_group])

        stats = []
        for g in groups:
            if g not in scores:
                continue

            current_iqm = calc_iqm(scores[g])

            # Relative Improvement Formula: (Current - Baseline) / Baseline * 100
            if baseline_iqm == 0:
                rel_imp = 0.0  # Avoid division by zero
            else:
                rel_imp = ((current_iqm - baseline_iqm) / baseline_iqm) * 100

            stats.append(
                {
                    "Job ID": job_id,
                    "Metric": metric,
                    "Shared Global Step": cutoff_step,
                    "Algorithm": LABEL_MAP.get(g, g),  # Use pretty name if available
                    "Raw Group Name": g,
                    "IQM": current_iqm,
                    "Baseline Used": LABEL_MAP.get(baseline_group, baseline_group),
                    "Relative Improvement (%)": rel_imp,
                }
            )

        # 4. Save to File
        filename = f"{job_id}_relative_improvement.csv"
        self._save_stats(stats, filename)

    def plot_resolution_sweep(self, df: pd.DataFrame, metric: str, job_id: str):
        """Custom plot for the Resolution job to handle non-standard naming."""
        score_dict = self._get_final_scores(df, metric)
        if not score_dict:
            return

        # 1. Map known run groups to their (numeric_x, string_label)
        # Using the width as numeric_x ensures the visual spacing on the plot is accurate.
        res_mapping = {
            "dt=0.05-SS-NoPol-TempG-MLPv2-L=1-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": (
                96,
                r"$96 \times 64$",
            ),
            "dt=0.05-128x96-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": (
                128,
                r"$128 \times 96$",
            ),
            "dt=0.05-192x128-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": (
                192,
                r"$192 \times 128$",
            ),
            "dt=0.05-384x256-MLPv5-TempGv2-M=2048-K=32-EventSeqEnc-Event-Camera-PPO_LR(0.0003)": (
                384,
                r"$384 \times 256$",
            ),
        }

        x_vals = []
        iqm_vals = []
        lower_cis = []
        upper_cis = []
        labels = []

        # Sort by numeric width to draw the line correctly
        sorted_groups = sorted(res_mapping.keys(), key=lambda k: res_mapping[k][0])

        # 2. Compute IQMs
        for group in sorted_groups:
            if group not in score_dict:
                print(f"Warning: Run group '{group}' not found in data.")
                continue

            scores = score_dict[group]
            num_x, str_label = res_mapping[group]

            iqm_func = lambda x: np.array([rly_metrics.aggregate_iqm(x[..., 0])])
            res_iqm, res_cis = rly.get_interval_estimates(
                {"dummy": scores}, iqm_func, reps=2000
            )

            x_vals.append(num_x)
            labels.append(str_label)
            iqm_vals.append(res_iqm["dummy"][0])
            lower_cis.append(res_cis["dummy"][0, 0])
            upper_cis.append(res_cis["dummy"][1, 0])

        if not x_vals:
            print("No valid data found for the resolution sweep.")
            return

        # 3. Save Stats
        stats = [
            {
                "Resolution": labels[i],
                "Numeric Width": x_vals[i],
                "IQM": iqm_vals[i],
                "CI_Lower": lower_cis[i],
                "CI_Upper": upper_cis[i],
            }
            for i in range(len(x_vals))
        ]
        self._save_stats(stats, f"{job_id}_resolution_sweep_stats.csv")

        # 4. Plotting
        fig, ax = plt.subplots(figsize=FIG_SIZE_DEFAULT)
        series_name = r"FLEET (Ours)"
        color = self._get_colors([series_name])[series_name]

        ax.plot(
            x_vals, iqm_vals, marker="o", linewidth=2, label=series_name, color=color
        )
        ax.fill_between(x_vals, lower_cis, upper_cis, color=color, alpha=0.2)

        # Apply custom ticks
        # ax.set_xticks(x_vals)
        # ax.set_xticklabels(labels)

        # Apply custom ticks and angle the labels to prevent overlap
        ax.set_xticks(x_vals)
        ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")

        self._apply_rliable_style(
            ax,
            xlabel="Spatial Sensor Resolution",
            ylabel=f"{METRIC_LABELS.get(metric, metric)}",
            legend=True,
        )

        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        save_path = os.path.join(
            self.plot_dir, f"{job_id}_resolution_sweep.{FILE_TYPE}"
        )
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Saved resolution sweep plot to {save_path}")
        plt.close()

    # --- 8. Hardware Metrics ---
    def plot_hardware_metrics(self):
        """Plots GFLOPs and VRAM data extracted from the hardware table."""
        # Using numeric widths for accurate spatial distancing on the X-axis
        resolutions = [96, 128, 192, 384]
        labels = [
            r"$96 \times 64$",
            r"$128 \times 96$",
            r"$192 \times 128$",
            r"$384 \times 256$",
        ]

        # Data from LaTeX table
        data = {
            r"NatureCNN": {
                "gflops": [175.11, 353.93, 712.84, 2876.33],
                "vram": [1.25, 2.49, 4.98, 19.92],
            },
            r"DMRCNN": {
                "gflops": [47.11, 108.05, 236.07, 1053.09],
                "vram": [0.54, 1.12, 2.28, 9.37],
            },
            r"FLEET (Ours)": {
                "gflops": [83.28, 83.28, 83.28, 83.28],
                "vram": [4.09, 4.09, 4.09, 4.09],
            },
        }

        models = list(data.keys())
        colors = self._get_colors(models)

        # Helper function to plot individual metrics
        def _plot_metric(metric_key, ylabel, filename):
            fig, ax = plt.subplots(figsize=FIG_SIZE_DEFAULT)

            for model in models:
                ax.plot(
                    resolutions,
                    data[model][metric_key],
                    marker="o",
                    linewidth=2,
                    label=model,
                    color=colors.get(model, None),
                )

            ax.set_xticks(resolutions)
            ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")

            self._apply_rliable_style(
                ax,
                xlabel="Spatial Sensor Resolution",
                ylabel=ylabel,
                legend=True,
            )

            ax.set_yscale("log")
            ax.legend(fontsize="small")

            # Ensure tick labels rotate correctly after style application
            plt.setp(
                ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor"
            )

            save_path = os.path.join(self.plot_dir, filename)
            plt.savefig(save_path, bbox_inches="tight")
            print(f"Saved {metric_key} plot to {save_path}")
            plt.close()

        # Generate both plots
        _plot_metric("gflops", "GFLOPs", f"hardware_gflops.{FILE_TYPE}")
        _plot_metric("vram", "VRAM [GB]", f"hardware_vram.{FILE_TYPE}")


# --- CLI Commands ---


@app.command()
def fetch(job_id: str = typer.Option(None, help="Specific Job ID or None for all")):
    """Downloads data from WandB and caches it locally."""
    loader = DataLoader(CACHE_DIR)
    targets = [j for j in JOBS if j.id == job_id] if job_id else JOBS

    for job in targets:
        loader.fetch_wandb_data(job, force_refresh=True)


@app.command()
def plot(
    job_id: str = typer.Option(None, help="Specific Job ID"),
    step_interval: int = typer.Option(
        100000, help="Step interval for x-axis alignment"
    ),
    legend: bool = typer.Option(True, help="Show legend in the plot"),
):
    """
    Standard Plot: IQM over Environment Steps.
    """
    loader = DataLoader(CACHE_DIR)
    viz = Visualizer(PLOT_DIR)
    targets = [j for j in JOBS if j.id == job_id] if job_id else JOBS

    for job in targets:
        df = loader.fetch_wandb_data(job)
        for metric in job.metrics:
            print(f"Plotting IQM for {job.id} - {metric}...")
            viz.plot_iqm_over_steps(
                df, metric, job.id, step_interval=step_interval, show_legend=legend
            )


@app.command()
def plot_advanced(
    job_id: str = typer.Option(None, help="Specific Job ID"),
    # Configuration Params
    threshold: float = typer.Option(None, help="Threshold for Time-to-Threshold plot"),
    optimality_target: float = typer.Option(
        None, help="Max possible score for Optimality Gap"
    ),
    baseline: str = typer.Option(
        None, help="Baseline run name for Probability of Improvement"
    ),
    # Toggles
    gap: bool = typer.Option(False, "--gap", help="Plot Optimality Gap"),
    prob: bool = typer.Option(False, "--prob", help="Plot Probability of Improvement"),
    ttt: bool = typer.Option(False, "--ttt", help="Plot Time to Threshold"),
    profile: bool = typer.Option(False, "--profile", help="Plot Performance Profile"),
):
    """
    Advanced Metrics: Select specific metrics to plot using flags (e.g. --gap --profile).
    """
    loader = DataLoader(CACHE_DIR)
    viz = Visualizer(PLOT_DIR)
    targets = [j for j in JOBS if j.id == job_id] if job_id else JOBS

    if not any([gap, prob, ttt, profile]):
        print(
            "No advanced metric flags provided. Use --gap, --prob, --ttt, or --profile."
        )
        return

    for job in targets:
        df = loader.fetch_wandb_data(job)
        for metric in job.metrics:
            print(f"Processing advanced metrics for {job.id}...")

            if gap:
                viz.plot_optimality_gap(df, metric, job.id, optimality_target)

            if prob:
                viz.plot_prob_improvement(df, metric, job.id, baseline_algo=baseline)

            if ttt:
                if threshold is None:
                    print(
                        f"Skipping Time-to-Threshold for {job.id}: --threshold is required."
                    )
                else:
                    viz.plot_time_to_threshold(df, metric, job.id, threshold)

            if profile:
                viz.plot_performance_profile(df, metric, job.id)


@app.command()
def plot_all(
    job_id: str = typer.Option(None, help="Specific Job ID"),
    # IQM Params
    step_interval: int = typer.Option(50000, help="Step interval for IQM plot"),
    legend: bool = typer.Option(True, help="Show legend"),
    # Advanced Params
    threshold: float = typer.Option(None, help="Threshold for Time-to-Threshold plot"),
    optimality_target: float = typer.Option(
        None, help="Max possible score for Optimality Gap"
    ),
    baseline: str = typer.Option(
        None, help="Baseline run name for Probability of Improvement"
    ),
):
    """
    Generates ALL plots: Standard IQM + Optimality Gap + Prob Improvement + Time-to-Threshold + Profile.
    """
    loader = DataLoader(CACHE_DIR)
    viz = Visualizer(PLOT_DIR)
    targets = [j for j in JOBS if j.id == job_id] if job_id else JOBS

    for job in targets:
        df = loader.fetch_wandb_data(job)
        for metric in job.metrics:
            print(f"--- Generating ALL plots for {job.id} / {metric} ---")

            # 1. Standard IQM
            viz.plot_iqm_over_steps(
                df, metric, job.id, step_interval=step_interval, show_legend=legend
            )

            # 2. Optimality Gap
            viz.plot_optimality_gap(df, metric, job.id, optimality_target)

            # 3. Probability of Improvement
            viz.plot_prob_improvement(df, metric, job.id, baseline_algo=baseline)

            # 4. Time to Threshold
            if threshold:
                viz.plot_time_to_threshold(df, metric, job.id, threshold)
            else:
                print("Skipping Time-to-Threshold: No --threshold provided.")

            # 5. Performance Profile
            viz.plot_performance_profile(df, metric, job.id)


@app.command()
def plot_sweep(
    job_id: str = typer.Option(None, help="Specific Job ID"),
    param: str = typer.Option(..., help="Name of the parameter (e.g. 'dt')"),
    source: str = typer.Option("config", help="'config' or 'regex'"),
    regex: str = typer.Option(
        None, help="Regex pattern if source is 'regex' (e.g. 'dt=([\d\.]+)')"
    ),
    series_regex: str = typer.Option(
        None, help="Regex to group lines. Captures the label."
    ),
    series_map: List[str] = typer.Option(
        None, help="Mapping for series labels in RAW=PRETTY format."
    ),
    xlabel: str = typer.Option(None, help="Custom label for x-axis"),
    reverse: bool = typer.Option(False, "--reverse", help="Reverse x-axis direction"),
):
    """
    Plots IQM scores against a hyperparameter.
    """
    loader = DataLoader(CACHE_DIR)
    viz = Visualizer(PLOT_DIR)
    targets = [j for j in JOBS if j.id == job_id] if job_id else JOBS

    # Parse the series mapping list into a dictionary
    mapping_dict = {}
    if series_map:
        for item in series_map:
            if "=" in item:
                k, v = item.split("=", 1)
                mapping_dict[k.strip()] = v.strip()

    for job in targets:
        df = loader.fetch_wandb_data(job)
        for metric in job.metrics:
            print(f"Plotting Sweep {param} for {job.id}...")
            viz.plot_hyperparam_sweep(
                df,
                metric,
                job.id,
                param_name=param,
                param_source=source,
                param_regex=regex,
                series_regex=series_regex,
                series_mapping=mapping_dict,
                xlabel=xlabel,
                reverse_xaxis=reverse,
            )


@app.command()
def analyze_convergence(job_id: str = typer.Option(None)):
    """Calculates convergence points for runs."""
    loader = DataLoader(CACHE_DIR)
    targets = [j for j in JOBS if j.id == job_id] if job_id else JOBS
    analyzer = ConvergenceAnalyzer()

    results = []
    for job in targets:
        df = loader.fetch_wandb_data(job)
        for metric in job.metrics:
            for run_id, run_data in df.groupby("run_id"):
                run_data = run_data.sort_values("global_step").dropna(subset=[metric])
                if len(run_data) < 10:
                    continue

                series = run_data[metric].values
                conv_idx = analyzer.calculate_robust_convergence(series)
                conv_step = run_data.iloc[conv_idx]["global_step"]
                conv_val = run_data.iloc[conv_idx][metric]

                results.append(
                    {
                        "Job": job.id,
                        "Group": run_data["run_group"].iloc[0],
                        "RunID": run_id,
                        "Metric": metric,
                        "ConvergenceStep": conv_step,
                        "ConvergenceValue": conv_val,
                    }
                )

    res_df = pd.DataFrame(results)
    res_path = os.path.join(PLOT_DIR, "convergence_report.csv")
    res_df.to_csv(res_path, index=False)
    print(f"Convergence analysis saved to {res_path}")


@app.command()
def calculate_relative_improvement(
    job_id: str = typer.Option(..., help="Specific Job ID"),
    baseline: str = typer.Option(
        ..., help="Exact name of the run group to use as baseline"
    ),
):
    """
    Calculates relative IQM improvement at the highest shared global step.
    """
    loader = DataLoader(CACHE_DIR)
    viz = Visualizer(PLOT_DIR)

    # Find the job
    job = next((j for j in JOBS if j.id == job_id), None)
    if not job:
        print(f"Job ID {job_id} not found in configuration.")
        return

    df = loader.fetch_wandb_data(job)

    for metric in job.metrics:
        print(f"Calculating relative improvement for {metric}...")
        viz.save_relative_improvement(df, metric, job.id, baseline_group=baseline)


@app.command()
def plot_resolutions(job_id: str = typer.Option("Resolution", help="Specific Job ID")):
    """
    Custom plot specifically for the Resolution job.
    Maps known run groups to exact image dimensions on the X-axis.
    """
    loader = DataLoader(CACHE_DIR)
    viz = Visualizer(PLOT_DIR)
    targets = [j for j in JOBS if j.id == job_id]

    if not targets:
        print(f"Job ID '{job_id}' not found.")
        return

    for job in targets:
        df = loader.fetch_wandb_data(job)
        for metric in job.metrics:
            print(f"Plotting Resolution Sweep for {job.id} - {metric}...")
            viz.plot_resolution_sweep(df, metric, job.id)


@app.command()
def plot_hardware():
    """
    Plots the GFLOPs and VRAM hardware metrics for NatureCNN, DMRCNN, and FLEET.
    """
    viz = Visualizer(PLOT_DIR)
    print("Plotting Hardware Metrics (GFLOPs and VRAM)...")
    viz.plot_hardware_metrics()


if __name__ == "__main__":
    app()
