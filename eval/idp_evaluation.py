import os
import re
from dataclasses import dataclass, field
from typing import Dict, List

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
from tqdm import tqdm

"""
RL Evaluation & Visualization Pipeline (IQM Only)
=================================================
"""

# --- Configuration & Constants ---
CM = 1 / 2.54
TEXT_WIDTH = 15.74776 * CM
FIG_SIZE_DEFAULT = (TEXT_WIDTH, 3.5)
FILE_TYPE = "svg"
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
    config_keys: List[str] = field(default_factory=list)
    # Maps run_group name to its specific k factor. Defaults to 1.0 if omitted.
    k_factors: Dict[str, float] = field(default_factory=dict)


# --- User Config (Edit this) ---
PERFORMANCE_METRICS = ["eval/ep_rew_mean"]

JOBS = [
    EvaluationJob(
        id="FrequencyExp",
        wandb_project="EC-PendelEnv-Fixed",
        run_whitelist=[
            "dt=0.05-Baseline-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.01-FS_E=5-Physic-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.01-FS_ACC=5-#MB=16-#Steps=512-Sensor-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.01-#MB=80-#Steps=2560-Control-FLEET-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
        k_factors={
            "dt=0.05-Baseline-FLEET-Event-Camera-PPO_LR(0.0003)": 5.0,
            "dt=0.01-FS_E=5-Physic-FLEET-Event-Camera-PPO_LR(0.0003)": 5.0,
            "dt=0.01-FS_ACC=5-#MB=16-#Steps=512-Sensor-FLEET-Event-Camera-PPO_LR(0.0003)": 5.0,
            "dt=0.01-#MB=80-#Steps=2560-Control-FLEET-Event-Camera-PPO_LR(0.0003)": 1.0,
        },
    ),
    EvaluationJob(
        id="FrequencyExp2",
        wandb_project="EC-PendelEnv-Fixed",
        run_whitelist=[
            "dt=0.01-#MB=80-#Steps=2560-Control-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.005-FS_E=2-#MB=80-#Steps=2560-Physic-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.005-FS_ACC=2-#MB=80-#Steps=2560-Sensor-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.005-#MB=160-#Steps=5120-Control-FLEET-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
        k_factors={
            "dt=0.01-#MB=80-#Steps=2560-Control-FLEET-Event-Camera-PPO_LR(0.0003)": 2.0,
            "dt=0.005-FS_E=2-#MB=80-#Steps=2560-Physic-FLEET-Event-Camera-PPO_LR(0.0003)": 2.0,
            "dt=0.005-FS_ACC=2-#MB=80-#Steps=2560-Sensor-FLEET-Event-Camera-PPO_LR(0.0003)": 2.0,
            "dt=0.005-#MB=160-#Steps=5120-Control-FLEET-Event-Camera-PPO_LR(0.0003)": 1.0,
        },
    ),
    EvaluationJob(
        id="FrequencyExp3",
        wandb_project="EC-PendelEnv-Fixed",
        run_whitelist=[
            "dt=0.01-#MB=80-#Steps=2560-Control-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.001-FS_E=10-#MB=80-#Steps=2560-Physic-FLEET-Event-Camera-PPO_LR(0.0003)",
            "dt=0.001-FS_ACC=10-#MB=80-#Steps=2560-Physic-FLEET-Event-Camera-PPO_LR(0.0003)",
        ],
        metrics=PERFORMANCE_METRICS,
        config_keys=["dt", "learning_rate"],
        k_factors={
            "dt=0.01-#MB=80-#Steps=2560-Control-FLEET-Event-Camera-PPO_LR(0.0003)": 1.0,
            "dt=0.001-FS_E=10-#MB=80-#Steps=2560-Physic-FLEET-Event-Camera-PPO_LR(0.0003)": 1.0,
            "dt=0.001-FS_ACC=10-#MB=80-#Steps=2560-Physic-FLEET-Event-Camera-PPO_LR(0.0003)": 1.0,
        },
    ),
]

LABEL_MAP = {
    "dt=0.05-Baseline-FLEET-Event-Camera-PPO_LR(0.0003)": r"Baseline I ($f_P=20$Hz, $f_S=20$Hz, $f_C=20$Hz)",
    "dt=0.01-FS_E=5-Physic-FLEET-Event-Camera-PPO_LR(0.0003)": r"Physics I ($f_P=100$Hz, $f_S=20$Hz, $f_C=20$Hz)",
    "dt=0.01-FS_ACC=5-#MB=16-#Steps=512-Sensor-FLEET-Event-Camera-PPO_LR(0.0003)": r"Sensor I ($f_P=100$Hz, $f_S=100$Hz, $f_C=20$Hz)",
    "dt=0.01-#MB=80-#Steps=2560-Control-FLEET-Event-Camera-PPO_LR(0.0003)": r"Control I ($f_P=100$Hz, $f_S=100$Hz, $f_C=100$Hz)",
    # "dt=0.01-#MB=80-#Steps=2560-Control-FLEET-Event-Camera-PPO_LR(0.0003)": r"Baseline ($f_P=100$Hz, $f_S=100$Hz, $f_C=100$Hz)",
    "dt=0.005-FS_E=2-#MB=80-#Steps=2560-Physic-FLEET-Event-Camera-PPO_LR(0.0003)": r"Physics II ($f_P=200$Hz, $f_S=100$Hz, $f_C=100$Hz)",
    "dt=0.005-FS_ACC=2-#MB=80-#Steps=2560-Sensor-FLEET-Event-Camera-PPO_LR(0.0003)": r"Sensor II ($f_P=200$Hz, $f_S=200$Hz, $f_C=100$Hz)",
    "dt=0.005-#MB=160-#Steps=5120-Control-FLEET-Event-Camera-PPO_LR(0.0003)": r"Control II ($f_P=200$Hz, $f_S=200$Hz, $f_C=200$Hz)",
    "dt=0.001-FS_E=10-#MB=80-#Steps=2560-Physic-FLEET-Event-Camera-PPO_LR(0.0003)": r"Physics III ($f_P=1000$Hz, $f_S=100$Hz, $f_C=100$Hz)",
    "dt=0.001-FS_ACC=10-#MB=80-#Steps=2560-Physic-FLEET-Event-Camera-PPO_LR(0.0003)": r"Sensor III ($f_P=1000$Hz, $f_S=1000$Hz, $f_C=100$Hz)",
}

LEGEND_ORDER = [
    r"Baseline I ($f_P=20$Hz, $f_S=20$Hz, $f_C=20$Hz)",
    r"Physics I ($f_P=100$Hz, $f_S=20$Hz, $f_C=20$Hz)",
    r"Sensor I ($f_P=100$Hz, $f_S=100$Hz, $f_C=20$Hz)",
    r"Control I ($f_P=100$Hz, $f_S=100$Hz, $f_C=100$Hz)",
    r"Baseline II ($f_P=100$Hz, $f_S=100$Hz, $f_C=100$Hz)",
    r"Physics II ($f_P=200$Hz, $f_S=100$Hz, $f_C=100$Hz)",
    r"Sensor II ($f_P=200$Hz, $f_S=200$Hz, $f_C=100$Hz)",
    r"Control II ($f_P=200$Hz, $f_S=200$Hz, $f_C=200$Hz)",
    r"Baseline III ($f_P=100$Hz, $f_S=100$Hz, $f_C=100$Hz)",
    r"Physics III ($f_P=1000$Hz, $f_S=100$Hz, $f_C=100$Hz)",
    r"Sensor III ($f_P=1000$Hz, $f_S=1000$Hz, $f_C=100$Hz)",
]

_palette = sns.color_palette("colorblind", n_colors=10)
COLOR_MAP = {
    r"Baseline I ($f_P=20$Hz, $f_S=20$Hz, $f_C=20$Hz)": _palette[0],
    r"Physics I ($f_P=100$Hz, $f_S=20$Hz, $f_C=20$Hz)": _palette[1],
    r"Sensor I ($f_P=100$Hz, $f_S=100$Hz, $f_C=20$Hz)": _palette[2],
    r"Control I ($f_P=100$Hz, $f_S=100$Hz, $f_C=100$Hz)": _palette[3],
    r"Baseline II ($f_P=100$Hz, $f_S=100$Hz, $f_C=100$Hz)": _palette[3],
    r"Physics II ($f_P=200$Hz, $f_S=100$Hz, $f_C=100$Hz)": _palette[4],
    r"Sensor II ($f_P=200$Hz, $f_S=200$Hz, $f_C=100$Hz)": _palette[5],
    r"Control II ($f_P=200$Hz, $f_S=200$Hz, $f_C=200$Hz)": _palette[6],
    r"Baseline III ($f_P=100$Hz, $f_S=100$Hz, $f_C=100$Hz)": _palette[6],
    r"Physics III ($f_P=1000$Hz, $f_S=100$Hz, $f_C=100$Hz)": _palette[7],
    r"Sensor III ($f_P=1000$Hz, $f_S=1000$Hz, $f_C=100$Hz)": _palette[8],
}

METRIC_LABELS = {
    "global_step": r"Environment Time [s]",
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
        cache_path = os.path.join(self.cache_dir, f"{job.id}.parquet")

        if os.path.exists(cache_path) and not force_refresh:
            print(f"Loading cached data for {job.id}...")
            return pd.read_parquet(cache_path)

        print(f"Fetching data from WandB for {job.id}...")
        api = wandb.Api()

        filters = {"state": "finished", "group": {"$in": job.run_whitelist}}
        runs = api.runs(job.wandb_project, filters)

        all_history = []
        fetch_metrics = ["global_step", "_step"] + job.metrics

        for run in tqdm(runs, desc="Processing runs"):
            base_name = self._extract_group_name(run.name)
            if base_name not in job.run_whitelist:
                continue

            cfg_vals = {
                k: self._get_nested_config(run.config, k) for k in job.config_keys
            }

            hist = pd.DataFrame([row for row in run.scan_history(keys=fetch_metrics)])
            hist["run_id"] = run.id
            hist["run_group"] = base_name
            for k, v in cfg_vals.items():
                hist[k] = v

            all_history.append(hist)

        if not all_history:
            raise ValueError(f"No runs found for job {job.id}")

        df = pd.concat(all_history)

        for col in ["global_step", "_step"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], downcast="integer")

        df.to_parquet(cache_path, index=False)
        return df

    @staticmethod
    def _extract_group_name(run_name: str) -> str:
        return re.sub(r"_s?\d+$", "", run_name)

    @staticmethod
    def _get_nested_config(config: dict, key_path: str, default=np.nan):
        keys = key_path.split(".")
        current = config
        for k in keys:
            if isinstance(current, dict) and k in current:
                current = current[k]
            else:
                return default
        return current


class Visualizer:
    def __init__(self, plot_dir):
        self.plot_dir = plot_dir
        os.makedirs(plot_dir, exist_ok=True)
        plt.rcParams["figure.autolayout"] = True

    def _save_stats(self, data: List[dict], filename: str):
        df = pd.DataFrame(data)
        path = os.path.join(self.plot_dir, filename)
        df.to_csv(path, index=False)
        print(f"Saved stats to {path}")

    def _get_colors(self, algorithms: List[str]):
        colors = {}
        fallback = sns.color_palette("colorblind", n_colors=10)
        for i, algo in enumerate(algorithms):
            colors[algo] = COLOR_MAP.get(algo, fallback[i % len(fallback)])
        return colors

    def _apply_rliable_style(self, ax, xlabel, ylabel, legend=False):
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_linewidth(2)
        ax.spines["bottom"].set_linewidth(2)

        ax.tick_params(length=0.1, width=0.1, labelsize="xx-large")
        ax.spines["left"].set_position(("outward", 10))
        ax.spines["bottom"].set_position(("outward", 10))

        ax.set_xlabel(xlabel, fontsize="xx-large")
        ax.set_ylabel(ylabel, fontsize="xx-large")
        ax.grid(True, alpha=0.2)

        if legend:
            ax.legend(fontsize="x-large")

        return ax

    def plot_iqm_over_steps(
        self,
        df: pd.DataFrame,
        job: EvaluationJob,
        metric: str,
        step_interval: int = 100000,
        show_legend: bool = True,
    ):
        # 1. Prepare X-Axis
        max_step = 0
        groups = df["run_group"].unique()

        # Calculate the true max step across all groups after applying k factors
        for group in groups:
            k_factor = job.k_factors.get(group, 1.0)
            group_max = df[df["run_group"] == group]["global_step"].max() * k_factor
            if group_max > max_step:
                max_step = group_max

        common_steps = np.arange(step_interval, max_step + step_interval, step_interval)
        if len(common_steps) < 2:
            common_steps = np.linspace(0, max_step, 200)

        # 2. Interpolate Data
        score_dict = {}

        for group in groups:
            group_df = df[df["run_group"] == group]
            run_ids = group_df["run_id"].unique()
            k_factor = job.k_factors.get(group, 1.0)

            interp_runs = []
            for r_id in run_ids:
                run_data = group_df[group_df["run_id"] == r_id].sort_values(
                    "global_step"
                )
                run_data = run_data.dropna(subset=[metric])
                if run_data.empty:
                    continue

                # Apply the k factor directly to the global_step for this group
                adjusted_steps = run_data["global_step"] * k_factor

                y_interp = np.interp(common_steps, adjusted_steps, run_data[metric])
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
        display_iqm_scores = {LABEL_MAP.get(k, k): v for k, v in iqm_scores.items()}
        display_iqm_cis = {LABEL_MAP.get(k, k): v for k, v in iqm_cis.items()}

        sorted_algos = sorted(
            display_iqm_scores.keys(),
            key=lambda x: (
                LEGEND_ORDER.index(x) if x in LEGEND_ORDER else float("inf"),
                x,
            ),
        )

        final_colors = self._get_colors(sorted_algos)

        # 5. Save Stats
        export_data = []
        for algo in sorted_algos:
            scores = display_iqm_scores[algo]
            cis = display_iqm_cis[algo]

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

        csv_filename = f"{job.id}_{metric.replace('/', '_')}_stats.csv"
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

        ticks = [i * 2000000 for i in range(6)]
        ax.set_xticks(ticks)

        # Format the x-axis to scientific notation (e.g., 1x10^4)
        labels = ["$0$"] + [f"${i}e4$" for i in range(1, 6)]
        ax.set_xticklabels(labels)

        if not show_legend:
            legend = ax.get_legend()
            if legend:
                legend.remove()
        else:
            ax.legend(loc="upper left", frameon=True, fontsize="small")

        plot_filename = f"{job.id}_{metric.replace('/', '_')}.{FILE_TYPE}"
        save_path = os.path.join(self.plot_dir, plot_filename)
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Saved plot to {save_path}")
        plt.close()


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
    Standard Plot: IQM over Environment Steps with k-factor adjustments.
    """
    loader = DataLoader(CACHE_DIR)
    viz = Visualizer(PLOT_DIR)
    targets = [j for j in JOBS if j.id == job_id] if job_id else JOBS

    for job in targets:
        df = loader.fetch_wandb_data(job)
        for metric in job.metrics:
            print(f"Plotting IQM for {job.id} - {metric}...")
            viz.plot_iqm_over_steps(
                df, job, metric, step_interval=step_interval, show_legend=legend
            )


if __name__ == "__main__":
    app()
