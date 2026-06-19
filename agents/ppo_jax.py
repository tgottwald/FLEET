import os

# MuJoCo rendering
os.environ["MUJOCO_GL"] = "egl"

import dataclasses
import pathlib
import random
import time
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import Any, Callable, List

import distrax
import flax
import flax.linen as nn
import gymnasium as gym
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import orbax.checkpoint as ocp
import tyro
from flax.core import FrozenDict, freeze
from flax.training.train_state import TrainState
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from agents.eval.eval_ppo import evaluate_episode
from agents.feature_extractors.configs import *
from agents.feature_extractors.factory import make_fe
from envs.vector_observations_wrapper import NormalizeObservation, TransformObservation
from envs.vector_reward_wrappers import NormalizeReward, TransformReward
from utils.batch_optimization import optimize_set_obs
from utils.get_wandb_names import get_wandb_names
from utils.latent_vis import (
    categorize_latents,
    plot_all_latents_grid,
    plot_latent_decomposition,
)
from utils.make_env import (
    get_step_limit,
    get_width_height_delta,
    make_env,
    modify_gamma,
)
from utils.memory_estimate import estimate_memory_usage


@partial(jax.jit, static_argnames=("num_splits",))
def split_key(key, num_splits):
    return jax.random.split(key, num_splits)


def recursive_merge(d1, d2):
    """
    Recursively merges dict d2 into d1.
    Used to combine Actor/Critic params (from standard init)
    with Decoder params (from aux init).
    """
    if isinstance(d1, FrozenDict):
        d1 = flax.core.unfreeze(d1)
    if isinstance(d2, FrozenDict):
        d2 = flax.core.unfreeze(d2)

    for k, v in d2.items():
        if k in d1 and isinstance(d1[k], dict) and isinstance(v, dict):
            d1[k] = recursive_merge(d1[k], v)
        else:
            d1[k] = v

    return d1


def default_fe_args() -> "FeatureExtractorArgs":
    return FeatureExtractorArgs(
        default=OneFEConfig(kind="identity"),
        per_sensor=PerSensorFEConfig(
            state=OneFEConfig(kind="flat"),
            rgb=OneFEConfig(kind="dead_end"),
            events=OneFEConfig(
                kind="fleet",
                fleet=FLEETFEConfig(
                    input_height=0,  # Set at runtime
                    input_width=0,  # Set at runtime
                    input_delta_t=0.0,  # Set at runtime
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
            ),
        ),
    )


@dataclass
class EnvWrapperArgs:
    """Configuration for environment wrappers"""

    mujoco_dt: float | None = 0.01
    """If set, overrides the timestep of MuJoCo environments."""
    mujoco_render_width: int | None = None
    """the width of the MuJoCo renderings (if applicable)"""
    mujoco_render_height: int | None = None
    """the height of the MuJoCo renderings (if applicable)"""


@dataclass
class EventStreamConverterArgs:
    converter_type: str = "stratified_sampling"
    num_temporal_bins: int = 5
    max_length: int = 2048


@dataclass
class Args:
    # ------------------- #
    # Experiment tracking #
    # ------------------- #
    exp_name: str = "dt=0.05-FLEET-Event-Camera-PPO"  # "EC-InvertedDoublePendulum-v5"
    """the name of this experiment"""
    seed: int | None = 42
    """seed of the experiment"""
    track: bool = True
    """if toggled, this experiment will be tracked with Weights and Biases"""
    wandb_project_name: str = "EC-Debug"
    """the wandb's project name"""
    wandb_entity: str = "tristan-gottwald"
    """the entity (team) of wandb's project"""
    wandb_group_name: str | None = None
    """the group name of wandb's project"""

    # --------------------------- #
    # Environment & Preprocessing #
    # --------------------------- #
    # Environment
    env_id: str = "EventCarEnv-Racing-Event-Camera-Long-v1"
    """the id of the environment"""
    num_envs: int = 10
    """the number of parallel game environments"""
    use_async: bool = False
    """if toggled, use asynchronous environment execution"""
    max_episode_steps: int | None = None
    """the maximum number of steps per episode"""
    norm_observations: bool = False
    """Toggles observation normalization"""
    # Observation preprocessing
    env_wrapper_args: EnvWrapperArgs = field(default_factory=EnvWrapperArgs)
    """General arguments for environment wrappers"""
    event_converter_args: EventStreamConverterArgs = field(
        default_factory=EventStreamConverterArgs
    )
    """the event stream converter arguments"""

    # -------------------- #
    # Network Architecture #
    # -------------------- #
    # Feature Extractor
    fe_args: FeatureExtractorArgs = field(default_factory=default_fe_args)
    """feature extractor arguments"""
    # Actor & Critic
    hidden_dim_critic: tuple[int, ...] = (256, 256)
    """the hidden dimension of the critic network"""
    hidden_dim_actor: tuple[int, ...] = (256, 256)
    """the hidden dimension of the actor network"""

    # ------------------- #
    # PPO Hyperparameters #
    # ------------------- #
    # Training loop
    total_timesteps: int = 1000000
    """total timesteps of the experiments"""
    num_steps: int = 512
    """the number of steps to run in each environment per policy rollout"""

    # Optimization
    learning_rate: float = 3e-4
    """the learning rate of the optimizer"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    num_minibatches: int = 16
    """the number of mini-batches"""
    update_epochs: int = 10
    """the K epochs to update the policy"""

    # PPO specific
    gamma: float = 0.99
    """the discount factor gamma"""
    adaptive_gamma: bool = True
    """Toggles adaptive gamma based on environment step limit"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    adaptive_gae_lambda: bool = True
    """Toggles adaptive GAE lambda based on environment step limit"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.2
    """the surrogate clipping coefficient"""
    clip_vloss: bool = False
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.001
    """coefficient of the entropy"""
    vf_coef: float = 0.5
    """coefficient of the value function"""
    fe_aux_loss_coef: float = 0.0
    """coefficient of the feature extractor auxiliary loss"""

    # ---------- #
    # Evaluation #
    # ---------- #
    eval_determistic: bool = False
    """whether to use deterministic actions during evaluation"""
    eval_frequency: int = 100000
    """the frequency of evaluation (in number of iterations)"""
    eval_episodes: int = 10
    """the number of evaluation episodes"""
    capture_video: bool = True
    """if toggled, the evaluation episodes will be recorded as videos"""
    capture_raw_events: bool = False
    """if toggled, raw event observations will be saved during evaluation"""
    eval_plot_all_latents: bool = False
    """if toggled, all latents will be visualized"""
    capture_camera: bool = False
    """if toggled, rgb camera observations will be saved during evaluation"""
    capture_event_camera: bool = False
    """if toggled, rgb camera observations will be saved during evaluation"""
    eval_save_latent_info: bool = False
    """if toggled, attn weights for latent assignment will be saved during evaluation"""
    eval_video_frequency: int = 1
    """the frequency of evaluation video"""

    # ------------- #
    # Checkpointing #
    # ------------- #
    save_checkpoint: bool = False
    """whether to save a checkpoint after training"""
    checkpoint_base_dir: str = "checkpoints"
    """base directory to save checkpoints. Final path: {checkpoint_base_dir}/{group_name}/{run_name}"""
    eval_only: bool = False
    """whether to only evaluate the agent using a loaded checkpoint"""
    load_checkpoint_path: str | None = None
    """path to the checkpoint to load for evaluation or resuming"""

    # ----------------- #
    # Runtime variables #
    # ----------------- #
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""


class Agent(nn.Module):
    fe_constructor: Callable[[], nn.Module]
    hidden_dim_critic: List[int]
    hidden_dim_actor: List[int]
    action_dim: int
    std: float = np.sqrt(2)
    bias_const: float = 0.0

    def setup(self):
        self.fe = self.fe_constructor()

    def get_aux_loss(self, x, rng, **kwargs):
        return self.fe.get_aux_loss(x, rng=rng, **kwargs)

    @nn.compact
    def __call__(self, x, key):
        x = self.fe(x, rng=key)
        # Actor

        # Actor Feature Extractor
        # Do not update shared feature extractor with actor gradients
        a_hidden = jax.lax.stop_gradient(x)

        # Actor Network
        for dim in self.hidden_dim_actor:
            a_hidden = nn.Dense(
                dim,
                kernel_init=nn.initializers.orthogonal(self.std),
                bias_init=nn.initializers.constant(self.bias_const),
            )(a_hidden)
            a_hidden = nn.tanh(a_hidden)

        a_mean = nn.Dense(
            self.action_dim,
            kernel_init=nn.initializers.orthogonal(0.01),
            bias_init=nn.initializers.constant(self.bias_const),
        )(a_hidden)

        a_logstd = self.param(
            "logstd",
            nn.initializers.zeros,
            (1, self.action_dim),
        )
        # Critic

        # Critic Feature Extractor
        v = x

        # Critic Network
        for dim in self.hidden_dim_critic:
            v = nn.Dense(
                dim,
                kernel_init=nn.initializers.orthogonal(self.std),
                bias_init=nn.initializers.constant(self.bias_const),
            )(v)
            v = nn.tanh(v)
        v = nn.Dense(
            1,
            kernel_init=nn.initializers.orthogonal(1.0),
            bias_init=nn.initializers.constant(self.bias_const),
        )(v)

        return (
            distrax.Normal(
                loc=a_mean,
                scale=jnp.exp(a_logstd),
            ),
            v.squeeze(axis=-1),
        )


class PPOTrainState(TrainState):
    extra_variables: FrozenDict[str, Any] = dataclasses.field(
        default_factory=lambda: freeze({})
    )


def run_evaluation(
    global_step: int,
    agent_state: TrainState,
    eval_envs: gym.vector.VectorEnv,
    writer: SummaryWriter,
    args: Args,
    get_eval_action: Callable,
    eval_auc: float,
    capture_video: bool,
) -> float:
    """Runs evaluation episodes, logs metrics, and renders visuals."""
    if args.norm_observations:
        eval_envs.set_attr("_update_running_mean", False)

    metrics, vis = evaluate_episode(
        eval_envs,
        args.eval_episodes,
        agent_state,
        get_eval_action,
        is_idp=("InvertedDoublePendulum" in args.env_id),
        is_event_obs=("Event" in args.env_id or "EC" in args.env_id)
        and args.fe_args.per_sensor.events.kind not in ["eVAE", "evae"],
        capture_video=capture_video,
        capture_raw_events=args.capture_raw_events,
        capture_camera=args.capture_camera,
        capture_event_camera=args.capture_event_camera,
        capture_attn_weights=(
            args.fe_args.per_sensor.events.kind in ["fleet"]
            and args.fe_args.per_sensor.events.fleet.sow_attn_weights
        ),
        save_latent_info=args.eval_save_latent_info,
    )

    # 1. Log Basic Metrics
    episodic_returns = metrics["episodic_returns"]
    episode_lengths = metrics["episode_lengths"]
    ep_returns_mean = np.array(episodic_returns).mean()
    ep_returns_std = np.array(episodic_returns).std()
    eval_auc += np.array(episodic_returns).sum()

    print(
        f"------------------[{global_step}] Mean episodic returns: {ep_returns_mean:.2f} +- {ep_returns_std:.2f}------------------"
    )

    writer.add_scalar("eval/ep_rew_mean", ep_returns_mean, global_step)
    writer.add_scalar("eval/ep_rew_std", ep_returns_std, global_step)
    writer.add_scalar("eval/ep_len_mean", np.array(episode_lengths).mean(), global_step)
    writer.add_scalar("eval/auc", eval_auc, global_step)

    if len(episodic_returns) > 1:
        best_ep_idx = np.argmax(episodic_returns)
        writer.add_scalar(
            "eval/ep_rew_best", episodic_returns[best_ep_idx], global_step
        )
        writer.add_scalar("eval/ep_len_best", episode_lengths[best_ep_idx], global_step)

    # 2. Log Event & Sparsity Stats
    if "event_stats" in metrics:
        mean_events, std_events, max_events, min_events = metrics["event_stats"]
        writer.add_scalar("events/events_mean", mean_events, global_step)
        writer.add_scalar("events/events_std", std_events, global_step)
        writer.add_scalar("events/events_max", max_events, global_step)
        writer.add_scalar("events/events_min", min_events, global_step)

    if "sparsity_stats" in metrics:
        mean_sparsity, std_sparsity, max_sparsity, min_sparsity = metrics[
            "sparsity_stats"
        ]
        writer.add_scalar("events/sparsity_mean", mean_sparsity, global_step)
        writer.add_scalar("events/sparsity_std", std_sparsity, global_step)
        writer.add_scalar("events/sparsity_max", max_sparsity, global_step)
        writer.add_scalar("events/sparsity_min", min_sparsity, global_step)

    # 3. Log WandB Video Visualizations
    if args.track and capture_video:
        import wandb

        fps = eval_envs.metadata.get("render_fps", 30)

        for key in ["video", "saliency_maps", "camera", "event_camera"]:
            if key in vis:
                wandb.log(
                    {f"eval/{key}": wandb.Video(vis[key], fps=fps, format="gif")},
                    step=global_step,
                )

    # 4. Process and Plot Latent Decompositions
    if args.capture_raw_events and capture_video:
        raw_events_batch = vis["raw_events"]
        attn_weights_batch = vis["attn_weights"]

        # Pick a frame from the middle of the episode
        step_idx = len(raw_events_batch) // 2
        events_frame = raw_events_batch[step_idx]
        attn_frame = np.mean(attn_weights_batch[step_idx], axis=0)

        # Filter out padded events (-1 timestamp)
        valid_mask = events_frame[..., 0] >= 0
        valid_events = events_frame[valid_mask]
        valid_attn = attn_frame[:, valid_mask.squeeze(0)]

        if len(valid_events) > 0:
            if args.eval_plot_all_latents:
                fig = plot_all_latents_grid(valid_events, valid_attn)
            else:
                feature_idxs, noise_idxs = categorize_latents(valid_events, valid_attn)
                fig = plot_latent_decomposition(
                    valid_events, valid_attn, feature_idxs, noise_idxs
                )

            if args.track:
                wandb.log(
                    {"eval/latent_spatial_decomp": wandb.Image(fig)}, step=global_step
                )
            plt.close(fig)

    return eval_auc


if __name__ == "__main__":
    args = tyro.cli(Args)
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size

    if args.adaptive_gamma:
        max_episode_steps_ = args.max_episode_steps or get_step_limit(args.env_id)
        args.gamma = modify_gamma(args.env_id, args.gamma, max_episode_steps_)
        if args.adaptive_gae_lambda:
            args.gae_lambda = modify_gamma(
                args.env_id, args.gae_lambda, max_episode_steps_
            )

    if (
        args.fe_args.per_sensor.events.kind in ["fleet", "evae", "deepset"]
        or args.fe_args.default.kind in ["fleet", "evae", "deepset"]
    ) and args.event_converter_args.converter_type not in [
        "temporal_sampling",
        "stratified_sampling",
    ]:
        print(
            f"Warning: Using {args.fe_args.per_sensor.events.kind} or {args.fe_args.default.kind} requires stratified_sampling converter! Setting it now."
        )
        args.event_converter_args.converter_type = "stratified_sampling"

    if (
        args.fe_args.per_sensor.events.kind in ["nature_cnn", "impala_cnn", "dmr_cnn"]
        or args.fe_args.default.kind in ["nature_cnn", "impala_cnn", "dmr_cnn"]
    ) and args.event_converter_args.converter_type not in [
        "rvt",
        "rvt_tensor",
        "accumulated_frame",
    ]:
        print(
            f"Warning: Using {args.fe_args.per_sensor.events.kind} or {args.fe_args.default.kind} with {args.event_converter_args.converter_type} converter may lead to suboptimal performance. Consider using 'rvt', 'rvt_tensor' or 'accumulated_frame' converter. Defaulting to 'rvt'."
        )
        args.event_converter_args.converter_type = "rvt"

    if args.seed == None:
        args.seed = np.random.randint(2**32 - 1)
    else:
        if "SLURM_ARRAY_JOB_ID" in os.environ:
            args.seed += int(os.environ["SLURM_ARRAY_TASK_ID"])

    group_name, run_name, project_name = get_wandb_names(args)

    checkpointer = ocp.PyTreeCheckpointer()
    # Automatically generates: checkpoints/Group_Name/Run_Name
    ckpt_dir = pathlib.Path(args.checkpoint_base_dir) / str(group_name) / str(run_name)

    print(f"Running experiment: {group_name} as a part of {args.wandb_project_name}")

    if args.track:
        import wandb

        wandb.init(
            project=project_name,
            entity=args.wandb_entity,
            group=(
                (group_name if args.exp_name != "Dev" else "Dev")
                if args.wandb_group_name is None
                else args.wandb_group_name
            ),
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            dir="tmp",
        )
    writer = SummaryWriter(f"tmp/runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s"
        % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    if "SLURM_JOB_ID" in os.environ:
        print(
            f"SLURM Job ID: {os.environ['SLURM_JOB_ID']} | SLURM Array Job ID: {os.environ.get('SLURM_ARRAY_JOB_ID', 'N/A')}"
        )

    # TRY NOT TO MODIFY: Non-JAX seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    np_rng = np.random.default_rng(args.seed)

    # env setup
    wrapper_kwargs = {
        "mujoco_dt": args.env_wrapper_args.mujoco_dt,
        "mujoco_render_width": args.env_wrapper_args.mujoco_render_width,
        "mujoco_render_height": args.env_wrapper_args.mujoco_render_height,
        "evae": (
            args.fe_args.per_sensor.events.kind == "evae"
            or args.fe_args.default.kind == "evae"
        ),
    }

    # Remove all keys and values from wrapper_kwargs that are None
    wrapper_kwargs = {k: v for k, v in wrapper_kwargs.items() if v is not None}

    vector_env_cls = (
        gym.vector.AsyncVectorEnv if args.use_async else gym.vector.SyncVectorEnv
    )
    vector_env_kwargs = {}
    if args.use_async:
        vector_env_kwargs["shared_memory"] = (
            True  # Enable shared memory for async vector envs
        )

    envs = vector_env_cls(
        [
            make_env(
                args.env_id,
                args.seed + i,
                args.max_episode_steps,
                wrapper_kwargs=wrapper_kwargs,
                converter_kwargs=asdict(args.event_converter_args),
            )
            for i in range(args.num_envs)
        ],
        autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP,
        **vector_env_kwargs,
    )
    assert isinstance(
        envs.single_action_space, gym.spaces.Box
    ), "only continuous action space is supported"
    if args.norm_observations:
        envs = NormalizeObservation(envs)
        if isinstance(envs.single_observation_space, gym.spaces.Dict):
            envs = TransformObservation(
                envs,
                lambda obs: {k: np.clip(v, -10, 10) for k, v in obs.items()},
                envs.observation_space,
            )
        else:
            envs = TransformObservation(
                envs, lambda obs: np.clip(obs, -10, 10), envs.observation_space
            )
    # Normalize rewards only performs reward scaling, not shifting (only std is used)
    envs = NormalizeReward(envs, gamma=args.gamma)
    envs = TransformReward(envs, lambda reward: np.clip(reward, -10, 10))

    eval_envs = vector_env_cls(
        [
            make_env(
                args.env_id,
                args.seed + i,
                args.max_episode_steps,
                wrapper_kwargs=wrapper_kwargs,
                converter_kwargs=asdict(args.event_converter_args),
                eval_mode=True,
            )
            for i in range(1)
        ],
        autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP,
        **vector_env_kwargs,
    )
    if args.norm_observations:
        eval_envs = NormalizeObservation(eval_envs)
        if isinstance(eval_envs.single_observation_space, gym.spaces.Dict):
            eval_envs = TransformObservation(
                eval_envs,
                lambda obs: {k: np.clip(v, -10, 10) for k, v in obs.items()},
                eval_envs.observation_space,
            )
        else:
            eval_envs = TransformObservation(
                eval_envs,
                lambda obs: np.clip(obs, -10, 10),
                eval_envs.observation_space,
            )
    # Do not normalize rewards for eval envs

    print(
        f"Number of Iterations during training: {args.num_iterations} | Updates: {args.num_iterations * args.update_epochs * args.num_minibatches} | Batch size: {args.batch_size} | Mini-batch size: {args.minibatch_size}"
    )

    example_obs, _ = envs.reset(seed=args.seed)

    # JAX Seeding
    key = jax.random.PRNGKey(args.seed)
    key, agent_key, exploration_key = jax.random.split(key, 3)

    if (
        ("CarEnv" in args.env_id and "Event-Camera" in args.env_id)
        or "EC-InvertedDoublePendulum" in args.env_id
        or "RGB-InvertedDoublePendulum" in args.env_id
    ):
        max_event_width, max_event_height, delta_t_sim = get_width_height_delta(envs)
        print(
            f"Max event width: {max_event_width} | Max event height: {max_event_height} | Simulated delta t for events: {delta_t_sim}"
        )

    if (
        "CarEnv" in args.env_id and "Event-Camera" in args.env_id
    ) or "EC-InvertedDoublePendulum" in args.env_id:

        if args.fe_args.per_sensor.events.kind == "deepset":
            args.fe_args.per_sensor.events.deepset.input_height = max_event_height
            args.fe_args.per_sensor.events.deepset.input_width = max_event_width
            args.fe_args.per_sensor.events.deepset.input_delta_t = delta_t_sim

        if args.fe_args.default.kind == "deepset":
            args.fe_args.default.deepset.input_height = max_event_height
            args.fe_args.default.deepset.input_width = max_event_width
            args.fe_args.default.deepset.input_delta_t = delta_t_sim

        if args.fe_args.per_sensor.events.kind == "fleet":
            args.fe_args.per_sensor.events.fleet.input_height = max_event_height
            args.fe_args.per_sensor.events.fleet.input_width = max_event_width
            args.fe_args.per_sensor.events.fleet.input_delta_t = delta_t_sim

        if args.fe_args.default.kind == "fleet":
            args.fe_args.default.fleet.input_height = max_event_height
            args.fe_args.default.fleet.input_width = max_event_width
            args.fe_args.default.fleet.input_delta_t = delta_t_sim

        if args.fe_args.per_sensor.events.kind == "evae":
            args.fe_args.per_sensor.events.evae.input_height = max_event_height
            args.fe_args.per_sensor.events.evae.input_width = max_event_width
        if args.fe_args.default.kind == "evae":
            args.fe_args.default.evae.input_height = max_event_height
            args.fe_args.default.evae.input_width = max_event_width

    def create_optimizer(
        learning_rate: float,
        max_grad_norm: float,
        eps: float = 1e-5,
        anneal_lr: bool = False,
    ):
        if anneal_lr:
            # PyTorch version anneals lr in num_iterations loop but optimizer is called
            # update_epochs * num_minibatches times per iteration.
            # Use integer division to keep the lr the same during the entire iteration.
            updates_per_iteration = args.update_epochs * args.num_minibatches

            def schedule_fn(count):
                # Linear schedule
                iteration = count // updates_per_iteration
                frac = 1.0 - iteration / args.num_iterations
                return learning_rate * frac

            return optax.chain(
                optax.clip_by_global_norm(max_grad_norm),
                optax.inject_hyperparams(optax.adam)(schedule_fn, eps=eps),
            )
        else:
            return optax.chain(
                optax.clip_by_global_norm(max_grad_norm),
                optax.adam(learning_rate, eps=eps),
            )

    fe_constructor = partial(make_fe, fe_args=args.fe_args, example_obs=example_obs)

    agent = Agent(
        fe_constructor=fe_constructor,
        hidden_dim_critic=args.hidden_dim_critic,
        hidden_dim_actor=args.hidden_dim_actor,
        action_dim=np.prod(envs.single_action_space.shape),
    )

    variables = agent.init(agent_key, example_obs, agent_key)
    variables_dict = (
        variables.unfreeze() if isinstance(variables, FrozenDict) else dict(variables)
    )
    params = variables_dict.pop("params")

    # Handle Pretraining if eVAE is selected
    if args.fe_args.per_sensor.events.kind in ["evae"] or args.fe_args.default.kind in [
        "evae"
    ]:
        from agents.feature_extractors.models.evae import (
            collect_event_dataset,
            pretrain_evae_module,
        )

        key, pretrain_key = jax.random.split(key)

        # 1. Collect Data
        event_dataset = collect_event_dataset(envs, args)

        # 2. Train the Feature Extractor Module
        # We instantiate a raw FE module just for pretraining
        standalone_fe = fe_constructor()
        pretrained_fe_params = pretrain_evae_module(
            fe_module=standalone_fe,
            full_event_stream=event_dataset,
            rng=pretrain_key,
            learning_rate=args.learning_rate,
        )

        # 3. Inject Pretrained Params into the full Agent's parameter tree
        params["fe"] = recursive_merge(params["fe"], pretrained_fe_params)

    extra_variables = freeze(variables_dict)

    agent_state = PPOTrainState.create(
        apply_fn=agent.apply,
        params=params,
        tx=create_optimizer(
            args.learning_rate, args.max_grad_norm, eps=1e-5, anneal_lr=args.anneal_lr
        ),
        extra_variables=extra_variables,
    )

    estimate_memory_usage(
        {
            "agent": agent_state.params,
        }
    )

    # ALGO Logic: Storage setup
    if isinstance(envs.single_observation_space, gym.spaces.Dict):
        obs = {
            key: np.zeros(
                (args.num_steps, args.num_envs) + space.shape, dtype=space.dtype
            )
            for key, space in envs.single_observation_space.spaces.items()
        }
    else:
        obs = np.zeros(
            (args.num_steps, args.num_envs) + envs.single_observation_space.shape,
            dtype=envs.single_observation_space.dtype,
        )
    actions = np.zeros(
        (args.num_steps, args.num_envs) + envs.single_action_space.shape,
        dtype=envs.single_action_space.dtype,
    )
    logprobs = np.zeros((args.num_steps, args.num_envs), dtype=np.float32)
    rewards = np.zeros((args.num_steps, args.num_envs), dtype=np.float32)
    # NOTE: dones at i holds the information on whether the episode terminated/truncated when performing an action in state i-1 (easier to use with GAE)
    # dones = did the previous step terminate/truncate the episode
    dones = np.zeros((args.num_steps, args.num_envs), dtype=bool)
    masks = np.zeros((args.num_steps, args.num_envs), dtype=bool)
    values = np.zeros((args.num_steps, args.num_envs), dtype=np.float32)

    # Estimate buffer memory usage
    estimate_memory_usage(
        {
            "obs": obs,
            "actions": actions,
            "logprobs": logprobs,
            "rewards": rewards,
            "dones": dones,
            "values": values,
        }
    )

    @jax.jit
    def compute_gae(
        rewards: jnp.ndarray,
        values: jnp.ndarray,
        dones: jnp.ndarray,
        next_value: jnp.ndarray,
        next_done: jnp.ndarray,
        gamma: float,
    ):
        def gae_step(carry, inp):
            gae, next_value, next_done = carry
            reward, value, done = inp
            delta = reward + gamma * next_value * next_done - value
            gae = delta + gamma * args.gae_lambda * next_done * gae
            return (gae, value, done), gae

        rewards = rewards[::-1]
        values = values[::-1]
        dones = dones[::-1]

        init_gae = jnp.zeros_like(rewards[0])
        init_carry = (init_gae, next_value, next_done)

        _, advantages = jax.lax.scan(gae_step, init_carry, (rewards, values, dones))

        advantages = advantages[::-1]
        returns = advantages + values[::-1]

        return advantages, returns

    @jax.jit
    def get_value(key: jax.random.PRNGKey, agent_state: TrainState, obs: jnp.ndarray):
        variables = {"params": agent_state.params, **agent_state.extra_variables}
        _, value = agent.apply(variables, obs, key=key)
        return value

    @jax.jit
    def get_action_and_value(
        key: jax.random.PRNGKey, agent_state: TrainState, obs: jnp.ndarray
    ):
        appl_key, act_key = jax.random.split(key, 2)
        variables = {"params": agent_state.params, **agent_state.extra_variables}
        action_dists, value = agent.apply(variables, obs, key=appl_key)
        actions, log_prob = action_dists.sample_and_log_prob(seed=act_key)
        return actions, log_prob.sum(axis=-1), value

    @jax.jit
    def get_eval_action(
        key: jax.random.PRNGKey,
        agent_state: TrainState,
        obs: jnp.ndarray,
    ):
        key, appl_key = jax.random.split(key, 2)

        if (
            args.fe_args.per_sensor.events.kind in ["fleet"]
            and args.fe_args.per_sensor.events.fleet.sow_attn_weights
        ):
            return_attn_weights = True
        else:
            return_attn_weights = False

        if return_attn_weights:
            # Add mutable=['intermediates'] to extract the sown data
            # variables = {"params": agent_state.params["params"]}
            variables = {"params": agent_state.params, **agent_state.extra_variables}
            (action_dist, value), state_updates = agent.apply(
                variables, obs, key=appl_key, mutable=["intermediates"]
            )

            # Extract the weights (shape: [Batch, Heads, Latents, Events])
            # The exact path depends on your module hierarchy names
            attn_weights = state_updates["intermediates"]["fe"]["extractors_events"][
                "encoder_cross_attn"
            ]["MultiHeadDotProductAttention_0"]["attention_weights"][0]
        else:
            variables = {"params": agent_state.params, **agent_state.extra_variables}
            action_dist, value = agent_state.apply_fn(variables, obs, key=appl_key)
        if args.eval_determistic:
            action = action_dist.mean()
        else:
            key, act_key = jax.random.split(key)
            action, _ = action_dist.sample_and_log_prob(seed=act_key)

        if return_attn_weights:
            return action, key, attn_weights
        else:
            return action, key

    def get_action_stats_and_value(
        key: jax.random.PRNGKey,
        agent_params: TrainState,
        extra_variables: FrozenDict[str, Any],
        obs: jnp.ndarray,
        action: jnp.ndarray,
    ):
        # Directly use params because it is called from inside the loss function
        variables = {"params": agent_params, **extra_variables}
        action_dists, value = agent.apply(variables, obs, key=key)
        logprobs = action_dists.log_prob(action).sum(axis=-1)
        entropy = action_dists.entropy().sum(axis=-1)
        return logprobs, entropy, value

    def update_agent(
        key: jax.random.PRNGKey,
        agent_state: TrainState,
        obs: jnp.ndarray,
        action: jnp.ndarray,
        logprobs: jnp.ndarray,
        advantages: jnp.ndarray,
        returns: jnp.ndarray,
        values: jnp.ndarray,
    ):
        key, act_key, aux_loss_key = jax.random.split(key, 3)

        def ppo_loss_fn(params):
            new_logprobs, entropy, new_value = get_action_stats_and_value(
                act_key, params, agent_state.extra_variables, obs, action
            )
            logratio = new_logprobs - logprobs
            ratio = jnp.exp(logratio)

            if args.norm_adv:
                norm_advantages = (advantages - advantages.mean()) / (
                    advantages.std() + 1e-8
                )
            else:
                norm_advantages = advantages

            # Policy loss
            pg_loss1 = -norm_advantages * ratio
            pg_loss2 = -norm_advantages * jnp.clip(
                ratio, 1 - args.clip_coef, 1 + args.clip_coef
            )  # Clipped surrogate objective
            pg_loss = jnp.maximum(pg_loss1, pg_loss2).mean()

            if args.clip_vloss:
                v_loss_unclipped = (new_value - returns) ** 2
                v_clipped = values + jnp.clip(
                    new_value - values,
                    -args.clip_coef,
                    args.clip_coef,
                )
                v_loss_clipped = (v_clipped - returns) ** 2
                v_loss_max = jnp.maximum(v_loss_unclipped, v_loss_clipped)
                v_loss = 0.5 * v_loss_max.mean()
            else:
                v_loss = 0.5 * ((new_value - returns) ** 2).mean()  # L2 loss

            entropy_loss = entropy.mean()

            aux_loss = 0.0
            if args.fe_aux_loss_coef > 0.0:
                variables = {"params": params, **agent_state.extra_variables}
                aux_loss = agent.apply(
                    variables,
                    obs,
                    method=Agent.get_aux_loss,
                    rng=aux_loss_key,
                )
                aux_loss = aux_loss.mean()

            loss = (
                pg_loss
                - args.ent_coef * entropy_loss
                + v_loss * args.vf_coef
                + aux_loss * args.fe_aux_loss_coef
            )

            # Approximate KL divergence http://joschu.net/blog/kl-approx.html
            approx_kl = jnp.mean((ratio - 1) - logratio)
            clipfrac = jnp.mean(jnp.abs(ratio - 1.0) > args.clip_coef)

            return loss, (pg_loss, v_loss, entropy_loss, approx_kl, clipfrac)

        (loss, (pg_loss, v_loss, entropy_loss, approx_kl, clipfrac)), grads = (
            jax.value_and_grad(ppo_loss_fn, has_aux=True)(agent_state.params)
        )
        agent_state = agent_state.apply_gradients(grads=grads)
        return (
            key,
            agent_state,
            loss,
            pg_loss,
            v_loss,
            entropy_loss,
            approx_kl,
            clipfrac,
        )

    @jax.jit
    def update_epochs_compiled(
        key: jax.random.PRNGKey,
        agent_state: TrainState,
        b_obs,
        b_actions,
        b_logprobs,
        b_advantages,
        b_returns,
        b_values,
    ):
        def update_epoch(carry, _):
            key, agent_state = carry

            # 1. Deterministic Shuffle
            key, shuffle_key = jax.random.split(key)
            permutation = jax.random.permutation(shuffle_key, args.batch_size)

            def shuffle_and_reshape(x):
                # Apply permutation and reshape into (num_minibatches, minibatch_size, ...)
                shuffled = x[permutation]
                return shuffled.reshape(
                    (args.num_minibatches, args.minibatch_size) + x.shape[1:]
                )

            # Handle dictionary observations seamlessly via tree_map
            mb_obs = jax.tree_util.tree_map(shuffle_and_reshape, b_obs)
            mb_actions = shuffle_and_reshape(b_actions)
            mb_logprobs = shuffle_and_reshape(b_logprobs)
            mb_advantages = shuffle_and_reshape(b_advantages)
            mb_returns = shuffle_and_reshape(b_returns)
            mb_values = shuffle_and_reshape(b_values)

            def update_minibatch(carry, minibatch):
                key, agent_state = carry
                mb_o, mb_a, mb_lp, mb_adv, mb_ret, mb_val = minibatch

                (
                    key,
                    agent_state,
                    loss,
                    pg_loss,
                    v_loss,
                    entropy_loss,
                    approx_kl,
                    clipfrac,
                ) = update_agent(
                    key, agent_state, mb_o, mb_a, mb_lp, mb_adv, mb_ret, mb_val
                )

                metrics = (loss, pg_loss, v_loss, entropy_loss, approx_kl, clipfrac)
                return (key, agent_state), metrics

            # 2. Minibatch Loop (Scan)
            carry, epoch_metrics = jax.lax.scan(
                update_minibatch,
                (key, agent_state),
                (mb_obs, mb_actions, mb_logprobs, mb_advantages, mb_returns, mb_values),
            )
            return carry, epoch_metrics

        # 3. Epoch Loop (Scan)
        carry, all_metrics = jax.lax.scan(
            update_epoch, (key, agent_state), None, length=args.update_epochs
        )

        key, agent_state = carry
        mean_metrics = jax.tree_util.tree_map(jnp.mean, all_metrics)
        return key, agent_state, mean_metrics

    num_episodes = 0

    auc = 0.0
    eval_auc = 0.0

    global_step = 0
    next_eval_threshold = args.eval_frequency

    # Load Checkpoints
    actual_load_path = None
    if args.load_checkpoint_path is not None:
        actual_load_path = pathlib.Path(args.load_checkpoint_path)
    elif args.eval_only:
        # Automatically map to the dynamically generated run directory
        actual_load_path = ckpt_dir

    if actual_load_path is not None:
        if actual_load_path.exists():
            print(f"Loading checkpoint from {actual_load_path.absolute()}")
            target = {"agent_state": agent_state}

            if args.norm_observations:
                target["obs_rms"] = envs.get_attr("obs_rms")

            loaded_ckpt = checkpointer.restore(actual_load_path.absolute(), item=target)
            agent_state = loaded_ckpt["agent_state"]

            if args.norm_observations and "obs_rms" in loaded_ckpt:
                eval_envs.set_attr("obs_rms", loaded_ckpt["obs_rms"])
                envs.set_attr("obs_rms", loaded_ckpt["obs_rms"])
        else:
            print(
                f"Warning: Checkpoint path {actual_load_path.absolute()} does not exist."
            )
            if args.eval_only:
                print("Exiting because eval_only is True but no checkpoint was found.")
                envs.close()
                writer.close()
                exit(1)

    # Evaluation-Only Mode
    if args.eval_only:
        print("Running in Evaluation-Only Mode")
        _ = run_evaluation(
            global_step=global_step,
            agent_state=agent_state,
            eval_envs=eval_envs,
            writer=writer,
            args=args,
            get_eval_action=get_eval_action,
            eval_auc=eval_auc,
            capture_video=True,
        )
        envs.close()
        writer.close()
        exit(0)

    start_time = time.time()

    # TRY NOT TO MODIFY: start the game
    next_obs, _ = envs.reset(seed=args.seed)
    next_dones = np.zeros(args.num_envs, dtype=bool)
    next_masks = np.zeros(args.num_envs, dtype=bool)

    for iteration in tqdm(
        range(1, args.num_iterations + 1),
        desc="\033[1mTraining Progress",
        colour="green",
    ):
        for step in range(0, args.num_steps):
            key, rollout_key = split_key(key, 2)
            global_step += args.num_envs

            if isinstance(envs.single_observation_space, gym.spaces.Dict):
                for k in obs.keys():
                    obs[k][step] = next_obs[k]
            else:
                obs[step] = next_obs

            dones[step] = next_dones

            # ALGO LOGIC: action logic
            action, logprob, value = get_action_and_value(
                rollout_key, agent_state, next_obs
            )
            values[step] = value
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            action = np.asarray(action)
            action = np.clip(
                action,
                envs.single_action_space.low,
                envs.single_action_space.high,
            )
            next_obs, reward, terminations, truncations, infos = envs.step(action)

            # For simplicity do not bootstrap on time-limit truncation
            next_dones = np.logical_or(terminations, truncations)
            next_masks = np.logical_not(terminations)
            masks[step] = next_masks
            rewards[step] = reward

            if np.any(next_dones):
                dones_idxs = np.where(next_dones)[0]
                writer.add_scalar(
                    "charts/episodic_return",
                    infos["episode"]["r"][dones_idxs].mean(),
                    global_step,
                )
                writer.add_scalar(
                    "charts/episodic_length",
                    infos["episode"]["l"][dones_idxs].mean(),
                    global_step,
                )
                auc += infos["episode"]["r"][dones_idxs].sum()
                num_episodes += len(dones_idxs)

        # bootstrap value if not done
        key, value_key = split_key(key, 2)
        next_value = get_value(value_key, agent_state, next_obs)
        advantages, returns = compute_gae(
            rewards,
            values,
            masks,
            next_value,
            next_masks,
            args.gamma,
        )

        # flatten the batch
        if isinstance(envs.single_observation_space, gym.spaces.Dict):
            if any(k.endswith("_sets") for k in obs.keys()):
                optimized_obs = optimize_set_obs(obs)
            else:
                optimized_obs = obs
            b_obs = {
                key: val.reshape((-1,) + val.shape[2:])
                for key, val in optimized_obs.items()
            }
        else:
            b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        if isinstance(envs.single_observation_space, gym.spaces.Dict):
            b_obs = {k: v.astype(jnp.float32) for k, v in b_obs.items()}
        else:
            b_obs = b_obs.astype(jnp.float32)

        b_actions = b_actions.astype(jnp.float32)
        b_logprobs = b_logprobs.astype(jnp.float32)
        b_advantages = b_advantages.astype(jnp.float32)
        b_returns = b_returns.astype(jnp.float32)
        b_values = b_values.astype(jnp.float32)

        key, agent_state, mean_metrics = update_epochs_compiled(
            key,
            agent_state,
            b_obs,
            b_actions,
            b_logprobs,
            b_advantages,
            b_returns,
            b_values,
        )

        # Extract metrics (averaging across epochs and minibatches)
        (loss, pg_loss, v_loss, entropy_loss, approx_kl, clipfrac) = (
            jax.tree_util.tree_map(lambda x: x.item(), mean_metrics)
        )

        y_pred, y_true = b_values, b_returns
        var_y = np.var(y_true)
        explained_var = (
            np.full_like(var_y, np.nan)
            if var_y == 0
            else 1 - np.var(y_true - y_pred) / var_y
        )

        if args.anneal_lr:
            writer.add_scalar(
                "charts/learning_rate",
                agent_state.opt_state[-1].hyperparams["learning_rate"].item(),
                global_step,
            )

        writer.add_scalar("losses/value_loss", v_loss, global_step)
        writer.add_scalar("losses/policy_loss", pg_loss, global_step)
        writer.add_scalar("losses/entropy", entropy_loss, global_step)
        writer.add_scalar("losses/approx_kl", approx_kl, global_step)
        writer.add_scalar("losses/clipfrac", clipfrac, global_step)
        writer.add_scalar(
            "losses/explained_variance", explained_var.item(), global_step
        )
        steps_per_second = int(global_step / (time.time() - start_time))
        writer.add_scalar("charts/SPS", steps_per_second, global_step)
        # _, _, env_dt = get_width_height_delta(envs)
        writer.add_scalar(
            "charts/env_time",
            delta_t_sim * global_step,
            global_step,
        )

        if global_step >= next_eval_threshold or iteration == args.num_iterations:
            next_eval_threshold += args.eval_frequency
            capture_video = args.capture_video and (
                (global_step // args.eval_frequency) % args.eval_video_frequency == 0
                or iteration == args.num_iterations
            )

            # Transfer observation normalization stats from training envs to eval envs
            if args.norm_observations:
                eval_envs.set_attr("obs_rms", envs.get_attr("obs_rms"))

            eval_auc = run_evaluation(
                global_step=global_step,
                agent_state=agent_state,
                eval_envs=eval_envs,
                writer=writer,
                args=args,
                get_eval_action=get_eval_action,
                eval_auc=eval_auc,
                capture_video=capture_video,
            )

    # Save Final Checkpoint
    if args.save_checkpoint:
        print(f"Saving final checkpoint to {ckpt_dir.absolute()}")
        checkpoint_data = {"agent_state": agent_state}
        if args.norm_observations:
            checkpoint_data["obs_rms"] = envs.get_attr("obs_rms")

        checkpointer.save(ckpt_dir.absolute(), checkpoint_data, force=True)

    envs.close()
    writer.close()
