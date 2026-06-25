#!/bin/bash
set -e

# Ensure the user provides a feature extractor argument, default to 'fleet'
EXTRACTOR=${1:-fleet}
SEED=${2:-42}

echo "Starting IDP experiment with feature extractor: $EXTRACTOR (Seed: $SEED)"

# Group 1: Base arguments shared across all configurations
BASE_ARGS=(
    --track
    --seed "$SEED"
    --exp_name "<YOUR_EXPERIMENT_NAME>"
    --wandb_project_name "<YOUR_WANDB_PROJECT_NAME>"
    --env_id "EC-InvertedDoublePendulum-v5"
    --num_envs 10
    --no-use_async
    --max_episode_steps 5000
    --env-wrapper-args.mujoco_dt 0.01
    --env-wrapper-args.mujoco_render_width 256
    --env-wrapper-args.mujoco_render_height 256
    --event_converter_args.converter_type "stratified_sampling"
    --event_converter_args.max_length 2048
    --event_converter_args.num_temporal_bins 5
    --fe-args.per-sensor.state.kind "flat"
    --hidden_dim_critic 256 256
    --hidden_dim_actor 256 256
    --total_timesteps 5000000
    --num_steps 512
    --num_minibatches 16
    --update_epochs 10
    --gamma 0.99
    --adaptive_gamma
    --no-adaptive_gae_lambda
    --clip_coef 0.2
    --no-clip_vloss
    --ent_coef 0.001
    --fe_aux_loss_coef 0.0
    --no-eval_determistic
    --eval_frequency 100000
    --eval_episodes 10
    --capture_video
    --no-capture_camera
    --no-capture_event_camera
    --no-capture_raw_events
    --no-eval_plot_all_latents
    --no-eval_save_latent_info
    --no-save_checkpoint
    --eval_video_frequency 4
)

# Group 2: Switch feature extractor arguments based on user input
case "$EXTRACTOR" in
    fleet)
        FE_ARGS=(
            --fe-args.per-sensor.events.kind "fleet"
            --fe-args.per-sensor.events.fleet.coord_embed "rff"
            --fe-args.per-sensor.events.fleet.temp_embed "rff"
            --fe-args.per-sensor.events.fleet.rff_time_scale 5.0
            --fe-args.per-sensor.events.fleet.rff_space_scale 20.0
            --fe-args.per-sensor.events.fleet.hidden_dim 128
            --fe-args.per-sensor.events.fleet.num_heads 4
            --fe-args.per-sensor.events.fleet.num_layers 1
            --fe-args.per-sensor.events.fleet.num_latents 32
            --fe-args.per-sensor.events.fleet.aggregation_type "temporal_gating"
            --fe-args.per-sensor.events.fleet.backbone_type "mlp"
            --fe-args.per-sensor.events.fleet.ignore_polarity
            --fe-args.per-sensor.events.fleet.dtype "float32"
        )
        ;;
    nature_cnn)
        FE_ARGS=(
            --fe-args.per-sensor.events.kind "nature_cnn"
            --fe-args.per-sensor.events.nature_cnn.conv_arch 32 8 1 64 4 2 64 3 1
            --fe-args.per-sensor.events.nature_cnn.normalization_type "default"
            --fe-args.per-sensor.events.nature_cnn.no-use_bias
            --fe-args.per-sensor.events.nature_cnn.kernel_init "lecun_normal"
            --fe-args.per-sensor.events.nature_cnn.activation "relu"
            --fe-args.per-sensor.events.nature_cnn.force_downscale
            --fe-args.per-sensor.events.nature_cnn.dtype "float32"
        )
        ;;
    evae)
        FE_ARGS=(
            --fe-args.per-sensor.events.kind "evae"
            --fe-args.per-sensor.events.evae.latent_dim 8
            --fe-args.per-sensor.events.evae.ecn_layers 64 128 1024
            --fe-args.per-sensor.events.evae.encoder_layers 256 16
            --fe-args.per-sensor.events.evae.decoder_layers 128 256
            --fe-args.per-sensor.events.evae.kl_beta_max 0.001
            --fe-args.per-sensor.events.evae.time_embed_dim 1024
            --fe-args.per-sensor.events.evae.dtype "float32"
        )
        ;;
    deepset)
        FE_ARGS=(
            --fe-args.per-sensor.events.kind "deepset"
            --fe-args.per-sensor.events.deepset.item_encoder_units 128 128
            --fe-args.per-sensor.events.deepset.set_encoder_units 256 256 128
            --fe-args.per-sensor.events.deepset.aggregation_type "temporal_gating"
            --fe-args.per-sensor.events.deepset.ignore_polarity
            --fe-args.per-sensor.events.deepset.dtype "float32"
        )
        ;;
    impala_cnn)
        FE_ARGS=(
            --fe-args.per-sensor.events.kind "impala_cnn"
            --fe-args.per-sensor.events.impala_cnn.output_dim 256
            --fe-args.per-sensor.events.impala_cnn.normalization_type "default"
            --fe-args.per-sensor.events.impala_cnn.no-use_bias
            --fe-args.per-sensor.events.impala_cnn.kernel_init "lecun_normal"
            --fe-args.per-sensor.events.impala_cnn.activation "relu"
            --fe-args.per-sensor.events.impala_cnn.force_downscale
            --fe-args.per-sensor.events.impala_cnn.dtype "float32"
        )
        ;;
    dmr_cnn)
        FE_ARGS=(
            --fe-args.per-sensor.events.kind "dmr_cnn"
        )
        ;;
    *)
        echo "Error: Unknown extractor '$EXTRACTOR'."
        echo "Available options: fleet, nature_cnn, impala_cnn, evae, deepset, dmr_cnn"
        exit 1
        ;;
esac

python3 -m agents.ppo_jax "${BASE_ARGS[@]}" "${FE_ARGS[@]}"