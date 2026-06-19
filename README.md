# FLEET: Token-Based Feature Extraction for Event Camera-based Reinforcement Learning

An end-to-end trainable feature extractor designed to process raw event camera data directly for reinforcement learning.

FLEET (Feature Learning from Events via Efficient Tokenization) overcomes the limitations of standard CNN-based approaches, which aggregate asynchronous events into computationally wasteful sparse grids. By treating event streams as fixed-length sequences and leveraging a Perceiver-style cross-attention bottleneck, FLEET decouples the computational cost of the model's backbone from the sensor's spatial resolution. 

![FLEET-Comparison](docs/Introduction_Fig.png)

## Abstract

Event cameras generate asynchronous, high-frequency data streams offering spatially sparse information at lower latency than traditional cameras.
In principle, these properties should be ideal for the design of control policies.
However, reinforcement learning research in this field remains limited as existing approaches fail to fully exploit the sensor's properties.
CNN-based methods negate the sensors benefits by aggregating events into sparse grids. This couples compute cost to sensor resolution and blurs the temporal information. Meanwhile, existing generative baselines rely on the availability of trajectory data to pretrain the model.
We propose FLEET (Feature Learning from Events via Efficient Tokenization), a feature extractor that processes event sequences directly. Leveraging random Fourier features and cross-attention, our architecture compresses variable streams into fixed-size latent representations. 
This decouples inference cost of the feature extractor's backbone from the sensor's resolution, enabling end-to-end learning without auxiliary losses.
We validate FLEET on a new, high-throughput benchmark. The results demonstrate that our sequence-based approach surpasses SOTA performance and exhibits superior robustness to variations in observation frequencies.

## Benefits of the Architecture


- Spatial Resolution-Decoupled: By querying the variable-length event stream with a fixed set of latent queries, the computational cost of the heavy processing block is decoupled from the sensor's spatial resolution, enabling efficient scaling.

- Task-Aligned Representation Learning: The architecture is trained purely on the RL reward signal without auxiliary reconstruction losses, which yields task-aligned representations that generalize well to distribution shifts during deployment.

- Spectral Bias Mitigation: Integrating random Fourier features to embed coordinate inputs allows the network to resolve high-frequency spatial details that are often lost in standard grid aggregations.

- Frequency Robustness: Processing sequences natively allows the architecture to maintain robust performance and exhibit lower susceptibility to variations in observation and control frequencies compared to frame-based methods.

## Architecture

![FLEET-Arch](docs/Arch_Fig.png)

The pipeline processes raw sequence data natively, completely avoiding grid-based aggregation. Events are encoded using random Fourier features to preserve high-frequency spatial details, and are then mapped to a fixed set of learnable latent vectors via cross-attention. This creates a dense, fixed-size representation suitable for the reinforcement learning agent, bypassing the need for generative pretraining objectives or auxiliary reconstruction losses.

---

## Evaluated Scenarios

The repository includes evaluation scripts for three dynamic continuous control tasks used to validate the architecture:

### Racing Scenario

The agent navigates a procedurally generated circuit at speed while avoiding track boundaries. Domain randomization introduces sharp turns to ensure robust policy learning across varying track difficulties.

* **Launch Script:** "run_racing_experiments.sh"

### Parking Scenario

A randomized parking bay setting where the vehicle must safely align with a target position in reverse without colliding with boundaries.

* **Launch Script:** "run_parking_experiments.sh"

### Event Inverted Double Pendulum (IDP)

A classic continuous control benchmark adapted with a simulated high-throughput event generation pipeline.

* **Launch Script:** "run_idp_experiments.sh"

---

## Installation

The project is implemented using JAX and Flax. We recommend using Conda to manage your dependencies and hardware acceleration packages.

You can create the required environment using the provided "environment.yaml":

```shell
# Clone the repository
git clone --recurse-submodules https://github.com/tgottwald/FLEET
cd FLEET

# Create the conda environment
conda env create -f "environment.yaml"

# Activate the environment
conda activate fleet

```

---

## Running Experiments

All experiments are executed via the core JAX-based training script, "ppo_jax.py". For convenience and reproducibility, we provide three bash scripts to launch experiments with predefined hyperparameters for each specific scenario.

### Usage

Make the bash scripts executable and run them by passing the desired feature extractor and a random seed:

```shell
chmod +x "run_racing_experiments.sh" "run_parking_experiments.sh" "run_idp_experiments.sh"

# Run an experiment (Arguments: <extractor> <seed>)
./"run_racing_experiments.sh" fleet 42

```

### Available Feature Extractors

You can substitute the `[extractor]` argument with any of the following baselines:

* `fleet`: Our proposed sequence-based feature extractor.
* `nature_cnn`: Standard CNN processing aggregated RVT grids.
* `impala_cnn`: Deeper CNN architecture with residual connections.
* `dmr_cnn`: Specialized multi-modality event data encoder.
* `evae`: Pretrained variational autoencoder generative baseline.
* `deepset`: Set-based baseline modifying FLEET's normalization and temporal gating.

---

## Citing & Credits

If you find this code, the FLEET architecture, or the environment benchmarks useful in your research, please cite our paper:

```bibtex
TODO

```