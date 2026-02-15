# DreamerV3 Single Process Training

> Train a DreamerV3 world-model-based reinforcement learning agent on any supported environment using a single process.

## Overview

### What is this?

DreamerV3 is a reinforcement learning algorithm that learns a model of the world from experience, then uses that model to plan and improve a policy entirely in imagination. Instead of requiring millions of real environment interactions, it builds an internal simulator (the "world model") and trains its decision-making by imagining what would happen in various scenarios. This workflow runs the complete training pipeline in a single process.

### Why use this?

Training RL agents typically requires enormous amounts of environment interaction, and many algorithms are brittle — requiring task-specific tuning. DreamerV3 addresses both problems:

- **Sample efficiency**: The world model lets the agent learn from fewer real interactions by practicing in imagination
- **General purpose**: The same hyperparameters work across diverse domains (Atari, continuous control, 3D navigation, open-world survival)
- **Single process simplicity**: No distributed infrastructure needed — one process handles data collection, model training, and logging

Without this workflow, you would need to manually wire together environment drivers, replay buffers, the RSSM world model, actor-critic training, and logging — each requiring deep knowledge of the DreamerV3 architecture.

### When to use this?

Use this workflow when:
- You want to train a DreamerV3 agent from scratch on a single machine
- Your environment can be run fast enough that a single process doesn't bottleneck
- You need a simple, reproducible training setup without multi-process coordination

**Example use cases:**
- Training on Atari games (Pong, Breakout, Seaquest, etc.)
- Continuous control from pixels via DeepMind Control Suite
- Open-world survival in Crafter
- Benchmarking DreamerV3 on new environment suites

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (recommended) or CPU (for debugging)
- JAX with GPU support
- An environment suite installed (e.g., `ale-py` for Atari, `dm-control` for DMC)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-danijar-dreamerv3-single-process-training.git
cd workflow-danijar-dreamerv3-single-process-training
pip install -r requirements.txt
```

You also need the DreamerV3 source. Clone it alongside this repository:

```bash
git clone https://github.com/danijar/dreamerv3.git
```

### Basic Usage

```bash
# Train on Atari Pong (default 200M parameter model)
python scripts/train.py --task atari_pong --run.steps 5e7

# Quick debug run (small model, CPU)
python scripts/train.py --configs debug --task dummy_disc

# Run with explicit workflow steps logged
python scripts/run_workflow.py --task atari_pong
```

---

## Project Structure

```
workflow-danijar-dreamerv3-single-process-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Full default hyperparameters
│   └── experiments/
│       ├── debug.yaml            # Minimal sizes for fast iteration
│       ├── atari.yaml            # Atari preset
│       ├── dmc_vision.yaml       # DMC from pixels
│       └── crafter.yaml          # Crafter open-world
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── agent.py              # Agent factory (encoder, RSSM, heads)
│   │   └── world_model.py        # RSSM architecture reference
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train_loop.py         # Core training loop
│   │   └── logger.py             # Multi-backend logging
│   ├── data/
│   │   ├── __init__.py
│   │   ├── environment.py        # Environment construction + wrappers
│   │   └── replay_buffer.py      # Replay buffer + data streams
│   └── utils/
│       ├── __init__.py
│       ├── config_loader.py      # YAML config loading + merging
│       └── helpers.py            # Shared utilities
├── scripts/
│   ├── train.py                  # Main training entry point
│   └── run_workflow.py           # Structured workflow runner
└── tests/
    └── test_config.py            # Configuration tests
```

**Why this structure?**
The repository follows standard ML training conventions:
- **`config/`** separates hyperparameters from code, with experiment presets for reproducibility
- **`src/models/`** contains the agent architecture and world model reference
- **`src/training/`** holds the training loop and logging — the core orchestration
- **`src/data/`** manages environments and replay buffers — the data pipeline
- **`scripts/`** provides clear entry points with CLI help

---

## Configuration

DreamerV3 uses a hierarchical configuration system. The default config is loaded first, then named presets are overlaid in order, and finally CLI flags override individual values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `task` | Environment as `suite_taskname` (e.g., `atari_pong`) | `dummy_disc` |
| `batch_size` | Number of sequences per training batch | `16` |
| `batch_length` | Length of each sequence in a batch | `64` |
| `run.steps` | Total environment steps to train | `1e10` |
| `run.train_ratio` | Gradient steps per environment step | `32.0` |
| `run.envs` | Number of parallel environment instances | `16` |
| `run.log_every` | Seconds between metric writes | `120` |
| `run.report_every` | Seconds between evaluation reports | `300` |
| `run.save_every` | Seconds between checkpoint saves | `900` |
| `replay.size` | Maximum replay buffer capacity | `5e6` |
| `jax.platform` | JAX backend (`cuda` or `cpu`) | `cuda` |
| `jax.compute_dtype` | Compute precision (`bfloat16` or `float32`) | `bfloat16` |

### Named Presets

Presets configure task-specific settings (steps, train ratio, env count):

```bash
# Atari: 50M steps, train_ratio=32
python scripts/train.py --configs atari --task atari_breakout

# Crafter: 1M steps, 1 env, train_ratio=512
python scripts/train.py --configs crafter

# Debug: tiny model, CPU, fast iteration
python scripts/train.py --configs debug
```

### Model Size Presets

| Preset | Parameters | RSSM Deter | RSSM Classes |
|--------|-----------|------------|--------------|
| `size1m` | ~1M | 512 | 4 |
| `size12m` | ~12M | 2048 | 16 |
| `size25m` | ~25M | 3072 | 24 |
| `size50m` | ~50M | 4096 | 32 |
| `size100m` | ~100M | 6144 | 48 |
| `size200m` | ~200M (default) | 8192 | 64 |
| `size400m` | ~400M | 12288 | 96 |

---

## Detailed Usage

### Step-by-Step Workflow

The training workflow consists of 7 steps, executed automatically:

1. **Configuration Loading** — Parse CLI args, load YAML config, merge presets
2. **Environment Construction** — Create wrapped environment instances from the task string
3. **Agent Initialization** — Build the full DreamerV3 architecture (encoder → RSSM → decoder + heads)
4. **Replay Buffer Setup** — Initialize the experience replay with configured capacity and sampling
5. **Checkpoint Restoration** — Load existing checkpoint or save initial state
6. **Data Collection & Training Loop** — Interleave env interaction with gradient updates
7. **Logging & Reporting** — Write metrics, save checkpoints, generate open-loop prediction videos

### Transfer Learning

Load a pretrained checkpoint and fine-tune on a new task:

```bash
python scripts/train.py \
  --task atari_breakout \
  --run.from_checkpoint /path/to/pretrained/ckpt
```

### Resuming Training

Point `logdir` to an existing run directory to resume:

```bash
python scripts/train.py \
  --task atari_pong \
  --logdir ~/logdir/my_previous_run
```

### Monitoring

Training metrics are written to the log directory:

- `metrics.jsonl` — All training metrics as JSON lines
- `scores.jsonl` — Episode scores
- TensorBoard logs (if enabled): `tensorboard --logdir ~/logdir`
- WandB (if enabled): configure `logger.outputs: [jsonl, wandb]`

---

## Development

### Running Tests

```bash
pytest tests/
```

### Code Style

The codebase follows standard Python conventions with type hints and docstrings. Key style choices match the upstream DreamerV3 repository.

---

## References

- **Paper**: [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104) (Hafner et al., 2023)
- **Source Repository**: [github.com/danijar/dreamerv3](https://github.com/danijar/dreamerv3)
- **Project Page**: [danijar.com/dreamerv3](https://danijar.com/dreamerv3)

---

## License

This workflow is provided for educational and research purposes. The DreamerV3 algorithm and original implementation are by Danijar Hafner. Please refer to the [original repository](https://github.com/danijar/dreamerv3) for licensing terms.
