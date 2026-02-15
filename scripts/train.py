#!/usr/bin/env python3
"""
DreamerV3 Single Process Training - Main Entry Point

Train a DreamerV3 world-model-based reinforcement learning agent on a
target environment using a single process.

Usage:
    # Train on Atari Pong (default 200M model)
    python scripts/train.py --task atari_pong --run.steps 5e7

    # Train on DMC Walker Walk with vision
    python scripts/train.py --task dmc_walker_walk --run.steps 1e6 --run.train_ratio 256

    # Train on Crafter
    python scripts/train.py --task crafter_reward --run.envs 1 --run.train_ratio 512

    # Debug mode (small model, CPU, fast iteration)
    python scripts/train.py --configs debug

    # Resume from checkpoint
    python scripts/train.py --task atari_pong --logdir ~/logdir/my_run

    # Transfer learning from pretrained checkpoint
    python scripts/train.py --task atari_breakout --run.from_checkpoint /path/to/ckpt

Examples:
    python scripts/train.py --help
    python scripts/train.py --configs atari --task atari_breakout
    python scripts/train.py --configs debug --task dummy_disc
"""

import importlib
import logging
import os
import pathlib
import sys
from functools import partial as bind

# Ensure the DreamerV3 source is importable
_repo_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root))

import elements
import embodied
import numpy as np
import portal
import ruamel.yaml as yaml

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("dreamerv3.train")


def main(argv=None):
    """Main entry point for DreamerV3 single-process training.

    Performs the following steps:
    1. Load and merge hierarchical YAML configuration
    2. Apply named presets and CLI overrides
    3. Set up the log directory and portal RPC framework
    4. Dispatch to the single-process training loop

    Args:
        argv: Command-line arguments. Defaults to sys.argv if None.
    """
    from dreamerv3.agent import Agent

    # Print DreamerV3 banner
    for line in Agent.banner:
        elements.print(line)

    # --- Step 1: Configuration Loading ---
    logger.info("Step 1: Loading configuration...")
    config_path = pathlib.Path(__file__).parent.parent / "config" / "default.yaml"

    # Load from the DreamerV3 source configs (has all presets)
    dreamerv3_dir = None
    for candidate in [
        pathlib.Path(__file__).parent.parent / "dreamerv3",
        _repo_root / "dreamerv3",
    ]:
        if (candidate / "configs.yaml").exists():
            dreamerv3_dir = candidate
            break

    if dreamerv3_dir:
        configs = yaml.YAML(typ="safe").load(
            elements.Path(str(dreamerv3_dir / "configs.yaml")).read()
        )
    else:
        configs = yaml.YAML(typ="safe").load(
            elements.Path(str(config_path)).read()
        )

    parsed, other = elements.Flags(configs=["defaults"]).parse_known(argv)
    config = elements.Config(configs["defaults"])
    for name in parsed.configs:
        if name != "defaults" and name in configs:
            config = config.update(configs[name])
            logger.info("Applied config preset: %s", name)
    config = elements.Flags(config).parse(other)
    config = config.update(
        logdir=config.logdir.format(timestamp=elements.timestamp())
    )

    if "JOB_COMPLETION_INDEX" in os.environ:
        config = config.update(
            replica=int(os.environ["JOB_COMPLETION_INDEX"])
        )

    logdir = elements.Path(config.logdir)
    logger.info("Log directory: %s", logdir)
    logdir.mkdir()
    config.save(logdir / "config.yaml")

    # Portal setup
    def init():
        elements.timer.global_timer.enabled = config.logger.timer

    portal.setup(
        errfile=config.errfile and logdir / "error",
        clientkw=dict(logging_color="cyan"),
        serverkw=dict(logging_color="cyan"),
        initfns=[init],
        ipv6=config.ipv6,
    )

    args = elements.Config(
        **config.run,
        logdir=config.logdir,
        batch_size=config.batch_size,
        batch_length=config.batch_length,
        report_length=config.report_length,
        consec_train=config.consec_train,
        consec_report=config.consec_report,
        replay_context=config.replay_context,
    )

    # --- Step 2-7: Run single-process training ---
    logger.info("Dispatching to single-process training loop...")

    from src.data.environment import make_env
    from src.data.replay_buffer import make_replay, make_stream
    from src.models.agent import make_agent
    from src.training.logger import make_logger

    embodied.run.train(
        bind(make_agent, config),
        bind(make_replay, config, "replay"),
        bind(make_env, config),
        bind(make_stream, config),
        bind(make_logger, config),
        args,
    )


if __name__ == "__main__":
    main()
