#!/usr/bin/env python3
"""
DreamerV3 Single Process Training Workflow Runner

Executes the complete 7-step training workflow with explicit step logging.
This script provides a structured view of the workflow execution, making
each step visible for monitoring and debugging.

Usage:
    python scripts/run_workflow.py --task atari_pong
    python scripts/run_workflow.py --configs debug --task dummy_disc
    python scripts/run_workflow.py --help
"""

import logging
import os
import pathlib
import sys
from functools import partial as bind

_repo_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_repo_root))

import elements
import embodied
import numpy as np
import portal
import ruamel.yaml as yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("dreamerv3.workflow")


def run_workflow(argv=None):
    """Execute the DreamerV3 single-process training workflow.

    The workflow consists of 7 steps:
        1. Configuration Loading
        2. Environment Construction
        3. Agent Initialization
        4. Replay Buffer Setup
        5. Checkpoint Restoration
        6. Data Collection and Training Loop
        7. Logging and Reporting

    Args:
        argv: Command-line arguments. Defaults to sys.argv if None.
    """

    # ================================================================
    # Step 1: Configuration Loading
    # ================================================================
    logger.info("=" * 60)
    logger.info("STEP 1: Configuration Loading")
    logger.info("=" * 60)

    from dreamerv3.agent import Agent
    for line in Agent.banner:
        elements.print(line)

    dreamerv3_dir = _repo_root / "dreamerv3"
    if not (dreamerv3_dir / "configs.yaml").exists():
        logger.error(
            "DreamerV3 source not found. Ensure the dreamerv3 package is "
            "available at %s or install it.", dreamerv3_dir
        )
        sys.exit(1)

    configs = yaml.YAML(typ="safe").load(
        elements.Path(str(dreamerv3_dir / "configs.yaml")).read()
    )
    parsed, other = elements.Flags(configs=["defaults"]).parse_known(argv)
    config = elements.Config(configs["defaults"])
    for name in parsed.configs:
        if name != "defaults" and name in configs:
            config = config.update(configs[name])
            logger.info("  Applied preset: %s", name)
    config = elements.Flags(config).parse(other)
    config = config.update(
        logdir=config.logdir.format(timestamp=elements.timestamp())
    )

    logdir = elements.Path(config.logdir)
    logdir.mkdir()
    config.save(logdir / "config.yaml")
    logger.info("  Logdir: %s", logdir)
    logger.info("  Task: %s", config.task)

    def init():
        elements.timer.global_timer.enabled = config.logger.timer
    portal.setup(
        errfile=config.errfile and logdir / "error",
        initfns=[init], ipv6=config.ipv6,
    )

    args = elements.Config(
        **config.run, logdir=config.logdir,
        batch_size=config.batch_size, batch_length=config.batch_length,
        report_length=config.report_length,
        consec_train=config.consec_train, consec_report=config.consec_report,
        replay_context=config.replay_context,
    )

    # ================================================================
    # Step 2: Environment Construction
    # ================================================================
    logger.info("=" * 60)
    logger.info("STEP 2: Environment Construction")
    logger.info("=" * 60)

    from src.data.environment import make_env, wrap_env
    suite, task = config.task.split("_", 1)
    logger.info("  Suite: %s, Task: %s", suite, task)
    logger.info("  Parallel environments: %d", args.envs)

    # ================================================================
    # Step 3: Agent Initialization
    # ================================================================
    logger.info("=" * 60)
    logger.info("STEP 3: Agent Initialization")
    logger.info("=" * 60)

    from src.models.agent import make_agent
    agent = make_agent(config)
    logger.info("  Agent initialized successfully")

    # ================================================================
    # Step 4: Replay Buffer Setup
    # ================================================================
    logger.info("=" * 60)
    logger.info("STEP 4: Replay Buffer Setup")
    logger.info("=" * 60)

    from src.data.replay_buffer import make_replay, make_stream
    replay = make_replay(config, "replay")
    logger.info("  Replay buffer capacity: %d", int(config.replay.size))
    logger.info("  Sampling: %s", "uniform" if config.replay.fracs.uniform >= 1 else "mixture")

    # ================================================================
    # Step 5: Checkpoint Restoration
    # ================================================================
    logger.info("=" * 60)
    logger.info("STEP 5: Checkpoint Restoration")
    logger.info("=" * 60)

    from src.training.logger import make_logger
    logger_inst = make_logger(config)
    step = logger_inst.step

    cp = elements.Checkpoint(logdir / "ckpt")
    cp.step = step
    cp.agent = agent
    cp.replay = replay
    if args.from_checkpoint:
        logger.info("  Loading from: %s", args.from_checkpoint)
        elements.checkpoint.load(
            args.from_checkpoint,
            dict(agent=bind(agent.load, regex=args.from_checkpoint_regex)),
        )
    cp.load_or_save()
    logger.info("  Checkpoint ready at step %d", int(step))

    # ================================================================
    # Step 6: Data Collection and Training Loop
    # ================================================================
    logger.info("=" * 60)
    logger.info("STEP 6: Data Collection and Training Loop")
    logger.info("=" * 60)
    logger.info("  Target steps: %s", args.steps)
    logger.info("  Train ratio: %s", args.train_ratio)

    # The training loop is handled by embodied.run.train, which
    # integrates steps 6 and 7 (logging) together.
    # For the structured workflow view, we dispatch to the full loop.
    embodied.run.train(
        lambda: agent,
        lambda: replay,
        bind(make_env, config),
        bind(make_stream, config),
        lambda: logger_inst,
        args,
    )

    # ================================================================
    # Step 7: Logging and Reporting (integrated in training loop)
    # ================================================================
    logger.info("=" * 60)
    logger.info("STEP 7: Training Complete")
    logger.info("=" * 60)
    logger.info("  Final step: %d", int(step))
    logger.info("  Logs saved to: %s", logdir)


if __name__ == "__main__":
    run_workflow()
