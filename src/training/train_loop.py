"""
Single-process training loop for DreamerV3.

Implements the core training loop that interleaves environment interaction
(data collection via a Driver) with model updates (gradient steps on
batches from the replay buffer). Handles logging, reporting, and periodic
checkpointing.

Source reference: embodied/run/train.py
"""

import collections
import logging
from functools import partial as bind
from typing import Callable

import elements
import embodied
import numpy as np

logger = logging.getLogger(__name__)


def train(
    make_agent: Callable,
    make_replay: Callable,
    make_env: Callable,
    make_stream: Callable,
    make_logger: Callable,
    args: elements.Config,
) -> None:
    """Run the single-process DreamerV3 training loop.

    This function orchestrates the full training pipeline:

    1. Initialize agent, replay buffer, logger, and metrics aggregators
    2. Set up the environment Driver with parallel env instances
    3. Register callbacks for logging, replay insertion, and training
    4. Load or create a checkpoint
    5. Run the main loop: collect data -> train on batches -> log metrics

    The training ratio controls how many gradient steps occur per
    environment step. For example, train_ratio=32 means 32 gradient
    updates per environment step (accounting for batch size and length).

    Args:
        make_agent: Factory function returning an initialized Agent.
        make_replay: Factory function returning a Replay buffer.
        make_env: Factory function for environment construction (takes index).
        make_stream: Factory function for data streams (takes replay, mode).
        make_logger: Factory function returning a Logger.
        args: Run-level configuration (steps, train_ratio, envs, etc.).
    """
    # --- Initialization ---
    agent = make_agent()
    replay = make_replay()
    logger_inst = make_logger()

    logdir = elements.Path(args.logdir)
    step = logger_inst.step
    usage = elements.Usage(**args.usage)
    train_agg = elements.Agg()
    epstats = elements.Agg()
    episodes = collections.defaultdict(elements.Agg)
    policy_fps = elements.FPS()
    train_fps = elements.FPS()

    batch_steps = args.batch_size * args.batch_length
    should_train = elements.when.Ratio(args.train_ratio / batch_steps)
    should_log = embodied.LocalClock(args.log_every)
    should_report = embodied.LocalClock(args.report_every)
    should_save = embodied.LocalClock(args.save_every)

    logger.info("Training configuration:")
    logger.info("  Environment steps: %s", args.steps)
    logger.info("  Train ratio: %s", args.train_ratio)
    logger.info("  Batch size: %s, Batch length: %s", args.batch_size, args.batch_length)
    logger.info("  Parallel envs: %s", args.envs)

    # --- Episode logging callback ---
    @elements.timer.section("logfn")
    def logfn(tran, worker):
        episode = episodes[worker]
        tran["is_first"] and episode.reset()
        episode.add("score", tran["reward"], agg="sum")
        episode.add("length", 1, agg="sum")
        episode.add("rewards", tran["reward"], agg="stack")
        for key, value in tran.items():
            if value.dtype == np.uint8 and value.ndim == 3:
                if worker == 0:
                    episode.add(f"policy_{key}", value, agg="stack")
            elif key.startswith("log/"):
                assert value.ndim == 0, (key, value.shape, value.dtype)
                episode.add(key + "/avg", value, agg="avg")
                episode.add(key + "/max", value, agg="max")
                episode.add(key + "/sum", value, agg="sum")
        if tran["is_last"]:
            result = episode.result()
            logger_inst.add(
                {
                    "score": result.pop("score"),
                    "length": result.pop("length"),
                },
                prefix="episode",
            )
            rew = result.pop("rewards")
            if len(rew) > 1:
                result["reward_rate"] = (np.abs(rew[1:] - rew[:-1]) >= 0.01).mean()
            epstats.add(result)

    # --- Environment driver setup ---
    fns = [bind(make_env, i) for i in range(args.envs)]
    driver = embodied.Driver(fns, parallel=not args.debug)
    driver.on_step(lambda tran, _: step.increment())
    driver.on_step(lambda tran, _: policy_fps.step())
    driver.on_step(replay.add)
    driver.on_step(logfn)

    # --- Data streams ---
    stream_train = iter(agent.stream(make_stream(replay, "train")))
    stream_report = iter(agent.stream(make_stream(replay, "report")))

    # --- Carry states ---
    carry_train = [agent.init_train(args.batch_size)]
    carry_report = agent.init_report(args.batch_size)

    # --- Training callback ---
    def trainfn(tran, worker):
        if len(replay) < args.batch_size * args.batch_length:
            return
        for _ in range(should_train(step)):
            with elements.timer.section("stream_next"):
                batch = next(stream_train)
            carry_train[0], outs, mets = agent.train(carry_train[0], batch)
            train_fps.step(batch_steps)
            if "replay" in outs:
                replay.update(outs["replay"])
            train_agg.add(mets, prefix="train")

    driver.on_step(trainfn)

    # --- Checkpoint ---
    cp = elements.Checkpoint(logdir / "ckpt")
    cp.step = step
    cp.agent = agent
    cp.replay = replay
    if args.from_checkpoint:
        logger.info("Loading from checkpoint: %s", args.from_checkpoint)
        elements.checkpoint.load(
            args.from_checkpoint,
            dict(agent=bind(agent.load, regex=args.from_checkpoint_regex)),
        )
    cp.load_or_save()

    # --- Main training loop ---
    logger.info("Starting training loop")
    policy = lambda *a: agent.policy(*a, mode="train")
    driver.reset(agent.init_policy)

    while step < args.steps:
        # Collect environment data
        driver(policy, steps=10)

        # Periodic reporting
        if should_report(step) and len(replay):
            agg = elements.Agg()
            for _ in range(args.consec_report * args.report_batches):
                carry_report, mets = agent.report(
                    carry_report, next(stream_report)
                )
                agg.add(mets)
            logger_inst.add(agg.result(), prefix="report")

        # Periodic logging
        if should_log(step):
            logger_inst.add(train_agg.result())
            logger_inst.add(epstats.result(), prefix="epstats")
            logger_inst.add(replay.stats(), prefix="replay")
            logger_inst.add(usage.stats(), prefix="usage")
            logger_inst.add({"fps/policy": policy_fps.result()})
            logger_inst.add({"fps/train": train_fps.result()})
            logger_inst.add({"timer": elements.timer.stats()["summary"]})
            logger_inst.write()

        # Periodic checkpoint saving
        if should_save(step):
            cp.save()
            logger.info("Checkpoint saved at step %d", int(step))

    logger_inst.close()
    logger.info("Training completed after %d steps", int(step))
