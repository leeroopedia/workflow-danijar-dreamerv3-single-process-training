"""
Logger construction for DreamerV3 training.

Configures the multi-backend logging system that writes training metrics,
episode statistics, and diagnostic reports to various outputs including
JSONL files, TensorBoard, Weights & Biases, and terminal.

Source reference: dreamerv3/main.py (lines 152-180)
"""

import logging
from typing import List

import elements

logger = logging.getLogger(__name__)


def make_logger(config: elements.Config) -> elements.Logger:
    """Create a Logger with configured output backends.

    Supports multiple simultaneous output backends:
    - **jsonl**: JSON Lines files for metrics and episode scores
    - **tensorboard**: TensorBoard summaries with video support
    - **wandb**: Weights & Biases logging
    - **scope**: Scope-based summaries
    - **expa**: Google Expa logging (internal)

    The logger also handles action repeat multipliers to report
    environment steps (not agent steps) correctly.

    Args:
        config: Full configuration with logger settings.

    Returns:
        Configured Logger instance with a step counter.
    """
    step = elements.Counter()
    logdir = config.logdir
    multiplier = config.env.get(config.task.split("_")[0], {}).get("repeat", 1)

    outputs: List = []
    outputs.append(
        elements.logger.TerminalOutput(config.logger.filter, "Agent")
    )

    for output in config.logger.outputs:
        if output == "jsonl":
            outputs.append(
                elements.logger.JSONLOutput(logdir, "metrics.jsonl")
            )
            outputs.append(
                elements.logger.JSONLOutput(logdir, "scores.jsonl", "episode/score")
            )
            logger.info("Logger output: JSONL -> %s", logdir)

        elif output == "tensorboard":
            outputs.append(
                elements.logger.TensorBoardOutput(logdir, config.logger.fps)
            )
            logger.info("Logger output: TensorBoard -> %s", logdir)

        elif output == "wandb":
            name = "/".join(logdir.split("/")[-4:])
            outputs.append(elements.logger.WandBOutput(name))
            logger.info("Logger output: WandB -> %s", name)

        elif output == "scope":
            outputs.append(
                elements.logger.ScopeOutput(elements.Path(logdir))
            )
            logger.info("Logger output: Scope -> %s", logdir)

        elif output == "expa":
            exp = logdir.split("/")[-4]
            run = "/".join(logdir.split("/")[-3:])
            proj = (
                "embodied"
                if logdir.startswith(("/cns/", "gs://"))
                else "debug"
            )
            outputs.append(
                elements.logger.ExpaOutput(
                    exp, run, proj, config.logger.user, config.flat
                )
            )
            logger.info("Logger output: Expa -> %s/%s", proj, run)

        else:
            raise NotImplementedError(f"Unknown logger output: {output}")

    log = elements.Logger(step, outputs, multiplier)
    logger.info(
        "Logger initialized with %d outputs, multiplier=%d",
        len(outputs),
        multiplier,
    )
    return log
