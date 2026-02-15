"""
Replay buffer construction for DreamerV3 training.

Configures the experience replay buffer with appropriate capacity, sequence
length, and sampling strategy (uniform, prioritized, recency-weighted, or
a mixture). The replay buffer stores fixed-length sequences of transitions
and supports online data queuing.

Source reference: dreamerv3/main.py (lines 183-209), embodied/core/replay.py
"""

import logging
from typing import Optional

import elements
import embodied
import numpy as np

logger = logging.getLogger(__name__)


def make_replay(
    config: elements.Config,
    folder: str,
    mode: str = "train",
) -> embodied.replay.Replay:
    """Create a replay buffer with the configured sampling strategy.

    The buffer stores fixed-length sequences. Sequence length is computed as:
        length = consec * batch_length + replay_context

    For training mode, the full capacity is used. For evaluation/report mode,
    capacity is reduced to 1/10th.

    Args:
        config: Full configuration with replay and batching settings.
        folder: Subdirectory name within logdir for replay persistence.
        mode: Either 'train' or 'eval'. Controls capacity and sequence length.

    Returns:
        Configured Replay buffer instance.

    Raises:
        AssertionError: If batch_size * length exceeds capacity.
    """
    batlen = config.batch_length if mode == "train" else config.report_length
    consec = config.consec_train if mode == "train" else config.consec_report
    capacity = config.replay.size if mode == "train" else config.replay.size / 10
    length = consec * batlen + config.replay_context

    assert config.batch_size * length <= capacity, (
        f"Replay capacity ({capacity}) must be >= batch_size * length "
        f"({config.batch_size} * {length} = {config.batch_size * length})"
    )

    directory = elements.Path(config.logdir) / folder
    kwargs = dict(
        length=length,
        capacity=int(capacity),
        online=config.replay.online,
        chunksize=config.replay.chunksize,
        directory=directory,
    )

    # Configure sampling strategy
    if config.replay.fracs.uniform < 1 and mode == "train":
        assert config.jax.compute_dtype in ("bfloat16", "float32"), (
            "Gradient scaling for low-precision training can produce invalid "
            "loss outputs that are incompatible with prioritized replay."
        )
        recency = 1.0 / np.arange(1, int(capacity) + 1) ** config.replay.recexp
        selectors = embodied.replay.selectors
        kwargs["selector"] = selectors.Mixture(
            dict(
                uniform=selectors.Uniform(),
                priority=selectors.Prioritized(**config.replay.prio),
                recency=selectors.Recency(recency),
            ),
            config.replay.fracs,
        )
        logger.info(
            "Replay sampling: mixture (uniform=%.2f, priority=%.2f, recency=%.2f)",
            config.replay.fracs.uniform,
            config.replay.fracs.priority,
            config.replay.fracs.recency,
        )
    else:
        logger.info("Replay sampling: uniform")

    replay = embodied.replay.Replay(**kwargs)
    logger.info(
        "Replay buffer created: capacity=%d, length=%d, mode=%s",
        int(capacity),
        length,
        mode,
    )
    return replay


def make_stream(
    config: elements.Config,
    replay: embodied.replay.Replay,
    mode: str,
) -> embodied.streams.Consec:
    """Create a batched data stream from a replay buffer.

    Wraps the replay buffer's sampling function in a stream that produces
    consecutive batches of sequences suitable for training or reporting.

    Args:
        config: Configuration with batch and sequence settings.
        replay: Replay buffer to sample from.
        mode: 'train' or 'report', controls sequence length and strictness.

    Returns:
        A Consec stream iterator yielding batched data.
    """
    from functools import partial as bind

    fn = bind(replay.sample, config.batch_size, mode)
    stream = embodied.streams.Stateless(fn)
    stream = embodied.streams.Consec(
        stream,
        length=config.batch_length if mode == "train" else config.report_length,
        consec=config.consec_train if mode == "train" else config.consec_report,
        prefix=config.replay_context,
        strict=(mode == "train"),
        contiguous=True,
    )
    return stream
