"""
Shared utility functions for DreamerV3 training.

Provides common helpers used across the training pipeline including
space extraction, metrics formatting, and configuration utilities.
"""

import logging
from typing import Any, Dict

import numpy as np

logger = logging.getLogger(__name__)


def format_metrics(metrics: Dict[str, Any], prefix: str = "") -> str:
    """Format a metrics dictionary into a readable string.

    Args:
        metrics: Dictionary of metric name -> value pairs.
        prefix: Optional prefix for all metric names.

    Returns:
        Formatted multi-line string of metrics.
    """
    lines = []
    for key, value in sorted(metrics.items()):
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(value, (int, np.integer)):
            lines.append(f"  {name}: {value}")
        elif isinstance(value, (float, np.floating)):
            lines.append(f"  {name}: {value:.4f}")
        elif isinstance(value, np.ndarray) and value.ndim == 0:
            lines.append(f"  {name}: {value.item():.4f}")
    return "\n".join(lines)


def compute_sequence_length(
    batch_length: int,
    consec: int,
    replay_context: int,
) -> int:
    """Compute the replay buffer sequence length.

    Args:
        batch_length: Length of each training batch sequence.
        consec: Number of consecutive sequences per sample.
        replay_context: Number of context frames prepended.

    Returns:
        Total sequence length stored in the replay buffer.
    """
    return consec * batch_length + replay_context


def validate_config_compatibility(
    batch_size: int,
    sequence_length: int,
    capacity: int,
) -> None:
    """Validate that replay buffer capacity is sufficient.

    Args:
        batch_size: Training batch size.
        sequence_length: Replay sequence length.
        capacity: Replay buffer capacity.

    Raises:
        ValueError: If capacity is insufficient for the batch configuration.
    """
    required = batch_size * sequence_length
    if required > capacity:
        raise ValueError(
            f"Replay capacity ({capacity}) must be >= "
            f"batch_size * sequence_length ({batch_size} * {sequence_length} = {required})"
        )
