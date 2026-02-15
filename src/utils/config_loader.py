"""
Configuration loading and merging for DreamerV3 training.

Handles hierarchical YAML config loading with composable presets and
command-line overrides. Produces a single merged configuration object
controlling all aspects of the training run.

Source reference: dreamerv3/main.py (lines 19-66)
"""

import logging
import os
import pathlib
from typing import Any, Dict, List, Optional

import elements
import ruamel.yaml as yaml

logger = logging.getLogger(__name__)


def load_configs(config_path: pathlib.Path) -> Dict[str, Any]:
    """Load all configuration blocks from a YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary mapping config block names to their settings.
    """
    raw = elements.Path(str(config_path)).read()
    configs = yaml.YAML(typ="safe").load(raw)
    logger.debug("Loaded %d config blocks from %s", len(configs), config_path)
    return configs


def build_config(
    configs: Dict[str, Any],
    config_names: List[str],
    overrides: Optional[List[str]] = None,
    argv: Optional[List[str]] = None,
) -> elements.Config:
    """Build a merged configuration from named presets and CLI overrides.

    The configuration system is hierarchical:
    1. Start from the 'defaults' config block
    2. Overlay each named preset in order (e.g., 'atari', 'size200m')
    3. Apply individual flag overrides from the command line

    Args:
        configs: All config blocks from the YAML file.
        config_names: Ordered list of preset names to merge.
        overrides: Additional CLI override strings.
        argv: Raw command-line arguments (alternative to config_names + overrides).

    Returns:
        Fully merged configuration object.

    Example:
        >>> configs = load_configs(Path("config/default.yaml"))
        >>> config = build_config(configs, ["defaults", "atari"])
    """
    if argv is not None:
        parsed, other = elements.Flags(configs=["defaults"]).parse_known(argv)
        config_names = parsed.configs
        overrides = other

    config = elements.Config(configs["defaults"])
    for name in config_names:
        if name == "defaults":
            continue
        if name not in configs:
            raise ValueError(
                f"Unknown config block '{name}'. "
                f"Available: {sorted(configs.keys())}"
            )
        config = config.update(configs[name])
        logger.info("Applied config preset: %s", name)

    if overrides:
        config = elements.Flags(config).parse(overrides)

    # Substitute timestamp placeholder in logdir
    config = config.update(
        logdir=config.logdir.format(timestamp=elements.timestamp())
    )

    return config


def setup_logdir(config: elements.Config) -> elements.Path:
    """Create the log directory and save the resolved configuration.

    Args:
        config: Fully merged configuration.

    Returns:
        Path to the created log directory.
    """
    logdir = elements.Path(config.logdir)
    logdir.mkdir()
    config.save(logdir / "config.yaml")
    logger.info("Log directory: %s", logdir)
    return logdir


def build_run_args(config: elements.Config) -> elements.Config:
    """Extract run-level arguments from the full config.

    Collects the subset of parameters needed by the training loop,
    including run control, batching, and replay settings.

    Args:
        config: Full merged configuration.

    Returns:
        Run-level arguments config.
    """
    return elements.Config(
        **config.run,
        logdir=config.logdir,
        batch_size=config.batch_size,
        batch_length=config.batch_length,
        report_length=config.report_length,
        consec_train=config.consec_train,
        consec_report=config.consec_report,
        replay_context=config.replay_context,
    )
