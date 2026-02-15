"""Tests for configuration loading and validation."""

import pathlib

import pytest


def test_default_config_exists():
    """Verify the default configuration file exists."""
    config_path = pathlib.Path(__file__).parent.parent / "config" / "default.yaml"
    assert config_path.exists(), f"Default config not found at {config_path}"


def test_experiment_configs_exist():
    """Verify experiment configuration files exist."""
    experiments_dir = (
        pathlib.Path(__file__).parent.parent / "config" / "experiments"
    )
    assert experiments_dir.exists()
    configs = list(experiments_dir.glob("*.yaml"))
    assert len(configs) >= 1, "No experiment configs found"


def test_default_config_parseable():
    """Verify the default config is valid YAML."""
    import ruamel.yaml as yaml

    config_path = pathlib.Path(__file__).parent.parent / "config" / "default.yaml"
    raw = config_path.read_text()
    configs = yaml.YAML(typ="safe").load(raw)
    assert isinstance(configs, dict)
    assert "logdir" in configs
    assert "task" in configs
    assert "batch_size" in configs


def test_sequence_length_computation():
    """Test the sequence length calculation."""
    from src.utils.helpers import compute_sequence_length

    # Default config: consec=1, batch_length=64, replay_context=1
    length = compute_sequence_length(batch_length=64, consec=1, replay_context=1)
    assert length == 65

    # Multiple consecutive
    length = compute_sequence_length(batch_length=64, consec=2, replay_context=1)
    assert length == 129


def test_config_compatibility_validation():
    """Test replay buffer capacity validation."""
    from src.utils.helpers import validate_config_compatibility

    # Valid configuration
    validate_config_compatibility(batch_size=16, sequence_length=65, capacity=5_000_000)

    # Invalid configuration
    with pytest.raises(ValueError, match="Replay capacity"):
        validate_config_compatibility(batch_size=16, sequence_length=65, capacity=100)
