"""
Environment construction and wrapping for DreamerV3.

Dynamically loads environment suites (Atari, DMC, Crafter, etc.) based on
the task configuration string, applies composable wrappers for action
normalization and dtype unification, and provides factory functions for
the training loop.

Source reference: dreamerv3/main.py (lines 212-258)
"""

import importlib
import logging
from typing import Any, Callable, Dict

import elements
import embodied

logger = logging.getLogger(__name__)

# Registry mapping suite names to their constructor paths
ENV_REGISTRY: Dict[str, str] = {
    "dummy": "embodied.envs.dummy:Dummy",
    "gym": "embodied.envs.from_gym:FromGym",
    "dm": "embodied.envs.from_dmenv:FromDM",
    "crafter": "embodied.envs.crafter:Crafter",
    "dmc": "embodied.envs.dmc:DMC",
    "atari": "embodied.envs.atari:Atari",
    "atari100k": "embodied.envs.atari:Atari",
    "dmlab": "embodied.envs.dmlab:DMLab",
    "minecraft": "embodied.envs.minecraft:Minecraft",
    "loconav": "embodied.envs.loconav:LocoNav",
    "pinpad": "embodied.envs.pinpad:PinPad",
    "langroom": "embodied.envs.langroom:LangRoom",
    "procgen": "embodied.envs.procgen:ProcGen",
    "bsuite": "embodied.envs.bsuite:BSuite",
}


def make_env(config: elements.Config, index: int, **overrides) -> embodied.Env:
    """Construct a single environment instance from config.

    The task string is split into suite + task name (e.g., 'atari_pong'
    becomes suite='atari', task='pong'). The appropriate environment class
    is dynamically loaded and wrapped with standard wrappers.

    Args:
        config: Full configuration with task and env settings.
        index: Environment replica index (used for seeding).
        **overrides: Per-environment keyword overrides.

    Returns:
        Wrapped environment instance with normalized actions and unified dtypes.
    """
    suite, task = config.task.split("_", 1)
    logger.info("Creating environment: suite=%s, task=%s, index=%d", suite, task, index)

    # Handle special case for memory maze
    if suite == "memmaze":
        from embodied.envs import from_gym
        import memory_maze  # noqa: F401

        ctor = lambda task, **kw: from_gym.FromGym(f"MemoryMaze-{task}-v0", **kw)
    elif suite in ENV_REGISTRY:
        ctor_path = ENV_REGISTRY[suite]
        module_path, cls_name = ctor_path.split(":")
        module = importlib.import_module(module_path)
        ctor = getattr(module, cls_name)
    else:
        raise ValueError(
            f"Unknown environment suite '{suite}'. "
            f"Available: {sorted(ENV_REGISTRY.keys())}"
        )

    kwargs = config.env.get(suite, {})
    kwargs.update(overrides)

    if kwargs.pop("use_seed", False):
        kwargs["seed"] = hash((config.seed, index)) % (2**32 - 1)
    if kwargs.pop("use_logdir", False):
        kwargs["logdir"] = elements.Path(config.logdir) / f"env{index}"

    env = ctor(task, **kwargs)
    return wrap_env(env, config)


def wrap_env(env: embodied.Env, config: elements.Config) -> embodied.Env:
    """Apply standard wrappers to an environment.

    Applies in order:
    1. NormalizeAction - scales continuous actions to standard range
    2. UnifyDtypes - ensures consistent observation dtypes
    3. CheckSpaces - validates observation and action spaces
    4. ClipAction - clips continuous actions to valid bounds

    Args:
        env: Raw environment instance.
        config: Configuration (unused currently, reserved for future wrappers).

    Returns:
        Fully wrapped environment.
    """
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.NormalizeAction(env, name)
    env = embodied.wrappers.UnifyDtypes(env)
    env = embodied.wrappers.CheckSpaces(env)
    for name, space in env.act_space.items():
        if not space.discrete:
            env = embodied.wrappers.ClipAction(env, name)
    return env


def get_spaces(config: elements.Config) -> tuple:
    """Get observation and action spaces by creating a temporary environment.

    Creates a single environment instance, extracts its spaces, and
    immediately closes it. This is used during agent initialization to
    determine the network architecture.

    Args:
        config: Full configuration with task settings.

    Returns:
        Tuple of (obs_space, act_space) dictionaries.
    """
    env = make_env(config, 0)
    notlog = lambda k: not k.startswith("log/")
    obs_space = {k: v for k, v in env.obs_space.items() if notlog(k)}
    act_space = {k: v for k, v in env.act_space.items() if k != "reset"}
    env.close()
    logger.info(
        "Extracted spaces: %d obs keys, %d act keys",
        len(obs_space),
        len(act_space),
    )
    return obs_space, act_space
