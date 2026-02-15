"""
DreamerV3 Agent construction.

Factory function for creating the DreamerV3 agent with the full neural
network architecture: encoder (CNN/MLP), RSSM world model, decoder,
reward/continuation heads, actor-critic policy, and value networks.
The agent is wrapped with JAX JIT compilation and device sharding.

Source reference: dreamerv3/main.py (lines 127-149), dreamerv3/agent.py
"""

import logging
from typing import Dict, Tuple

import elements
import embodied

logger = logging.getLogger(__name__)


def make_agent(config: elements.Config) -> embodied.jax.Agent:
    """Construct the DreamerV3 agent from configuration.

    Creates a temporary environment to extract observation and action spaces,
    then builds the agent with the full architecture:

    - **Encoder**: CNN for images, MLP for vectors (with symlog preprocessing)
    - **RSSM**: Recurrent State-Space Model with block-diagonal GRU dynamics,
      discrete stochastic states (32 categories x 64 classes by default)
    - **Decoder**: Reconstructs observations from latent states
    - **Reward head**: Predicts rewards using symexp two-hot encoding
    - **Continuation head**: Predicts episode continuation probability
    - **Policy head**: Actor network outputting action distributions
    - **Value head**: Critic network with slow-moving EMA target

    The optimizer uses adaptive gradient clipping (AGC), RMS-based scaling,
    and configurable learning rate scheduling.

    Args:
        config: Full configuration with agent, env, and JAX settings.

    Returns:
        Initialized Agent wrapped by embodied.jax.Agent for JIT compilation.
    """
    from dreamerv3.agent import Agent
    from src.data.environment import make_env

    # Create temporary env to extract spaces
    env = make_env(config, 0)
    notlog = lambda k: not k.startswith("log/")
    obs_space = {k: v for k, v in env.obs_space.items() if notlog(k)}
    act_space = {k: v for k, v in env.act_space.items() if k != "reset"}
    env.close()

    if config.random_agent:
        logger.info("Using random agent (config.random_agent=True)")
        return embodied.RandomAgent(obs_space, act_space)

    agent = Agent(
        obs_space,
        act_space,
        elements.Config(
            **config.agent,
            logdir=config.logdir,
            seed=config.seed,
            jax=config.jax,
            batch_size=config.batch_size,
            batch_length=config.batch_length,
            replay_context=config.replay_context,
            report_length=config.report_length,
        ),
    )

    logger.info("Agent created with architecture:")
    logger.info("  RSSM: deter=%s, stoch=%s, classes=%s",
                config.agent.dyn.rssm.deter,
                config.agent.dyn.rssm.stoch,
                config.agent.dyn.rssm.classes)
    logger.info("  Encoder: %s (depth=%s)",
                config.agent.enc.typ,
                config.agent.enc.simple.depth)
    logger.info("  Observation spaces: %s", list(obs_space.keys()))
    logger.info("  Action spaces: %s", list(act_space.keys()))

    return agent
