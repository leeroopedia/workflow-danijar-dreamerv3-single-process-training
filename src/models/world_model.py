"""
DreamerV3 World Model overview.

This module documents the RSSM (Recurrent State-Space Model) architecture
used as the world model in DreamerV3. The actual implementation lives in
the dreamerv3 package; this module provides a high-level reference and
parameter documentation.

Source reference: dreamerv3/rssm.py
"""

# ============================================================================
# RSSM World Model Architecture
# ============================================================================
#
# The RSSM is the core world model in DreamerV3. It learns to predict
# future latent states from past observations and actions, enabling
# policy optimization through imagined rollouts.
#
# State representation:
#   - Deterministic state (h_t): GRU hidden state, default 8192 dims
#   - Stochastic state (z_t): Discrete categorical, default 32 vars x 64 classes
#   - Combined feature: concat(h_t, flatten(z_t)) used as input to heads
#
# Key operations:
#   1. observe(carry, tokens, action, reset) -> (carry, entries, feat)
#      Process real observations through the model to update beliefs.
#
#   2. imagine(carry, policy, length) -> (carry, feat, action)
#      Roll out the model forward using a policy to generate imagined
#      trajectories for actor-critic training.
#
#   3. loss(carry, tokens, acts, reset) -> (carry, entries, losses, feat, metrics)
#      Compute dynamics (dyn) and representation (rep) KL divergence losses
#      between prior and posterior distributions.
#
# Dynamics core (block-diagonal GRU):
#   - Three input projections: deter, stoch, action -> hidden
#   - Block-diagonal linear layers (8 blocks by default)
#   - GRU-style gating: reset, candidate, update gates
#   - Output: updated deterministic state
#
# Loss terms:
#   - dyn: KL(sg(posterior) || prior)  - trains the dynamics model
#   - rep: KL(posterior || sg(prior))  - trains the encoder
#   - Both use free nats (default 1.0) to prevent posterior collapse
#
# ============================================================================

RSSM_DEFAULT_PARAMS = {
    "deter": 8192,
    "hidden": 1024,
    "stoch": 32,
    "classes": 64,
    "act": "silu",
    "norm": "rms",
    "unimix": 0.01,
    "outscale": 1.0,
    "imglayers": 2,
    "obslayers": 1,
    "dynlayers": 1,
    "absolute": False,
    "blocks": 8,
    "free_nats": 1.0,
}

# Model size presets (approximate parameter counts)
SIZE_PRESETS = {
    "1m": {"deter": 512, "hidden": 64, "classes": 4},
    "12m": {"deter": 2048, "hidden": 256, "classes": 16},
    "25m": {"deter": 3072, "hidden": 384, "classes": 24},
    "50m": {"deter": 4096, "hidden": 512, "classes": 32},
    "100m": {"deter": 6144, "hidden": 768, "classes": 48},
    "200m": {"deter": 8192, "hidden": 1024, "classes": 64},
    "400m": {"deter": 12288, "hidden": 1536, "classes": 96},
}
