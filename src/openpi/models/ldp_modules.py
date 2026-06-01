import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.shared import array_typing as at


class GeometricBottleneck(nnx.Module):
    """Projects visual tokens into geometry-focused latent tokens."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, rngs: nnx.Rngs):
        self.fc_in = nnx.Linear(in_dim, hidden_dim, rngs=rngs)
        self.fc_out = nnx.Linear(hidden_dim, out_dim, rngs=rngs)

    @at.typecheck
    def __call__(self, vision_tokens: at.Float[at.Array, "b n d"]) -> at.Float[at.Array, "b n g"]:
        # [B, N, D] -> [B, N, H] -> [B, N, G]
        hidden = nnx.swish(self.fc_in(vision_tokens))
        return self.fc_out(hidden)


class LDPDynamicsModel(nnx.Module):
    """Minimal latent dynamics model for Pi0.5 + LDP MVP."""

    def __init__(
        self,
        *,
        geo_dim: int,
        state_dim: int,
        action_horizon: int,
        action_dim: int,
        hidden_dim: int,
        rngs: nnx.Rngs,
    ):
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        input_dim = geo_dim + state_dim + action_horizon * action_dim
        self.fc_in = nnx.Linear(input_dim, hidden_dim, rngs=rngs)
        self.fc_mid = nnx.Linear(hidden_dim, hidden_dim, rngs=rngs)
        self.fc_next = nnx.Linear(hidden_dim, geo_dim, rngs=rngs)
        self.fc_energy = nnx.Linear(hidden_dim, 1, rngs=rngs)

    @staticmethod
    @at.typecheck
    def pool_geometry(z_geo_tokens: at.Float[at.Array, "b n g"]) -> at.Float[at.Array, "b g"]:
        # [B, N, G] -> [B, G]
        return jnp.mean(z_geo_tokens, axis=1)

    @at.typecheck
    def encode(
        self,
        z_geo_tokens: at.Float[at.Array, "b n g"],
        state: at.Float[at.Array, "b s"],
        actions: at.Float[at.Array, "b ah ad"],
    ) -> at.Float[at.Array, "b h"]:
        # [B, N, G] -> [B, G]
        z_geo = self.pool_geometry(z_geo_tokens)
        # [B, AH, AD] -> [B, AH*AD]
        actions_flat = actions.reshape(actions.shape[0], -1)
        # [B, G+S+AH*AD]
        features = jnp.concatenate([z_geo, state, actions_flat], axis=-1)
        hidden = nnx.swish(self.fc_in(features))
        return nnx.swish(self.fc_mid(hidden))

    @at.typecheck
    def predict_next_latent(
        self,
        z_geo_tokens: at.Float[at.Array, "b n g"],
        state: at.Float[at.Array, "b s"],
        actions: at.Float[at.Array, "b ah ad"],
    ) -> at.Float[at.Array, "b g"]:
        # [B, H] -> [B, G]
        hidden = self.encode(z_geo_tokens, state, actions)
        return self.fc_next(hidden)

    @at.typecheck
    def compute_implicit_energy(
        self,
        z_geo_tokens: at.Float[at.Array, "b n g"],
        state: at.Float[at.Array, "b s"],
        actions: at.Float[at.Array, "b ah ad"],
    ) -> at.Float[at.Array, " b"]:
        # [B, H] -> [B, 1] -> [B]
        hidden = self.encode(z_geo_tokens, state, actions)
        raw_energy = self.fc_energy(hidden)[..., 0]
        # Softplus keeps the energy landscape numerically stable and non-negative.
        return jax.nn.softplus(raw_energy)


@at.typecheck
def invariant_loss(
    z_geo: at.Float[at.Array, "b n g"], z_geo_aug: at.Float[at.Array, "b n g"]
) -> at.Float[at.Array, " b"]:
    # [B, N, G] pairwise MSE -> [B]
    return jnp.mean(jnp.square(z_geo - z_geo_aug), axis=(1, 2))


@at.typecheck
def dynamics_loss(
    z_next_pred: at.Float[at.Array, "b g"], z_next_gt: at.Float[at.Array, "b g"]
) -> at.Float[at.Array, " b"]:
    # [B, G] MSE -> [B]
    return jnp.mean(jnp.square(z_next_pred - z_next_gt), axis=-1)


@at.typecheck
def sigreg_loss(
    rng: at.KeyArrayLike,
    z_next_pred: at.Float[at.Array, "b g"],
    *,
    proj_dim: int,
    num_projections: int,
) -> at.Float[at.Array, ""]:
    """SIGReg-style 1D distribution matching to N(0, I)."""
    if num_projections <= 0:
        raise ValueError(f"num_projections must be > 0, got {num_projections}")
    if proj_dim <= 0:
        raise ValueError(f"proj_dim must be > 0, got {proj_dim}")

    feature_dim = z_next_pred.shape[-1]
    losses = []
    for _ in range(num_projections):
        rng, proj_rng = jax.random.split(rng)
        # [G, P]
        w = jax.random.normal(proj_rng, (feature_dim, proj_dim))
        w = w / jnp.sqrt(jnp.sum(jnp.square(w), axis=0, keepdims=True) + 1e-6)
        # [B, G] x [G, P] -> [B, P]
        projected = z_next_pred @ w
        mean = jnp.mean(projected, axis=0)
        var = jnp.var(projected, axis=0)
        losses.append(jnp.mean(jnp.square(mean)) + jnp.mean(jnp.square(var - 1.0)))
    return jnp.mean(jnp.stack(losses))
