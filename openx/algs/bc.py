import functools
from typing import Any, Dict, Tuple

import jax
import optax
from flax import linen as nn
from flax.training import train_state
from jax import numpy as jnp

from openx.networks.action_heads.core import ActionHead

from .core import Algorithm


class BehaviorCloningModel(nn.Module):
    """
    This is a Dummy Module that allows for factoring of encoding observations
    and predicting actions.
    """

    observation_encoder: nn.Module
    action_head: ActionHead

    def __call__(self, batch, train: bool = True, **kwargs):
        obs = self.observation_encoder(batch, train=train)
        return self.action_head.predict(obs, train=train, **kwargs)

    def loss(self, batch, train: bool = True):
        obs = self.observation_encoder(batch, train=train)
        return self.action_head.loss(obs, batch["action"], train=train)

    def loss_with_details(self, batch, train: bool = True):
        obs = self.observation_encoder(batch, train=train)
        return self.action_head.loss(obs, batch["action"], train=train, return_details=True)

    def loss_and_prediction(self, batch, train: bool = True, **kwargs):
        obs = self.observation_encoder(batch)
        loss = self.action_head.loss(obs, batch["action"], train=train)
        pred = self.action_head.predict(obs, train=train, **kwargs)
        return loss, pred

    def predict_with_confidence(self, batch, train: bool = True, **kwargs):
        assert hasattr(self.action_head, "predict_with_confidence")
        obs = self.observation_encoder(batch)
        return self.action_head.predict_with_confidence(obs, train=train, **kwargs)


class BehaviorCloning(Algorithm):
    def __init__(self, observation_encoder: nn.Module, action_head: nn.Module, action_groups: dict | None = None):
        self.model = BehaviorCloningModel(observation_encoder, action_head)
        # {name: (start, end)} slices of the action dim. Names must start with "left" / "right".
        # Setting this enables per-group logging (requires an action head with `return_details`, e.g. DDPM).
        self.action_groups = None if action_groups is None else {k: tuple(v) for k, v in action_groups.items()}

    def init(self, batch, tx: optax.GradientTransformation, rng: jax.Array) -> train_state.TrainState:
        """
        Returns a state object and initializes the model.
        """
        params = jax.jit(functools.partial(self.model.init, train=False, method="loss"))(rng, batch)
        return train_state.TrainState.create(
            apply_fn=functools.partial(self.model.apply, method="loss"), params=params, tx=tx
        )

    def train_step(
        self, state: train_state.TrainState, batch: Dict, rng: jax.Array
    ) -> Tuple[train_state.TrainState, Dict[str, jax.Array]]:
        """
        The main train step function. This should return a dictionary of metrics.
        """
        params_rng, dropout_rng = jax.random.split(rng)
        rngs = dict(params=params_rng, dropout=dropout_rng)
        detailed = self.action_groups is not None
        denom = jnp.clip(jnp.mean(batch["mask"]), a_min=1e-5, a_max=None)

        def _loss(params):
            if detailed:
                loss, err = self.model.apply(params, batch, rngs=rngs, train=True, method="loss_with_details")
            else:
                loss, err = state.apply_fn(params, batch, rngs=rngs, train=True), None
            loss = loss * batch["mask"]
            return jnp.mean(loss) / denom, err

        (loss, err), grads = jax.value_and_grad(_loss, has_aux=True)(state.params)
        new_state = state.apply_gradients(grads=grads)
        info = dict(loss=loss, grad_norm=optax.global_norm(grads))
        if detailed:
            err = jax.lax.stop_gradient(err)  # (B, T, D)
            for name, (lo, hi) in self.action_groups.items():
                info[f"loss_group/{name}"] = jnp.mean(batch["mask"] * err[..., lo:hi].sum(-1)) / denom
        return new_state, info

    def val_step(self, state: train_state.TrainState, batch: Dict, rng: jax.Array) -> Dict[str, jax.Array]:
        """
        Take a validation step and return a dictionary of metrics.
        """
        params_rng, dropout_rng = jax.random.split(rng)
        loss, pred = self.model.apply(
            state.params,
            batch,
            rngs=dict(params=params_rng, dropout=dropout_rng),
            train=False,
            method="loss_and_prediction",
        )
        denom = jnp.clip(jnp.mean(batch["mask"]), a_min=1e-5, a_max=None)
        loss = jnp.mean(loss * batch["mask"]) / denom
        sq = jnp.square(pred - batch["action"])  # (B, T, D)
        mse = jnp.mean(batch["mask"] * sq.sum(-1)) / denom
        info = dict(loss=loss, mse=mse)
        if self.action_groups is not None:
            for side in ("left", "right"):
                side_sq = sum(
                    sq[..., lo:hi].sum(-1) for name, (lo, hi) in self.action_groups.items() if name.startswith(side)
                )
                info[f"mse_{side}"] = jnp.mean(batch["mask"] * side_sq) / denom
        return info

    def predict(self, state: train_state.TrainState, batch: Dict, rng: jax.Array, **kwargs) -> Any:
        params_rng, dropout_rng = jax.random.split(rng)
        return self.model.apply(
            state.params, batch, rngs=dict(params=params_rng, dropout=dropout_rng), train=False, **kwargs
        )

    def predict_with_confidence(self, state: train_state.TrainState, batch: Dict, rng: jax.Array, **kwargs) -> Any:
        params_rng, dropout_rng = jax.random.split(rng)
        return self.model.apply(
            state.params,
            batch,
            rngs=dict(params=params_rng, dropout=dropout_rng),
            train=False,
            method="predict_with_confidence",
            **kwargs,
        )
