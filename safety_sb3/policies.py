"""Policies. Currently one: the two-player SAC policy.

:class:`TwoPlayerSACPolicy` is **SAC-only**, and the name says so deliberately.
It exists because the SAC-family two-player game needs ONE critic over the JOINT
action ``Q(s, [a_ctrl, a_dstb])`` — so both actors and that shared critic have to
be built together, inside a single policy object. The PPO-family two-player
learner has no use for it: PPO's critic is state-only (``V(s)``), so each player
gets an independent, ordinary single-player policy built over its own action
sub-space, and :class:`~safety_sb3.ppo_2p.AbstractPPO2P` simply holds two of
them. Naming this a bare ``TwoPlayerPolicy`` would overclaim.

It subclasses SB3's :class:`SACPolicy` so the two-player learners stay
plug-and-play for existing SB3 code: ``model.predict`` / save / load behave
normally and return the **control** action. Internally it holds two actors over
disjoint sub-action spaces and one twin critic over the FULL (concatenated)
action:

* ``self.actor``      — control actor (max-player), over the first ``ctrl_action_dim``
  action dims.  This is the deployable safety controller; ``predict`` uses it.
* ``self.dstb_actor`` — disturbance actor (min-player), over the remaining dims.
* ``self.critic`` / ``self.critic_target`` — ``Q(s, [a_ctrl, a_dstb])`` over the
  full action space.

The env's ``action_space`` is the concatenation ``Box(ctrl_dim + dstb_dim)``; the
env splits it and applies ctrl as control + dstb as a bounded disturbance.
``ctrl_action_dim`` tells the policy where to split (pass via ``policy_kwargs``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.type_aliases import Schedule
from stable_baselines3.sac.policies import Actor, SACPolicy
from torch import nn


class L2Normalize(nn.Module):
  """Scales each feature vector to unit L2 norm (no parameters).

  Penultimate normalization (Bjorck, Gomes & Weinberger, ICLR 2022): placed
  just before a network's last linear layer, it bounds that layer's output by
  its weight norm, so the pre-tanh mean (actor) or Q (critic) can't grow just
  because the hidden features do.
  """

  def forward(self, x):
    # clamp so an all-zero ReLU feature row stays finite
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


class TwoPlayerSACPolicy(SACPolicy):
  def __init__(self, *args, ctrl_action_dim: int, ctrl_penult_norm: bool = False,
               dstb_penult_norm: bool = False, critic_penult_norm: bool = False,
               **kwargs) -> None:
    # Must be set before super().__init__ → _build().
    self.ctrl_action_dim = int(ctrl_action_dim)
    # penultimate L2 normalization per network (see L2Normalize); off = stock SB3
    self.ctrl_penult_norm = bool(ctrl_penult_norm)
    self.dstb_penult_norm = bool(dstb_penult_norm)
    self.critic_penult_norm = bool(critic_penult_norm)
    super().__init__(*args, **kwargs)

  # --- helpers ---
  def _split_action_space(self) -> tuple[spaces.Box, spaces.Box]:
    full = self.action_space
    assert isinstance(full, spaces.Box) and full.shape is not None
    c = self.ctrl_action_dim
    assert 0 < c < full.shape[0], (
      f"ctrl_action_dim={c} must be in (0, {full.shape[0]}) for a "
      f"concatenated [ctrl, dstb] action space."
    )
    ctrl = spaces.Box(full.low[:c], full.high[:c], dtype=full.dtype)  # type: ignore[index]
    dstb = spaces.Box(full.low[c:], full.high[c:], dtype=full.dtype)  # type: ignore[index]
    return ctrl, dstb

  def _make_actor_for(self, action_space: spaces.Box, penult_norm: bool) -> Actor:
    actor_kwargs = self._update_features_extractor(self.actor_kwargs, None)
    actor_kwargs["action_space"] = action_space
    actor = Actor(**actor_kwargs)
    if penult_norm:
      # latent_pi feeds both the mean and the log-std heads
      actor.latent_pi.append(L2Normalize())
    return actor.to(self.device)

  @staticmethod
  def _normalize_critic(critic) -> None:
    """Puts L2Normalize before the last linear layer of each Q head, in place."""
    for idx, q_net in enumerate(critic.q_networks):
      layers = list(q_net)
      new_net = nn.Sequential(*layers[:-1], L2Normalize(), layers[-1])
      # replace both the registered submodule and the list entry
      setattr(critic, f"qf{idx}", new_net)
      critic.q_networks[idx] = new_net

  # --- build two actors + full critic ---
  def _build(self, lr_schedule: Schedule) -> None:
    ctrl_space, dstb_space = self._split_action_space()
    self._ctrl_space, self._dstb_space = ctrl_space, dstb_space

    # Control actor == self.actor (used by predict / deployment).
    self.actor = self._make_actor_for(ctrl_space, self.ctrl_penult_norm)
    self.actor.optimizer = self.optimizer_class(
      self.actor.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
    )
    # Disturbance actor (min-player).
    self.dstb_actor = self._make_actor_for(dstb_space, self.dstb_penult_norm)
    self.dstb_actor.optimizer = self.optimizer_class(
      self.dstb_actor.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
    )

    # Twin critic over the FULL concatenated action (own features extractor).
    self.critic = self.make_critic(features_extractor=None)
    self.critic_target = self.make_critic(features_extractor=None)
    if self.critic_penult_norm:
      # both copies, so the target's state dict keys match the critic's
      self._normalize_critic(self.critic)
      self._normalize_critic(self.critic_target)
    self.critic.optimizer = self.optimizer_class(
      list(self.critic.parameters()), lr=lr_schedule(1), **self.optimizer_kwargs
    )
    self.critic_target.load_state_dict(self.critic.state_dict())
    self.critic_target.set_training_mode(False)

  def _get_constructor_parameters(self) -> dict[str, Any]:
    data = super()._get_constructor_parameters()
    # the flags change the module layout, so a saved model must rebuild with them
    data.update(ctrl_action_dim=self.ctrl_action_dim, ctrl_penult_norm=self.ctrl_penult_norm,
                dstb_penult_norm=self.dstb_penult_norm, critic_penult_norm=self.critic_penult_norm)
    return data

  def set_training_mode(self, mode: bool) -> None:
    self.actor.set_training_mode(mode)
    self.dstb_actor.set_training_mode(mode)
    self.critic.set_training_mode(mode)
    self.training = mode

  @property
  def dstb_action_dim(self) -> int:
    assert self.action_space.shape is not None
    return int(self.action_space.shape[0]) - self.ctrl_action_dim

  def predict(self, observation, state=None, episode_start=None, deterministic=False):
    """Deployment: return the CONTROL action only (the safety controller, no
    adversary), in the control sub-space bounds.  Overrides SB3's predict, which
    would reshape the ctrl-dim output to the full concatenated action space."""
    self.set_training_mode(False)
    obs_tensor, vectorized = self.obs_to_tensor(observation)
    with __import__("torch").no_grad():
      actions = self.actor(obs_tensor, deterministic=deterministic)
    actions = actions.cpu().numpy().reshape((-1, self.ctrl_action_dim))
    low, high = self._ctrl_space.low, self._ctrl_space.high
    actions = low + 0.5 * (actions + 1.0) * (high - low)  # [-1,1] -> ctrl bounds
    actions = np.clip(actions, low, high)
    if not vectorized:
      actions = actions.squeeze(axis=0)
    return actions, state
