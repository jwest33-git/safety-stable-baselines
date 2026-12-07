"""Penultimate L2 normalization in the two-player SAC policy:
``ctrl_penult_norm`` / ``dstb_penult_norm`` / ``critic_penult_norm`` (policy
kwargs) put a unit-norm rescale before each network's last linear layer.
CPU only, on the two-player double integrator.

  python tests/test_penult_norm.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import torch as th

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from safety_sb3 import SafetySAC2P  # noqa: E402
from safety_sb3.policies import L2Normalize  # noqa: E402
from test_tensor_sac import DEV, TwoPlayerDoubleIntegratorEnv  # noqa: E402


def _model(steps=1_000, **flags):
  """A briefly trained SafetySAC2P with the given penult-norm flags."""
  env = TwoPlayerDoubleIntegratorEnv()
  policy_kwargs = dict(net_arch=[32, 32], **flags)
  model = SafetySAC2P(
    "MlpPolicy", env, ctrl_action_dim=1, buffer_size=20_000, batch_size=256,
    learning_starts=0, train_freq=1, gradient_steps=1, gamma=0.95,
    ent_coef="auto_0.1", min_alpha=1e-3, gamma_anneal=False,
    target_update_interval=1, learning_rate=3e-3,
    policy_kwargs=policy_kwargs, seed=0, device=DEV, verbose=0)
  model.learn(total_timesteps=steps, log_interval=None)
  return model


def _has_norm(module):
  # whether any L2Normalize sits inside a module
  return any(isinstance(m, L2Normalize) for m in module.modules())


def _obs(model, n=512):
  """Observations from the model's replay buffer."""
  return model.replay_buffer.sample(n).observations


def _latent(actor, obs):
  """An actor's penultimate features (the input to its mean head)."""
  with th.no_grad():
    return actor.latent_pi(actor.extract_features(obs, actor.features_extractor))


def test_off_by_default():
  model = _model(steps=300)
  policy = model.policy
  # stock layout everywhere
  assert not _has_norm(policy.actor)
  assert not _has_norm(policy.dstb_actor)
  assert not _has_norm(policy.critic)
  assert not _has_norm(policy.critic_target)


def test_actor_flags_are_independent():
  model = _model(steps=300, ctrl_penult_norm=True)
  assert _has_norm(model.policy.actor)
  assert not _has_norm(model.policy.dstb_actor)
  assert not _has_norm(model.policy.critic)
  model = _model(steps=300, dstb_penult_norm=True)
  assert not _has_norm(model.policy.actor)
  assert _has_norm(model.policy.dstb_actor)


def test_unit_features_and_bounded_mean():
  model = _model(ctrl_penult_norm=True, dstb_penult_norm=True, critic_penult_norm=True)
  obs = _obs(model)
  for actor in (model.policy.actor, model.policy.dstb_actor):
    latent = _latent(actor, obs)
    # every feature row has unit norm
    assert th.allclose(latent.norm(dim=1), th.ones(len(latent)), atol=1e-5)
    # so each pre-tanh mean is bounded by its head row's norm plus the bias
    with th.no_grad():
      mean = actor.mu(latent)
    bound = actor.mu.weight.norm(dim=1) + actor.mu.bias.abs()
    assert (mean.abs() <= bound + 1e-5).all()
  # trained without blowing up
  for p in model.policy.parameters():
    assert th.isfinite(p).all()


def test_critic_layout_and_target_sync():
  model = _model(steps=300, critic_penult_norm=True)
  critic = model.policy.critic
  target = model.policy.critic_target
  for net in list(critic.q_networks) + list(target.q_networks):
    layers = list(net)
    # the rescale sits right before the last linear layer
    assert isinstance(layers[-2], L2Normalize)
    assert isinstance(layers[-1], th.nn.Linear)
  # registered submodules are the same objects as the list entries
  assert critic.qf0 is critic.q_networks[0] and critic.qf1 is critic.q_networks[1]
  # the optimizer holds the critic's current parameters
  opt_ids = {id(p) for g in critic.optimizer.param_groups for p in g["params"]}
  assert opt_ids == {id(p) for p in critic.parameters()}
  # the target has the critic's keys, so Polyak updates line up
  assert set(critic.state_dict()) == set(target.state_dict())


def test_save_load_keeps_flags():
  model = _model(steps=300, ctrl_penult_norm=True, critic_penult_norm=True)
  obs = _obs(model, 64)
  with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "m.zip")
    model.save(path)
    # the tensor learners size their buffer from the env, so load needs one
    loaded = SafetySAC2P.load(path, env=TwoPlayerDoubleIntegratorEnv(), device=DEV)
  assert loaded.policy.ctrl_penult_norm and loaded.policy.critic_penult_norm
  assert not loaded.policy.dstb_penult_norm
  assert _has_norm(loaded.policy.actor) and _has_norm(loaded.policy.critic)
  with th.no_grad():
    before = model.policy.actor(obs, deterministic=True)
    after = loaded.policy.actor(obs, deterministic=True)
  assert th.allclose(before, after, atol=1e-6)


if __name__ == "__main__":
  test_off_by_default()
  test_actor_flags_are_independent()
  test_unit_features_and_bounded_mean()
  test_critic_layout_and_target_sync()
  test_save_load_keeps_flags()
  print("all penult-norm tests passed")
