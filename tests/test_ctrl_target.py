"""The ctrl's next action in the two-player SAC backup: ``ctrl_target_tau``
(a Polyak-averaged ctrl copy picks it) and ``ctrl_target_noise`` /
``ctrl_target_noise_clip`` (clipped noise on it, target policy smoothing),
plus the ``train/ctrl_target_gap`` metric. CPU only, on the two-player double
integrator.

  python tests/test_ctrl_target.py
"""

from __future__ import annotations

import copy
import os
import sys
import tempfile

import torch as th

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from safety_sb3 import SafetySAC2P  # noqa: E402
from test_tensor_sac import DEV, TwoPlayerDoubleIntegratorEnv  # noqa: E402


def _model(**kw):
  """A briefly trained SafetySAC2P (real weights, a filled buffer, a logger)."""
  env = TwoPlayerDoubleIntegratorEnv()
  model = SafetySAC2P(
    "MlpPolicy", env, ctrl_action_dim=1, buffer_size=20_000, batch_size=256,
    learning_starts=0, train_freq=1, gradient_steps=1, gamma=0.95,
    ent_coef="auto_0.1", min_alpha=1e-3, gamma_anneal=False,
    target_update_interval=1,
    policy_kwargs=dict(net_arch=[32, 32]), seed=0, device=DEV, verbose=0, **kw)
  model.learn(total_timesteps=1_000, log_interval=None)
  return model


def _flat(params):
  # one vector of a module's parameters
  return th.cat([p.detach().reshape(-1).clone() for p in params])


def test_off_by_default():
  model = _model()
  # no averaged copy, no gap metric
  assert model._ctrl_actor_target is None
  model.train(gradient_steps=2, batch_size=256)
  assert "train/ctrl_target_gap" not in model.logger.name_to_value
  print("[ok] off by default: no averaged ctrl, no gap metric")


def test_polyak_follow():
  tau = 0.05
  model = _model(ctrl_target_tau=tau)
  target = model._ctrl_actor_target
  assert target is not None
  # no optimizer and no gradients on the copy
  assert target.optimizer is None
  assert all(not p.requires_grad for p in target.parameters())
  before = _flat(target.parameters())
  model.train(gradient_steps=1, batch_size=256)
  actor_now = _flat(model.actor.parameters())
  expected = (1.0 - tau) * before + tau * actor_now
  after = _flat(target.parameters())
  assert th.allclose(after, expected, atol=1e-6), (after - expected).abs().max()
  # it lags: not the actor itself
  assert not th.allclose(after, actor_now)
  print("[ok] ctrl_target_tau: target = (1-tau) target + tau actor per update")


def test_backup_uses_target():
  # identical models and RNG; only the backup's ctrl differs, so the critic does
  model = _model(ctrl_target_tau=0.05)
  twin = copy.deepcopy(model)
  # make the averaged copy clearly different from the actor in the twin
  with th.no_grad():
    for p in twin._ctrl_actor_target.parameters():
      p.add_(0.5)
  th.manual_seed(1)
  model.train(gradient_steps=1, batch_size=256)
  th.manual_seed(1)
  twin.train(gradient_steps=1, batch_size=256)
  a = _flat(model.critic.parameters())
  b = _flat(twin.critic.parameters())
  assert not th.allclose(a, b), "the backup ignores the averaged ctrl"
  print("[ok] the critic's backup takes the averaged ctrl's next action")


def test_noise_changes_backup():
  model = _model()
  noisy = copy.deepcopy(model)
  noisy.ctrl_target_noise = 0.2
  quiet = copy.deepcopy(model)
  th.manual_seed(2)
  quiet.train(gradient_steps=1, batch_size=256)
  th.manual_seed(2)
  noisy.train(gradient_steps=1, batch_size=256)
  a = _flat(quiet.critic.parameters())
  b = _flat(noisy.critic.parameters())
  assert th.isfinite(b).all()
  assert not th.allclose(a, b), "target noise does not reach the critic"
  print("[ok] ctrl_target_noise changes the critic's target")


def test_gap_logged():
  model = _model(ctrl_target_tau=0.05, ctrl_target_noise=0.2)
  model.train(gradient_steps=2, batch_size=256)
  gap = model.logger.name_to_value["train/ctrl_target_gap"]
  assert 0.0 <= gap < 2.0, gap
  print(f"[ok] train/ctrl_target_gap logged: {gap:.4f}")


def test_save_load():
  model = _model(ctrl_target_tau=0.05, ctrl_target_noise=0.2)
  with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "m.zip")
    model.save(path)
    loaded = SafetySAC2P.load(path, env=TwoPlayerDoubleIntegratorEnv(), device=DEV)
  # options restored, copy not saved
  assert loaded.ctrl_target_tau == 0.05 and loaded.ctrl_target_noise == 0.2
  assert loaded._ctrl_actor_target is None
  # a loaded model has no replay or logger until learn(); lend it the original's
  loaded.replay_buffer = model.replay_buffer
  loaded.set_logger(model.logger)
  # the first train() rebuilds it from the loaded actor (then one Polyak step)
  actor_before = _flat(loaded.actor.parameters())
  loaded.train(gradient_steps=1, batch_size=256)
  assert loaded._ctrl_actor_target is not None
  expected = 0.95 * actor_before + 0.05 * _flat(loaded.actor.parameters())
  assert th.allclose(_flat(loaded._ctrl_actor_target.parameters()), expected, atol=1e-6)
  print("[ok] save/load: options kept, averaged ctrl rebuilt from the loaded actor")


if __name__ == "__main__":
  th.manual_seed(0)
  test_off_by_default()
  test_polyak_follow()
  test_backup_uses_target()
  test_noise_changes_backup()
  test_gap_logged()
  test_save_load()
  print("ALL CTRL-TARGET TESTS PASSED")
