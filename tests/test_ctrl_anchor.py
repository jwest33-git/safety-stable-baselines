"""The ctrl and dstb action anchors in the two-player SAC learners:
``ctrl_anchor_coef`` / ``dstb_anchor_coef`` (lambda * ||a_det - a_ref||^2 in
that actor's loss) and ``ctrl_anchor_every`` / ``dstb_anchor_every`` (env steps
between refreshes of the frozen copy), plus the ``train/ctrl_anchor_gap`` and
``train/dstb_anchor_gap`` metrics. CPU only, on the two-player double integrator.

  python tests/test_ctrl_anchor.py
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
    target_update_interval=1, learning_rate=3e-3,
    policy_kwargs=dict(net_arch=[32, 32]), seed=0, device=DEV, verbose=0, **kw)
  model.learn(total_timesteps=1_000, log_interval=None)
  return model


def _flat(params):
  # one vector of a module's parameters
  return th.cat([p.detach().reshape(-1).clone() for p in params])


def _det_gap(model, obs):
  """RMS gap between the ctrl's deterministic actions and its anchor's."""
  with th.no_grad():
    now = model.actor(obs, deterministic=True)
    ref = model._ctrl_anchor(obs, deterministic=True)
  return float((now - ref).pow(2).mean().sqrt())


def _obs(model, n=512):
  """Observations from the model's replay buffer."""
  return model.replay_buffer.sample(n).observations


def test_off_by_default():
  model = _model()
  # no anchor copy, no anchor metric
  assert model._ctrl_anchor is None
  model.train(gradient_steps=2, batch_size=256)
  assert model._ctrl_anchor is None
  assert "train/ctrl_anchor_gap" not in model.logger.name_to_value
  print("[ok] off by default: no anchor, no gap metric")


def test_frozen_copy():
  model = _model(ctrl_anchor_coef=1.0, ctrl_anchor_every=10**9)
  anchor = model._ctrl_anchor
  assert anchor is not None
  # no optimizer and no gradients on the copy
  assert anchor.optimizer is None
  assert all(not p.requires_grad for p in anchor.parameters())
  # the copy doesn't move while the ctrl trains
  before = _flat(anchor.parameters())
  model.train(gradient_steps=20, batch_size=256)
  assert model._ctrl_anchor is anchor
  assert th.equal(before, _flat(anchor.parameters()))
  assert "train/ctrl_anchor_gap" in model.logger.name_to_value
  print("[ok] the anchor is a frozen copy that training leaves alone")


def test_refresh():
  # a refresh every 100 env steps: the 1000-step learn() refreshed it, and
  # one more train() past the period retakes it from the current ctrl
  model = _model(ctrl_anchor_coef=1.0, ctrl_anchor_every=100)
  assert model._ctrl_anchor_step >= 900
  model.num_timesteps += 100
  model.train(gradient_steps=1, batch_size=256)
  assert model._ctrl_anchor_step == model.num_timesteps
  # just retaken (before this train's ctrl step): the gap is one ctrl step
  assert _det_gap(model, _obs(model)) < 0.05
  print("[ok] the anchor is retaken from the ctrl every ctrl_anchor_every steps")


def test_anchor_holds_ctrl():
  # the same model trained on with and without a strong anchor (no refresh):
  # the anchored ctrl stays much closer to where it started
  gaps = {}
  for coef in (0.0, 100.0):
    model = _model(ctrl_anchor_coef=1.0, ctrl_anchor_every=10**9)
    model.ctrl_anchor_coef = coef
    start = model._ctrl_anchor
    obs = _obs(model)
    model.train(gradient_steps=300, batch_size=256)
    # with coef 0 the copy isn't consulted, so measure against the start copy
    model._ctrl_anchor = start
    gaps[coef] = _det_gap(model, obs)
  assert gaps[100.0] < 0.5 * gaps[0.0], gaps
  print(f"[ok] the anchor holds the ctrl: gap {gaps[100.0]:.4f} vs {gaps[0.0]:.4f} free")


def test_save_load():
  model = _model(ctrl_anchor_coef=0.5, ctrl_anchor_every=500)
  with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "m.zip")
    model.save(path)
    loaded = SafetySAC2P.load(path, env=TwoPlayerDoubleIntegratorEnv(), device=DEV)
  # options kept, the copy not saved
  assert loaded.ctrl_anchor_coef == 0.5
  assert loaded.ctrl_anchor_every == 500
  assert loaded._ctrl_anchor is None
  # a loaded model has no replay or logger until learn(); lend it the original's
  loaded.replay_buffer = model.replay_buffer
  loaded.set_logger(model.logger)
  # the first train retakes it from the loaded ctrl
  loaded.train(gradient_steps=1, batch_size=256)
  assert loaded._ctrl_anchor is not None
  print("[ok] save/load: options kept, anchor retaken from the loaded ctrl")


def _dstb_gap(model, obs):
  """RMS gap between the dstb's deterministic actions and its anchor's."""
  with th.no_grad():
    now = model.dstb_actor(obs, deterministic=True)
    ref = model._dstb_anchor(obs, deterministic=True)
  return float((now - ref).pow(2).mean().sqrt())


def test_dstb_off_by_default():
  # the ctrl anchor alone leaves the dstb unanchored
  model = _model(ctrl_anchor_coef=1.0)
  model.train(gradient_steps=2, batch_size=256)
  assert model._dstb_anchor is None
  assert "train/dstb_anchor_gap" not in model.logger.name_to_value
  print("[ok] dstb anchor off by default")


def test_dstb_frozen_copy():
  model = _model(dstb_anchor_coef=1.0, dstb_anchor_every=10**9)
  anchor = model._dstb_anchor
  assert anchor is not None
  assert anchor.optimizer is None
  assert all(not p.requires_grad for p in anchor.parameters())
  # the ctrl anchor stays off
  assert model._ctrl_anchor is None
  before = _flat(anchor.parameters())
  model.train(gradient_steps=20, batch_size=256)
  assert model._dstb_anchor is anchor
  assert th.equal(before, _flat(anchor.parameters()))
  assert "train/dstb_anchor_gap" in model.logger.name_to_value
  print("[ok] the dstb anchor is a frozen copy that training leaves alone")


def test_dstb_refresh():
  model = _model(dstb_anchor_coef=1.0, dstb_anchor_every=100)
  assert model._dstb_anchor_step >= 900
  model.num_timesteps += 100
  model.train(gradient_steps=1, batch_size=256)
  assert model._dstb_anchor_step == model.num_timesteps
  assert _dstb_gap(model, _obs(model)) < 0.05
  print("[ok] the dstb anchor is retaken every dstb_anchor_every steps")


def test_dstb_anchor_holds_dstb():
  gaps = {}
  for coef in (0.0, 100.0):
    model = _model(dstb_anchor_coef=1.0, dstb_anchor_every=10**9)
    model.dstb_anchor_coef = coef
    start = model._dstb_anchor
    obs = _obs(model)
    model.train(gradient_steps=300, batch_size=256)
    # with coef 0 the copy isn't consulted, so measure against the start copy
    model._dstb_anchor = start
    gaps[coef] = _dstb_gap(model, obs)
  assert gaps[100.0] < 0.5 * gaps[0.0], gaps
  print(f"[ok] the anchor holds the dstb: gap {gaps[100.0]:.4f} vs {gaps[0.0]:.4f} free")


def test_dstb_save_load():
  model = _model(dstb_anchor_coef=0.5, dstb_anchor_every=500)
  with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "m.zip")
    model.save(path)
    loaded = SafetySAC2P.load(path, env=TwoPlayerDoubleIntegratorEnv(), device=DEV)
  assert loaded.dstb_anchor_coef == 0.5
  assert loaded.dstb_anchor_every == 500
  assert loaded._dstb_anchor is None
  loaded.replay_buffer = model.replay_buffer
  loaded.set_logger(model.logger)
  loaded.train(gradient_steps=1, batch_size=256)
  assert loaded._dstb_anchor is not None
  print("[ok] dstb save/load: options kept, anchor retaken from the loaded dstb")


def _logstd_gap(actor, anchor, obs):
  """RMS gap between an actor's log std and its anchor's."""
  with th.no_grad():
    _, log_std, _ = actor.get_action_dist_params(obs)
    _, ref_log_std, _ = anchor.get_action_dist_params(obs)
  return float((log_std - ref_log_std).pow(2).mean().sqrt())


def test_anchor_terms():
  model = _model(ctrl_anchor_coef=1.0, dstb_anchor_coef=1.0, ctrl_anchor_every=10**9,
                 dstb_anchor_every=10**9)
  obs = _obs(model)
  for actor, anchor in ((model.actor, model._ctrl_anchor),
                        (model.dstb_actor, model._dstb_anchor)):
    # the deterministic action is the squashed mean
    with th.no_grad():
      mean, log_std, _ = actor.get_action_dist_params(obs)
      assert th.allclose(actor(obs, deterministic=True), th.tanh(mean), atol=1e-6)
    # all three terms vanish against the actor's own copy
    terms = SafetySAC2P._anchor_terms(actor, copy.deepcopy(actor), obs)
    assert all(abs(float(t)) < 1e-6 for t in terms), terms
  # the KL matches torch.distributions on a moved ctrl
  model.train(gradient_steps=50, batch_size=256)
  _, _, kl = SafetySAC2P._anchor_terms(model.actor, model._ctrl_anchor, obs)
  with th.no_grad():
    mean, log_std, _ = model.actor.get_action_dist_params(obs)
    ref_mean, ref_log_std, _ = model._ctrl_anchor.get_action_dist_params(obs)
  now = th.distributions.Normal(mean, log_std.exp())
  ref = th.distributions.Normal(ref_mean, ref_log_std.exp())
  expected = th.distributions.kl_divergence(now, ref).sum(dim=1).mean()
  assert float(kl) > 0
  assert abs(float(kl) - float(expected)) < 1e-4 * max(1.0, float(expected)), (kl, expected)
  print(f"[ok] anchor terms: det = tanh(mean), zero at the copy, KL {float(kl):.4f} matches torch")


def test_bad_kind():
  try:
    _model(ctrl_anchor_kind="wasserstein")
  except ValueError:
    print("[ok] an unknown anchor kind is refused")
    return
  raise AssertionError("an unknown anchor kind was accepted")


def test_logstd_anchor_holds_std():
  # mean anchor on both actors, with and without the log std term: the log std
  # term keeps both stds near the anchor's
  gaps = {}
  for coef in (0.0, 100.0):
    model = _model(ctrl_anchor_coef=1.0, dstb_anchor_coef=1.0, ctrl_anchor_every=10**9,
                   dstb_anchor_every=10**9, ctrl_anchor_logstd_coef=coef,
                   dstb_anchor_logstd_coef=coef)
    obs = _obs(model)
    model.train(gradient_steps=300, batch_size=256)
    gaps[coef] = (_logstd_gap(model.actor, model._ctrl_anchor, obs),
                  _logstd_gap(model.dstb_actor, model._dstb_anchor, obs))
    assert "train/dstb_anchor_logstd_gap" in model.logger.name_to_value
  for i in (0, 1):
    assert gaps[100.0][i] < 0.5 * gaps[0.0][i], gaps
  print(f"[ok] the log std anchor holds both stds: ctrl {gaps[100.0][0]:.4f} vs "
        f"{gaps[0.0][0]:.4f}, dstb {gaps[100.0][1]:.4f} vs {gaps[0.0][1]:.4f}")


def test_kl_anchor_holds_both():
  # a strong KL anchor holds mean and std; the mean anchor alone leaves the std
  gaps = {}
  for kind, coef in (("mean", 100.0), ("kl", 100.0)):
    model = _model(ctrl_anchor_coef=coef, dstb_anchor_coef=coef, ctrl_anchor_every=10**9,
                   dstb_anchor_every=10**9, ctrl_anchor_kind=kind, dstb_anchor_kind=kind)
    obs = _obs(model)
    model.train(gradient_steps=300, batch_size=256)
    gaps[kind] = (_det_gap(model, obs), _dstb_gap(model, obs),
                  _logstd_gap(model.actor, model._ctrl_anchor, obs),
                  _logstd_gap(model.dstb_actor, model._dstb_anchor, obs))
    assert "train/ctrl_anchor_kl" in model.logger.name_to_value
  # the KL anchor holds the means about as well and the stds better
  assert gaps["kl"][0] < 0.05 and gaps["kl"][1] < 0.05, gaps
  assert gaps["kl"][2] < gaps["mean"][2] and gaps["kl"][3] < gaps["mean"][3], gaps
  print("[ok] the KL anchor holds means and stds: "
        + ", ".join(f"{k} mean {v[0]:.4f}/{v[1]:.4f} std {v[2]:.4f}/{v[3]:.4f}"
                    for k, v in gaps.items()))


if __name__ == "__main__":
  test_off_by_default()
  test_frozen_copy()
  test_refresh()
  test_anchor_holds_ctrl()
  test_save_load()
  test_dstb_off_by_default()
  test_dstb_frozen_copy()
  test_dstb_refresh()
  test_dstb_anchor_holds_dstb()
  test_dstb_save_load()
  test_anchor_terms()
  test_bad_kind()
  test_logstd_anchor_holds_std()
  test_kl_anchor_holds_both()
