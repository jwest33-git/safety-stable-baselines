"""Two-player (adversarial) SAC — the **2P** half of the SAC family.

    AbstractSAC                 (sac_base.py)
    └─ AbstractSAC2P            two actors, two entropy temps, ONE joint critic
        ├─ SafetySAC2P          _MODE = AVOID          (ISAACS proper)
        └─ ReachAvoidSAC2P      _MODE = REACH_AVOID    (Gameplay Filters)

Control actor (max-player) and disturbance actor (min-player) share one twin
critic over the full concatenated action ``Q(s, [a_ctrl, a_dstb])``. Each actor
has its own entropy coefficient / target entropy (ctrl: ``-ctrl_dim``, dstb:
``-dstb_dim``). Uses :class:`~safety_sb3.policies.TwoPlayerSACPolicy` (two
sub-space actors + one full critic).

Soft max-min value used in the critic target::

    V'  = min(Q1', Q2')  - α_ctrl·logπ_ctrl(s')  + α_dstb·logπ_dstb(s')
    y   = backups.target(mode, g, V', ...)       (avoid | reach-avoid)

(The ctrl entropy raises the value as a max-player bonus; the dstb entropy raises
the min as a min-player softening — same convention as the single-player learner
adding ctrl entropy to ``next_q``.)

**This is the minimax game as ISAACS formulates it**, and it is NOT the same
object as :mod:`safety_sb3.ppo_2p` even though both hold two actors. Because
SAC's critic takes the action, this one ``Q`` *is* the game value and both actors
differentiate through it; nothing needs scheduling, and replay makes the learner
indifferent to whose policy produced the data. The on-policy two-player learner
has two state-only ``V(s)`` nets, two rollout buffers and a phase machine, and is
an alternating best-response approximation. See :mod:`safety_sb3.ppo_2p` for the
full comparison and for why there is deliberately no shared
``AbstractTwoPlayer`` base.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3.common.utils import polyak_update, update_learning_rate

from . import backups
from .leaderboard import Leaderboard, LeagueEvaluator
from .policies import TwoPlayerSACPolicy
from .sac_base import AbstractSAC


class AbstractSAC2P(AbstractSAC):
  """Two-player off-policy game; the backup is chosen by ``_MODE``."""

  policy_aliases = {"MlpPolicy": TwoPlayerSACPolicy,
                    "MultiInputPolicy": TwoPlayerSACPolicy}

  def __init__(
    self,
    policy,
    env,
    *,
    ctrl_action_dim: int | None = None,  # None only on load (restored from policy_kwargs)
    ctrl_update_period: int = 1,
    dstb_update_period: int = 1,
    # --- per-network / per-actor learning rates ---
    # Each is None -> falls back to the shared ``learning_rate``.
    # ``dstb_learning_rate`` is the dstb ACTOR lr; ``ent_coef_lr`` /
    # ``dstb_ent_coef_lr`` are the ctrl / dstb ENTROPY (alpha) optimizer lrs.
    # The ctrl actor always uses the shared ``learning_rate``.
    critic_learning_rate: float | None = None,
    dstb_learning_rate: float | None = None,
    ent_coef_lr: float | None = None,
    dstb_ent_coef_lr: float | None = None,
    # --- optional StepLR decay for the ctrl/dstb/critic optimizers ---
    # OFF by default (constant lr). When on, each lr decays by ``lr_decay`` every
    # ``lr_period`` env-steps toward ``lr_end`` (reference StepLR). The entropy
    # (alpha) lrs stay constant -- an alpha-lr schedule is a follow-up.
    lr_schedule: bool = False,
    lr_period: int = 1_000_000,
    lr_decay: float = 0.1,
    lr_end: float = 0.0,
    # --- league ---
    use_leaderboard: bool = False,
    leaderboard_eval_env=None,
    save_top_k_ctrl: int = 5,
    save_top_k_dstb: int = 5,
    softmax_rationality: float = 3.0,
    leaderboard_freq: int = 10_000,
    n_eval_episodes: int = 10,
    leaderboard_dir: str = "sac_2p_leaderboard",
    # --- disturbance exploration ---
    # dstb_min_alpha: the dstb entropy temperature's own floor. None -> the
    # shared ``min_alpha``; <= 0 -> no floor; > 0 -> that floor. The dstb Q
    # slope can sit far below the shared floor, letting entropy swamp it.
    # dstb_alpha_reset: whether a gamma jump resets the dstb temperature to its
    # init value (the ctrl temperature is always reset).
    # league_deterministic: roll out an ARCHIVED league dstb at its
    # deterministic action (as the league scores it) instead of sampling it.
    # The current dstb is always sampled, for exploration.
    # dstb_target_entropy: the entropy the dstb temperature tunes toward.
    # None -> -dstb_dim. Lower keeps the dstb noise small next to its mean.
    dstb_min_alpha: float | None = None,
    dstb_alpha_reset: bool = True,
    league_deterministic: bool = False,
    dstb_target_entropy: float | None = None,
    # --- control exploration (same meaning as the dstb options above) ---
    # ctrl_min_alpha: the ctrl temperature's own floor (None -> shared
    # min_alpha, <= 0 -> none). ctrl_alpha_reset: whether a gamma jump resets
    # it. ctrl_target_entropy: its tuning target (None -> -ctrl_action_dim).
    ctrl_min_alpha: float | None = None,
    ctrl_alpha_reset: bool = True,
    ctrl_target_entropy: float | None = None,
    # --- ctrl action anchor ---
    # ctrl_anchor_coef (lambda): > 0 adds
    #   lambda * E_s ||a_det(s) - a_ref(s)||^2
    # to the ctrl actor loss, with a_det the ctrl's deterministic (squashed
    # mean) action and a_ref that of a frozen copy of the ctrl. Where the
    # critic's slope in the ctrl action is under about 2 * lambda * |a - a_ref|,
    # the anchor wins and the ctrl stays put; a steeper slope still moves it.
    # 0: off. It may be changed between train() calls (e.g. by a callback).
    # ctrl_anchor_every: env steps between anchor refreshes (the copy is
    # replaced by the current ctrl). The first copy is made at the first
    # train() with lambda > 0.
    ctrl_anchor_coef: float = 0.0,
    ctrl_anchor_every: int = 2_000_000,
    # --- dstb action anchor ---
    # the same anchor on the dstb actor: dstb_anchor_coef * E_s ||d_det - d_ref||^2
    # added to the dstb actor loss, d_ref from a frozen dstb copy retaken every
    # dstb_anchor_every env steps. A soft alternative to freezing the dstb.
    dstb_anchor_coef: float = 0.0,
    dstb_anchor_every: int = 2_000_000,
    # --- what the anchors hold (both actors, active while that coef > 0) ---
    # <actor>_anchor_kind "mean": coef * ||a_det - a_ref||^2 on the squashed
    #   mean action (above), plus <actor>_anchor_logstd_coef *
    #   ||log_std - log_std_ref||^2 (summed over action dims, mean over states)
    #   so the std can't wander while the mean is held.
    # "kl": coef * KL(pi || pi_ref) of the pre-squash Gaussians (the tanh is
    #   the same bijection for both, so this is also the squashed KL); with the
    #   reference in the denominator, a mean move costs (d mu)^2 / (2 sigma_ref^2)
    #   whatever the current std. The logstd coef is then unused.
    ctrl_anchor_kind: str = "mean",
    ctrl_anchor_logstd_coef: float = 0.0,
    dstb_anchor_kind: str = "mean",
    dstb_anchor_logstd_coef: float = 0.0,
    # --- the critic's level (both off by default) ---
    # soft_target: the entropy term the critic target adds to V',
    #   soft = -alpha_c * logpi_c(s') + alpha_d * logpi_d(s').
    #   "keep" as above; "center" subtracts its batch mean (the uniform push on
    #   the critic's level goes, the differences between rows stay); "drop"
    #   leaves it out of the target. The actors' entropy losses and the
    #   temperatures are unchanged in every mode.
    # reservoir_loss_center: on a replay buffer that appends reservoir rows at
    #   the end of each batch and sets ``last_n_res`` (their count), those rows'
    #   TD errors lose their batch mean before squaring, so they put no net
    #   gradient on a uniform shift of Q: the reservoir shapes differences
    #   between states and actions, the main rows set the level.
    # twin_target: how V' reads the twin target heads.
    #   "min" (clipped double-Q) uses min_i Q_target_i; each row's twin gap
    #   min - mean of the heads (<= 0) pushes its target down.
    #   "center" adds back the main rows' mean gap: the uniform downward push
    #   on the level goes, the per-row pessimism differences stay (rows where
    #   the heads disagree more stay lower). The mean is over the main rows
    #   only, so the reservoir rows' larger gaps don't lift the main rows.
    soft_target: str = "keep",
    reservoir_loss_center: bool = False,
    twin_target: str = "min",
    **kwargs,
  ) -> None:
    for kind in (ctrl_anchor_kind, dstb_anchor_kind):
      if kind not in ("mean", "kl"):
        raise ValueError(f"anchor kind {kind!r} is not 'mean' or 'kl'")
    if soft_target not in ("keep", "center", "drop"):
      raise ValueError(f"soft_target {soft_target!r} is not 'keep', 'center' or 'drop'")
    if twin_target not in ("min", "center"):
      raise ValueError(f"twin_target {twin_target!r} is not 'min' or 'center'")
    self.soft_target = soft_target
    self.reservoir_loss_center = bool(reservoir_loss_center)
    self.twin_target = twin_target
    self.ctrl_anchor_kind = ctrl_anchor_kind
    self.ctrl_anchor_logstd_coef = float(ctrl_anchor_logstd_coef)
    self.dstb_anchor_kind = dstb_anchor_kind
    self.dstb_anchor_logstd_coef = float(dstb_anchor_logstd_coef)
    self.ctrl_anchor_coef = float(ctrl_anchor_coef)
    self.ctrl_anchor_every = int(ctrl_anchor_every)
    # the frozen ctrl copy and the env step it was taken at (not saved: a
    # loaded model takes a fresh copy of its loaded ctrl)
    self._ctrl_anchor = None
    self._ctrl_anchor_step = 0
    self.dstb_anchor_coef = float(dstb_anchor_coef)
    self.dstb_anchor_every = int(dstb_anchor_every)
    # the frozen dstb copy and its env step (not saved either)
    self._dstb_anchor = None
    self._dstb_anchor_step = 0
    self._dstb_min_alpha_arg = None if dstb_min_alpha is None else float(dstb_min_alpha)
    self._dstb_target_entropy_arg = (
      None if dstb_target_entropy is None else float(dstb_target_entropy))
    self.dstb_alpha_reset = bool(dstb_alpha_reset)
    self._ctrl_min_alpha_arg = None if ctrl_min_alpha is None else float(ctrl_min_alpha)
    self._ctrl_target_entropy_arg = (
      None if ctrl_target_entropy is None else float(ctrl_target_entropy))
    self.ctrl_alpha_reset = bool(ctrl_alpha_reset)
    self.league_deterministic = bool(league_deterministic)
    self.ctrl_action_dim = None if ctrl_action_dim is None else int(ctrl_action_dim)
    self.ctrl_update_period = int(ctrl_update_period)
    self.dstb_update_period = int(dstb_update_period)
    # Raw per-network lr args (None = fall back to shared learning_rate); the
    # numeric lrs are resolved in _setup_model once self.lr_schedule exists.
    self._critic_lr_arg = critic_learning_rate
    self._dstb_lr_arg = dstb_learning_rate
    self._ent_coef_lr_arg = ent_coef_lr
    self._dstb_ent_coef_lr_arg = dstb_ent_coef_lr
    # StepLR decay config for the ctrl/dstb/critic optimizers.
    self._lr_schedule_on = bool(lr_schedule)
    self._lr_period = max(1, int(lr_period))
    self._lr_decay = float(lr_decay)
    self._lr_end = float(lr_end)
    self.use_leaderboard = bool(use_leaderboard)
    self._lb_eval_env = leaderboard_eval_env
    self._lb_cfg = dict(
      save_top_k_ctrl=save_top_k_ctrl,
      save_top_k_dstb=save_top_k_dstb,
      softmax_rationality=softmax_rationality,
      model_dir=leaderboard_dir,
    )
    self.leaderboard_freq = int(leaderboard_freq)
    self.n_eval_episodes = int(n_eval_episodes)
    self._next_lb_step = self.leaderboard_freq
    self._rollout_dstb = None  # scratch dstb actor for the current rollout (None = current)
    policy_kwargs = dict(kwargs.pop("policy_kwargs", None) or {})
    if self.ctrl_action_dim is not None:
      policy_kwargs["ctrl_action_dim"] = self.ctrl_action_dim
    super().__init__(policy, env, policy_kwargs=policy_kwargs, **kwargs)

  def _setup_model(self) -> None:
    # On load, ctrl_action_dim is restored into policy_kwargs before _setup_model.
    if self.ctrl_action_dim is None:
      self.ctrl_action_dim = self.policy_kwargs.get("ctrl_action_dim")
    assert self.ctrl_action_dim is not None, (
      "ctrl_action_dim is required (the number of leading control action dims)."
    )
    super()._setup_model()  # sets ctrl entropy (target = -full_dim) and aliases
    # Resolve the per-network / per-actor lrs now that self.lr_schedule exists.
    # None -> shared learning_rate. ``_ctrl_lr`` is the shared value; the ctrl
    # entropy lr (``_ent_coef_lr``) is read by AbstractSAC._reset_entropy_temp.
    shared_lr = float(self.lr_schedule(1))
    self._ctrl_lr = shared_lr
    self._critic_lr = shared_lr if self._critic_lr_arg is None else float(self._critic_lr_arg)
    self._dstb_lr = shared_lr if self._dstb_lr_arg is None else float(self._dstb_lr_arg)
    self._ent_coef_lr = shared_lr if self._ent_coef_lr_arg is None else float(self._ent_coef_lr_arg)
    self._dstb_ent_coef_lr = (
      shared_lr if self._dstb_ent_coef_lr_arg is None else float(self._dstb_ent_coef_lr_arg))
    # SB3 only defines ent_coef_tensor for FIXED ent_coef; default it for "auto".
    if not hasattr(self, "ent_coef_tensor"):
      self.ent_coef_tensor = None
    self.dstb_actor = self.policy.dstb_actor
    dstb_dim = self.policy.dstb_action_dim

    # Per-actor target entropies (SB3 set ctrl to -full_dim).
    # ctrl: -ctrl_action_dim unless ctrl_target_entropy was given
    ctrl_target_arg = getattr(self, "_ctrl_target_entropy_arg", None)
    if ctrl_target_arg is None:
      self.target_entropy = float(-self.ctrl_action_dim)
    else:
      self.target_entropy = ctrl_target_arg
    # dstb: -dstb_dim unless dstb_target_entropy was given
    target_arg = getattr(self, "_dstb_target_entropy_arg", None)
    self.dstb_target_entropy = float(-dstb_dim) if target_arg is None else target_arg

    # Disturbance entropy coefficient (mirror SB3's ctrl setup).
    self.dstb_log_ent_coef = None
    self.dstb_ent_coef_optimizer = None
    self.dstb_ent_coef_tensor = None
    if isinstance(self.ent_coef, str) and self.ent_coef.startswith("auto"):
      init_value = 1.0
      if "_" in self.ent_coef:
        init_value = float(self.ent_coef.split("_")[1])
      self.dstb_log_ent_coef = th.log(
        th.ones(1, device=self.device) * init_value
      ).requires_grad_(True)
      self.dstb_ent_coef_optimizer = th.optim.Adam(
        [self.dstb_log_ent_coef], lr=self._dstb_ent_coef_lr
      )
    else:
      self.dstb_ent_coef_tensor = th.tensor(float(self.ent_coef), device=self.device)

    # The dstb temperature's floor in log space (the shared ceiling still
    # applies). None arg -> the shared floor set by _setup_entropy_bounds.
    if self._dstb_min_alpha_arg is None:
      self._dstb_log_min_alpha = self._log_min_alpha
    elif self._dstb_min_alpha_arg <= 0:
      self._dstb_log_min_alpha = None
    else:
      self._dstb_log_min_alpha = math.log(self._dstb_min_alpha_arg)
    # the ctrl temperature's floor, resolved the same way
    ctrl_min_arg = getattr(self, "_ctrl_min_alpha_arg", None)
    if ctrl_min_arg is None:
      self._ctrl_log_min_alpha = self._log_min_alpha
    elif ctrl_min_arg <= 0:
      self._ctrl_log_min_alpha = None
    else:
      self._ctrl_log_min_alpha = math.log(ctrl_min_arg)

    # Snapshot the dstb init entropy temperature so a gamma jump can reset it
    # too (the ctrl init is snapshotted in AbstractSAC._setup_entropy_bounds).
    self._init_dstb_log_ent_coef = (
      None if self.dstb_log_ent_coef is None
      else self.dstb_log_ent_coef.detach().clone())

    # TwoPlayerSACPolicy._build built actor/dstb_actor/critic at the shared lr,
    # and SB3 built the ctrl ent_coef optimizer at the shared lr; stamp the
    # dedicated lrs so they hold even before the first train() step (the dstb ent
    # optimizer was already built at its dedicated lr above). The ctrl actor
    # keeps the shared lr.
    update_learning_rate(self.critic.optimizer, self._critic_lr)
    update_learning_rate(self.dstb_actor.optimizer, self._dstb_lr)
    if self.ent_coef_optimizer is not None:
      update_learning_rate(self.ent_coef_optimizer, self._ent_coef_lr)

    if self.use_leaderboard:
      self._leaderboard = Leaderboard(seed=self.seed or 0, **self._lb_cfg)
      self._scratch_ctrl = copy.deepcopy(self.policy.actor)
      self._scratch_dstb = copy.deepcopy(self.policy.dstb_actor)
      # The league's estimator. Everything about scoring lives in
      # leaderboard.py; this class only decides WHEN to refresh the board.
      self._league_eval = LeagueEvaluator(
        env=self._lb_eval_env,
        device=self.device,
        n_eval_episodes=self.n_eval_episodes,
        dstb_action_dim=self.policy.dstb_action_dim,
        unscale_action=self.policy.unscale_action,
        success=self._league_success,
        obs_normalizer=lambda: (self.env if hasattr(self.env, "normalize_obs")
                                else None),
      )

  # --- the league's win condition -------------------------------------------
  # The avoid game has no target set, so survival IS the win. ReachAvoidSAC2P
  # overrides this with the extra reach requirement. Passing the rule to the
  # evaluator (rather than a mode flag) is what lets both modes share one
  # scorer without either of them carrying the other's machinery.

  @staticmethod
  def _league_success(safe, reached):
    return safe

  # --- league: roll out against a sampled past disturbance ---
  def _resample_rollout_dstb(self) -> None:
    step = self._leaderboard.sample_dstb_step()
    if step is None:
      self._rollout_dstb = None  # use the current dstb actor
    else:
      self._leaderboard.load_actor(self._scratch_dstb, "dstb", step)
      self._scratch_dstb.set_training_mode(False)
      self._rollout_dstb = self._scratch_dstb

  def collect_rollouts(self, env, callback, train_freq, replay_buffer, action_noise=None, learning_starts=0, log_interval=None):
    if self.use_leaderboard and self.num_timesteps >= learning_starts:
      self._resample_rollout_dstb()
    out = super().collect_rollouts(
      env, callback, train_freq, replay_buffer,
      action_noise=action_noise, learning_starts=learning_starts, log_interval=log_interval,
    )
    if (
      self.use_leaderboard
      and self._lb_eval_env is not None
      and self.num_timesteps >= self._next_lb_step
    ):
      self._leaderboard_step()
      self._next_lb_step += self.leaderboard_freq
    return out

  def _leaderboard_step(self) -> None:
    """Refresh the live frontier of the board, then admit/evict.

    Only the current ctrl's row and the current dstb's column are recomputed —
    archived-vs-archived cells are carried over by :meth:`Leaderboard.prune`, so
    each refresh costs ``nc + nd + 2`` evaluations rather than a full matrix.
    """
    lb = self._leaderboard
    ev = self._league_eval
    step = self.num_timesteps
    nc, nd, kc, kd = len(lb.ctrl_steps), len(lb.dstb_steps), lb.kc, lb.kd
    ctrl_cur, dstb_cur = self.policy.actor, self.policy.dstb_actor
    # current ctrl (row kc) vs each opponent
    for j in range(nd):
      lb.load_actor(self._scratch_dstb, "dstb", lb.dstb_steps[j])
      lb.set_score(kc, j, ev.score(ctrl_cur, self._scratch_dstb))
    lb.set_score(kc, kd, ev.score(ctrl_cur, dstb_cur))  # current dstb
    lb.set_score(kc, kd + 1, ev.score(ctrl_cur, None))  # dummy
    # each saved ctrl vs current dstb (col kd)
    for i in range(nc):
      lb.load_actor(self._scratch_ctrl, "ctrl", lb.ctrl_steps[i])
      lb.set_score(i, kd, ev.score(self._scratch_ctrl, dstb_cur))
    lb.prune(step, ctrl_cur, dstb_cur)
    self.logger.record("leaderboard/n_ctrl", len(lb.ctrl_steps))
    self.logger.record("leaderboard/n_dstb", len(lb.dstb_steps))

  # --- rollout: sample ctrl + dstb, concatenate ---
  def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
    if self.num_timesteps < learning_starts and not (
      self.use_sde and self.use_sde_at_warmup
    ):
      unscaled = np.array([self.action_space.sample() for _ in range(n_envs)])
      scaled = self.policy.scale_action(unscaled)
    else:
      obs_tensor, _ = self.policy.obs_to_tensor(self._last_obs)
      archived = self._rollout_dstb is not None
      dstb_net = self._rollout_dstb if archived else self.policy.dstb_actor
      # an archived league dstb plays its deterministic action when asked
      dstb_det = archived and self.league_deterministic
      with th.no_grad():
        ctrl = self.policy.actor(obs_tensor, deterministic=False)
        dstb = dstb_net(obs_tensor, deterministic=dstb_det)
      scaled = th.cat([ctrl, dstb], dim=1).cpu().numpy()  # actors output in [-1, 1]

    if action_noise is not None:
      scaled = np.clip(scaled + action_noise(), -1, 1)
    buffer_action = scaled
    action = self.policy.unscale_action(scaled)
    return action, buffer_action

  # --- tensor-path rollout: same ctrl+dstb concatenation, on device ---
  def _tensor_policy_actions(self, obs: th.Tensor) -> th.Tensor:
    """Two-player tensor collect: sample ctrl + dstb and concatenate to the
    env's ``ctrl_dim + dstb_dim`` action. The GPU-resident analog of
    :meth:`_sample_action` (numpy path); without it the base single-player
    collect samples ctrl only and mismatches the env's action space. The dstb
    is the league-sampled opponent when active, else the current dstb actor
    (mirrors the numpy path). Actors output in [-1, 1] and the env action space
    is [-1, 1], so no unscaling is needed — the collect loop clamps to bounds.
    With ``league_deterministic`` an archived league dstb plays its
    deterministic action, as the league scores it.
    """
    archived = getattr(self, "_rollout_dstb", None) is not None
    dstb_net = self._rollout_dstb if archived else self.policy.dstb_actor
    dstb_det = archived and self.league_deterministic
    with th.no_grad():
      ctrl = self.policy.actor(obs, deterministic=False)
      dstb = dstb_net(obs, deterministic=dstb_det)
    return th.cat([ctrl, dstb], dim=1)

  # --- entropy-coefficient helper ---
  def _alpha(self, log_coef, optimizer, coef_tensor, target_entropy, log_prob,
             log_min_alpha):
    if log_coef is not None and optimizer is not None:
      coef = th.exp(log_coef.detach())
      loss = -(log_coef * (log_prob + target_entropy).detach()).mean()
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
      # per-actor floor (log_min_alpha), shared ceiling
      if log_min_alpha is not None or self._log_max_alpha is not None:
        with th.no_grad():
          log_coef.clamp_(min=log_min_alpha, max=self._log_max_alpha)
    else:
      coef = coef_tensor
    return coef

  def _reset_entropy_temp(self) -> None:
    """A gamma jump resets BOTH actors' entropy temperature (reference resets
    ctrl AND dstb alpha on every jump). ctrl_alpha_reset / dstb_alpha_reset
    =False keep that actor's temperature across the jump."""
    if getattr(self, "ctrl_alpha_reset", True):
      super()._reset_entropy_temp()  # ctrl
    # dstb_alpha_reset=False keeps the dstb temperature across gamma jumps
    if not getattr(self, "dstb_alpha_reset", True):
      return
    dlec = getattr(self, "dstb_log_ent_coef", None)
    if dlec is None or getattr(self, "_init_dstb_log_ent_coef", None) is None:
      return
    with th.no_grad():
      dlec.data.copy_(self._init_dstb_log_ent_coef)
    if getattr(self, "dstb_ent_coef_optimizer", None) is not None:
      dstb_lr = getattr(self, "_dstb_ent_coef_lr", None)
      if dstb_lr is None:
        dstb_lr = float(self.lr_schedule(1))
      self.dstb_ent_coef_optimizer = th.optim.Adam([dlec], lr=dstb_lr)

  # --- per-network learning-rate control ------------------------------------
  def _steplr_value(self, base_lr: float) -> float:
    """Reference StepLR: ``base * lr_decay ** (env_steps // lr_period)``,
    floored at ``lr_end``."""
    num_decay = int(self.num_timesteps) // self._lr_period
    return max(base_lr * (self._lr_decay ** num_decay), self._lr_end)

  def _dedicated_lr_specs(self):
    """Optimizers with their own lr, as ``{id(opt): (base_lr, steplr_on)}``.

    The critic and dstb actor always carry a dedicated (possibly StepLR-decayed)
    lr. The ctrl actor is only intercepted when StepLR is on -- otherwise it
    falls through to SB3's shared-schedule ``_update_learning_rate`` (unchanged
    behaviour). The entropy (alpha) optimizers hold a constant dedicated lr; an
    alpha-lr StepLR is a follow-up."""
    specs = {
      id(self.critic.optimizer): (self._critic_lr, self._lr_schedule_on),
      id(self.dstb_actor.optimizer): (self._dstb_lr, self._lr_schedule_on),
    }
    if self._lr_schedule_on:
      specs[id(self.actor.optimizer)] = (self._ctrl_lr, True)
    if self.ent_coef_optimizer is not None:
      specs[id(self.ent_coef_optimizer)] = (self._ent_coef_lr, False)
    if self.dstb_ent_coef_optimizer is not None:
      specs[id(self.dstb_ent_coef_optimizer)] = (self._dstb_ent_coef_lr, False)
    return specs

  def _update_learning_rate(self, optimizers) -> None:
    """Stop the blanket SB3 overwrite from collapsing every optimizer onto the
    single shared ``lr_schedule``. Optimizers with a dedicated lr keep it (or its
    StepLR-decayed value); anything else routes through SB3's default update so
    the shared ctrl-actor schedule is preserved."""
    if not isinstance(optimizers, list):
      optimizers = [optimizers]
    specs = self._dedicated_lr_specs()
    shared = []
    for opt in optimizers:
      spec = specs.get(id(opt))
      if spec is None:
        shared.append(opt)
        continue
      base_lr, steplr_on = spec
      update_learning_rate(opt, self._steplr_value(base_lr) if steplr_on else base_lr)
    if shared:
      super()._update_learning_rate(shared)

  def train(self, gradient_steps: int, batch_size: int) -> None:
    self.policy.set_training_mode(True)
    opts = [self.actor.optimizer, self.dstb_actor.optimizer, self.critic.optimizer]
    if self.ent_coef_optimizer is not None:
      opts.append(self.ent_coef_optimizer)
    if self.dstb_ent_coef_optimizer is not None:
      opts.append(self.dstb_ent_coef_optimizer)
    self._update_learning_rate(opts)

    # Accumulate on device; one sync per train(). See AbstractSAC1P.train for
    # the measurement and why this is a prerequisite for CUDA-graph capture.
    _z = th.zeros((), device=self.device)
    critic_loss_sum, ctrl_loss_sum, dstb_loss_sum = _z.clone(), _z.clone(), _z.clone()
    critic_loss_max = th.full((), -float("inf"), device=self.device)
    n_critic = n_ctrl = n_dstb = 0
    dstb_cos = None
    ctrl_cos = None
    # getattr: models saved before the anchor option load without it
    anchor_coef = getattr(self, "ctrl_anchor_coef", 0.0)
    anchor_kind = getattr(self, "ctrl_anchor_kind", "mean")
    anchor_logstd_coef = getattr(self, "ctrl_anchor_logstd_coef", 0.0)
    # per-update sums of the three anchor terms (mean, log std, KL), for logging
    anchor_gap_sum = _z.clone()
    anchor_logstd_sum = _z.clone()
    anchor_kl_sum = _z.clone()
    if anchor_coef > 0:
      anchor_every = getattr(self, "ctrl_anchor_every", 2_000_000)
      anchor_age = self.num_timesteps - getattr(self, "_ctrl_anchor_step", 0)
      if getattr(self, "_ctrl_anchor", None) is None or anchor_age >= anchor_every:
        # (re)take the frozen copy from the current ctrl; no gradients, no optimizer
        self._ctrl_anchor = copy.deepcopy(self.actor)
        self._ctrl_anchor.optimizer = None
        self._ctrl_anchor.requires_grad_(False)
        self._ctrl_anchor.set_training_mode(False)
        self._ctrl_anchor_step = self.num_timesteps
    # the same for the dstb anchor
    dstb_anchor_coef = getattr(self, "dstb_anchor_coef", 0.0)
    dstb_anchor_kind = getattr(self, "dstb_anchor_kind", "mean")
    dstb_anchor_logstd_coef = getattr(self, "dstb_anchor_logstd_coef", 0.0)
    dstb_anchor_gap_sum = _z.clone()
    dstb_anchor_logstd_sum = _z.clone()
    dstb_anchor_kl_sum = _z.clone()
    # getattr: models saved before the critic-level options load without them
    soft_target = getattr(self, "soft_target", "keep")
    res_center = getattr(self, "reservoir_loss_center", False)
    twin_target = getattr(self, "twin_target", "min")
    # per-update sums of the soft term's batch mean, for logging
    soft_sum = _z.clone()
    # per-update sums of the main rows' mean twin gap (min - mean of the target heads)
    twin_gap_sum = _z.clone()
    if dstb_anchor_coef > 0:
      dstb_anchor_every = getattr(self, "dstb_anchor_every", 2_000_000)
      dstb_anchor_age = self.num_timesteps - getattr(self, "_dstb_anchor_step", 0)
      if getattr(self, "_dstb_anchor", None) is None or dstb_anchor_age >= dstb_anchor_every:
        # (re)take the frozen copy from the current dstb; no gradients, no optimizer
        self._dstb_anchor = copy.deepcopy(self.dstb_actor)
        self._dstb_anchor.optimizer = None
        self._dstb_anchor.requires_grad_(False)
        self._dstb_anchor.set_training_mode(False)
        self._dstb_anchor_step = self.num_timesteps
    for step in range(gradient_steps):
      rd = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
      # reservoir rows at the end of this batch (0 on a plain buffer), read
      # right after sampling
      n_res = int(getattr(self.replay_buffer, "last_n_res", 0))

      ctrl_pi, ctrl_logp = self.actor.action_log_prob(rd.observations)
      ctrl_logp = ctrl_logp.reshape(-1, 1)
      dstb_pi, dstb_logp = self.dstb_actor.action_log_prob(rd.observations)
      dstb_logp = dstb_logp.reshape(-1, 1)

      ctrl_ent = self._alpha(
        self.log_ent_coef, self.ent_coef_optimizer, self.ent_coef_tensor,
        self.target_entropy, ctrl_logp, self._ctrl_log_min_alpha,
      )
      dstb_ent = self._alpha(
        self.dstb_log_ent_coef, self.dstb_ent_coef_optimizer,
        self.dstb_ent_coef_tensor, self.dstb_target_entropy, dstb_logp,
        self._dstb_log_min_alpha,
      )

      # --- critic update (soft max-min next value) ---
      with th.no_grad():
        next_ctrl, next_ctrl_logp = self.actor.action_log_prob(rd.next_observations)
        next_dstb, next_dstb_logp = self.dstb_actor.action_log_prob(
          rd.next_observations
        )
        next_action = th.cat([next_ctrl, next_dstb], dim=1)
        next_heads = th.cat(self.critic_target(rd.next_observations, next_action), dim=1)
        next_q, _ = th.min(next_heads, dim=1, keepdim=True)
        # the twin gap per row; main rows first, reservoir rows last
        twin_gap = next_q - next_heads.mean(dim=1, keepdim=True)
        n_main_rows = twin_gap.shape[0] - n_res
        main_gap = twin_gap[:n_main_rows].mean()
        twin_gap_sum += main_gap
        if twin_target == "center":
          next_q = next_q - main_gap
        soft = (
          - ctrl_ent * next_ctrl_logp.reshape(-1, 1)
          + dstb_ent * next_dstb_logp.reshape(-1, 1)
        )
        soft_sum += soft.mean()
        if soft_target == "center":
          soft = soft - soft.mean()
        if soft_target != "drop":
          next_q = next_q + soft
        # Backup for THIS learner's mode -- see safety_sb3.backups.
        # ReachAvoidSAC2P -> reach-avoid (eq. 6a); SafetySAC2P -> avoid (eq. 7).
        target_q = self._bellman_target(rd, next_q)

      current_q = self.critic(rd.observations, rd.actions)
      if res_center and n_res > 0:
        # main rows first, reservoir rows last; the reservoir's TD errors lose
        # their batch mean. Same per-row weight as the plain loss.
        n_main = target_q.shape[0] - n_res
        critic_loss = 0.0
        for cq in current_q:
          err = cq - target_q
          err_main = err[:n_main]
          err_res = err[n_main:] - err[n_main:].mean()
          critic_loss = critic_loss + 0.5 * ((err_main ** 2).sum() + (err_res ** 2).sum()) / err.shape[0]
      else:
        critic_loss = 0.5 * sum(F.mse_loss(cq, target_q) for cq in current_q)
      _cl = critic_loss.detach()
      critic_loss_sum += _cl
      critic_loss_max = th.maximum(critic_loss_max, _cl)
      n_critic += 1
      self.critic.optimizer.zero_grad()
      critic_loss.backward()
      self.critic.optimizer.step()

      # --- ctrl actor update (MAX): maximize Q(s, [a_ctrl, detach a_dstb]) ---
      if step % self.ctrl_update_period == 0:
        with th.no_grad():
          dstb_aux = self.dstb_actor(rd.observations, deterministic=False)
        q_pi = th.cat(
          self.critic(rd.observations, th.cat([ctrl_pi, dstb_aux], dim=1)), dim=1
        )
        min_q, _ = th.min(q_pi, dim=1, keepdim=True)
        ctrl_loss = (ctrl_ent * ctrl_logp - min_q).mean()
        # the logged loss stays the SAC part, comparable to runs without the anchor
        ctrl_loss_sum += ctrl_loss.detach(); n_ctrl += 1
        if anchor_coef > 0:
          mean_sq, logstd_sq, kl = self._anchor_terms(
            self.actor, self._ctrl_anchor, rd.observations)
          if anchor_kind == "kl":
            ctrl_loss = ctrl_loss + anchor_coef * kl
          else:
            ctrl_loss = ctrl_loss + anchor_coef * mean_sq + anchor_logstd_coef * logstd_sq
          anchor_gap_sum += mean_sq.detach()
          anchor_logstd_sum += logstd_sq.detach()
          anchor_kl_sum += kl.detach()
        self.actor.optimizer.zero_grad()
        ctrl_loss.backward()
        self.actor.optimizer.step()

      # --- dstb actor update (MIN): minimize Q(s, [detach a_ctrl, a_dstb]) ---
      if step % self.dstb_update_period == 0:
        with th.no_grad():
          ctrl_aux = self.actor(rd.observations, deterministic=False)
        q_pi = th.cat(
          self.critic(rd.observations, th.cat([ctrl_aux, dstb_pi], dim=1)), dim=1
        )
        min_q, _ = th.min(q_pi, dim=1, keepdim=True)
        dstb_loss = (dstb_ent * dstb_logp + min_q).mean()
        dstb_loss_sum += dstb_loss.detach(); n_dstb += 1
        if dstb_anchor_coef > 0:
          mean_sq, logstd_sq, kl = self._anchor_terms(
            self.dstb_actor, self._dstb_anchor, rd.observations)
          if dstb_anchor_kind == "kl":
            dstb_loss = dstb_loss + dstb_anchor_coef * kl
          else:
            dstb_loss = (dstb_loss + dstb_anchor_coef * mean_sq
                         + dstb_anchor_logstd_coef * logstd_sq)
          dstb_anchor_gap_sum += mean_sq.detach()
          dstb_anchor_logstd_sum += logstd_sq.detach()
          dstb_anchor_kl_sum += kl.detach()
        self.dstb_actor.optimizer.zero_grad()
        dstb_loss.backward()
        self.dstb_actor.optimizer.step()

      # how well a sampled dstb action agrees in direction with the
      # deterministic one (last gradient step only). Near 0 means exploration
      # noise swamps the mean, so training plays near-random disturbances.
      if step == gradient_steps - 1:
        with th.no_grad():
          dstb_mean = self.dstb_actor(rd.observations, deterministic=True)
          dstb_sample = dstb_pi.detach()
          norms = (dstb_sample.norm(dim=1) * dstb_mean.norm(dim=1)).clamp_min(1e-8)
          dstb_cos = ((dstb_sample * dstb_mean).sum(dim=1) / norms).mean()
          # the same agreement for the ctrl action vector
          ctrl_mean = self.actor(rd.observations, deterministic=True)
          ctrl_sample = ctrl_pi.detach()
          norms = (ctrl_sample.norm(dim=1) * ctrl_mean.norm(dim=1)).clamp_min(1e-8)
          ctrl_cos = ((ctrl_sample * ctrl_mean).sum(dim=1) / norms).mean()

      if step % self.target_update_interval == 0:
        self._polyak(
          self.critic.parameters(), self.critic_target.parameters(), self.tau
        )
        self._polyak(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

    self._n_updates += gradient_steps
    self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
    # record_mean + window max -- see AbstractSAC._record_window_max.
    if n_critic:
      self.logger.record_mean("train/critic_loss", (critic_loss_sum / n_critic).item())
      # the soft term's batch mean before any centring (the uniform push per backup)
      self.logger.record_mean("train/soft_target_mean", (soft_sum / n_critic).item())
      # the main rows' mean twin gap before any centring (the uniform push per backup)
      self.logger.record_mean("train/twin_gap_mean", (twin_gap_sum / n_critic).item())
      self._record_window_max("train/critic_loss_max", critic_loss_max.item())
    if n_ctrl:
      self.logger.record_mean("train/ctrl_actor_loss", (ctrl_loss_sum / n_ctrl).item())
      if anchor_coef > 0:
        # RMS per action dim of the ctrl's distance from its anchor, the same
        # unit as the drift metric's action change
        anchor_rms = (anchor_gap_sum / n_ctrl / self.ctrl_action_dim).sqrt()
        self.logger.record_mean("train/ctrl_anchor_gap", anchor_rms.item())
        self.logger.record("train/ctrl_anchor_coef", float(anchor_coef))
        # RMS per action dim of the log std's distance, and the mean KL
        logstd_rms = (anchor_logstd_sum / n_ctrl / self.ctrl_action_dim).sqrt()
        self.logger.record_mean("train/ctrl_anchor_logstd_gap", logstd_rms.item())
        self.logger.record_mean("train/ctrl_anchor_kl", (anchor_kl_sum / n_ctrl).item())
    if n_dstb:
      self.logger.record_mean("train/dstb_actor_loss", (dstb_loss_sum / n_dstb).item())
      if dstb_anchor_coef > 0:
        # RMS per action dim of the dstb's distance from its anchor
        dstb_anchor_rms = (dstb_anchor_gap_sum / n_dstb / self.policy.dstb_action_dim).sqrt()
        self.logger.record_mean("train/dstb_anchor_gap", dstb_anchor_rms.item())
        self.logger.record("train/dstb_anchor_coef", float(dstb_anchor_coef))
        dstb_dim = self.policy.dstb_action_dim
        dstb_logstd_rms = (dstb_anchor_logstd_sum / n_dstb / dstb_dim).sqrt()
        self.logger.record_mean("train/dstb_anchor_logstd_gap", dstb_logstd_rms.item())
        self.logger.record_mean("train/dstb_anchor_kl", (dstb_anchor_kl_sum / n_dstb).item())
    # Per-actor entropy temperature (alpha) + gamma; ctrl_ent/dstb_ent hold the
    # last step's values.
    self.logger.record("train/ent_coef_ctrl", float(ctrl_ent.mean()))
    self.logger.record("train/ent_coef_dstb", float(dstb_ent.mean()))
    if dstb_cos is not None:
      self.logger.record("train/dstb_sample_cos", float(dstb_cos))
      self.logger.record("train/ctrl_sample_cos", float(ctrl_cos))
    self.logger.record("train/gamma", float(self.gamma))

  @staticmethod
  def _anchor_terms(actor, anchor, obs):
    """An actor's distance from its frozen anchor copy on a batch, as three
    terms (each summed over action dims, mean over states; gradients reach the
    actor only):
      mean_sq    ||tanh(mu) - tanh(mu_ref)||^2, the squashed deterministic action
      logstd_sq  ||log_std - log_std_ref||^2
      kl         KL(pi || pi_ref) of the pre-squash diagonal Gaussians
    """
    mean, log_std, _ = actor.get_action_dist_params(obs)
    with th.no_grad():
      ref_mean, ref_log_std, _ = anchor.get_action_dist_params(obs)
    # the deterministic action is the squashed mean
    mean_sq = (th.tanh(mean) - th.tanh(ref_mean)).pow(2).sum(dim=1).mean()
    logstd_sq = (log_std - ref_log_std).pow(2).sum(dim=1).mean()
    # KL(N(mu, s^2) || N(mu_ref, s_ref^2)) per dim:
    #   log s_ref - log s + (s^2 + (mu - mu_ref)^2) / (2 s_ref^2) - 1/2
    var = (2.0 * log_std).exp()
    ref_var = (2.0 * ref_log_std).exp()
    kl_dims = (ref_log_std - log_std
               + (var + (mean - ref_mean).pow(2)) / (2.0 * ref_var) - 0.5)
    kl = kl_dims.sum(dim=1).mean()
    return mean_sq, logstd_sq, kl

  def _excluded_save_params(self):
    # League runtime objects are rebuilt by _setup_model on load; the eval env in
    # particular is unpicklable (e.g. mjlab holds a mujoco MjSpec).
    return super()._excluded_save_params() + [
      "dstb_actor",
      "_lb_eval_env",
      "_leaderboard",
      "_league_eval",
      "_scratch_ctrl",
      "_scratch_dstb",
      "_rollout_dstb",
      # retaken from the loaded ctrl at the first train(), so checkpoints stay
      # loadable by safety_sb3 versions without the option
      "_ctrl_anchor",
      "_dstb_anchor",
    ]

  def _get_torch_save_params(self):
    state_dicts, others = super()._get_torch_save_params()
    state_dicts += ["dstb_actor.optimizer"]
    if self.dstb_ent_coef_optimizer is not None:
      state_dicts += ["dstb_ent_coef_optimizer"]
      others += ["dstb_log_ent_coef"]
    return state_dicts, others


# ----------------------------------------------------------------- the modes

class SafetySAC2P(AbstractSAC2P):
  """Two-player off-policy **avoid** game — ISAACS proper (Hsu et al. 2022,
  eq. 7)::

      V(s) = (1-γ)·g + γ·max_ctrl min_dstb min(g, V')

  the robust-invariance value under a worst-case disturbance. No target set, no
  ``l`` — the paper has neither.

  This is the class for an adversarial *avoid* task ("stay standing against a
  worst-case force"). Do NOT emulate it by giving :class:`ReachAvoidSAC2P` a
  degenerate ``l``: no ``l`` reduces the reach-avoid operator to avoid
  (:mod:`safety_sb3.backups` proves the two conditions are contradictory).
  ``l`` is ignored if present, so an ``l``-carrying replay buffer is harmless.
  """

  _MODE = backups.AVOID


class ReachAvoidSAC2P(AbstractSAC2P):
  """Two-player off-policy **reach-avoid** game — Gameplay Filters (Hsu et al.
  2024, eq. 6a), which extends ISAACS to reach-avoid: anchor ``min(l, g)``.

  Needs a target margin ``l``; the base defaults the replay buffer to the
  ``l``-carrying one off this ``_MODE``. For a two-player *avoid* game (no
  target set) use :class:`SafetySAC2P`.
  """

  _MODE = backups.REACH_AVOID

  @staticmethod
  def _league_success(safe, reached):
    """Reach-avoid: the controller must have reached the target AND stayed safe."""
    return safe & reached
