from __future__ import annotations

from typing import List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F

from tianshou.algorithm import RainbowDQN
from tianshou.data.batch import Batch


class DynamicTopKRainbowDQN(RainbowDQN):
    """
    RainbowDQN (C51/Rainbow) + OPR hooks.

    Provides:
      - train_bc_policy(good_episodes, epochs=...)
      - optional reward shaping based on good-vs-current action distribution
      - good_action_probs stored on the algorithm for shaping / logging

    Expected good_episodes format (same as your PPO trainer):
      good_episodes: List[(episode_return, traj)]
      traj: List[(obs, act, rew, obs_next, done)]
    """

    def __init__(
        self,
        *args,
        # OPR / Top-K
        topk: int = 100,
        action_dim: int | None = None,
        # shaping
        shaping_mode: str = "none",  # ["directional_kl", "good_episode", "none"]
        shaping_scale: float = 0.5,
        clip_shaping: float = 2.0,
        # behavior cloning
        enable_bc: bool = True,
        bc_lr: float = 1e-4,
        bc_tau: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.topk = topk
        self.action_dim = action_dim

        self.shaping_mode = shaping_mode
        self.shaping_scale = shaping_scale
        self.clip_shaping = clip_shaping

        self.enable_bc = enable_bc
        self.bc_lr = bc_lr
        self.bc_tau = bc_tau

        # empirical distributions
        self.good_action_probs: Optional[torch.Tensor] = None

        # logging hooks
        self.last_bc_loss: Optional[float] = None
        self.last_shaping_mean: Optional[float] = None
        self.last_shaping_mag: Optional[float] = None

        # separate optimizer for BC so it doesn't interfere with TD optimizer
        self._bc_optimizer: Optional[torch.optim.Optimizer] = None
        if self.enable_bc:
            # C51Policy stores the net as policy.model in Tianshou
            params = list(self.policy.model.parameters())  # type: ignore[attr-defined]
            self._bc_optimizer = torch.optim.Adam(params, lr=self.bc_lr)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def _device(self) -> torch.device:
        try:
            return next(self.policy.model.parameters()).device  # type: ignore[attr-defined]
        except Exception:
            return torch.device("cpu")

    def _expected_q_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """
        logits: [B, A, num_atoms] OR tuple(logits, state)
        Return expected Q: [B, A]
        """
        # Some nets return (logits, hidden_state)
        if isinstance(logits, tuple):
            logits = logits[0]

        # Robustly fetch scalars from policy
        num_atoms = getattr(self.policy, "num_atoms", None)
        v_min = getattr(self.policy, "v_min", None)
        v_max = getattr(self.policy, "v_max", None)

        if num_atoms is None or v_min is None or v_max is None:
            raise AttributeError(
                "C51Policy is missing one of {num_atoms, v_min, v_max}. "
                f"Got num_atoms={num_atoms}, v_min={v_min}, v_max={v_max}"
            )

        # Cast to Python scalars (handles np scalars / torch scalars)
        num_atoms = int(num_atoms)
        v_min = float(v_min)
        v_max = float(v_max)

        support = torch.linspace(
            v_min,
            v_max,
            steps=num_atoms,
            device=logits.device,
            dtype=logits.dtype,
        )  # [num_atoms]

        probs = torch.softmax(logits, dim=-1)  # [B, A, atoms]
        q = torch.sum(probs * support.view(1, 1, -1), dim=-1)  # [B, A]
        return q


    def _compute_good_action_probs_from_actions(self, actions: torch.Tensor) -> torch.Tensor:
        assert self.action_dim is not None
        counts = torch.bincount(actions, minlength=self.action_dim).float()
        return counts / (counts.sum() + 1e-8)

    # ------------------------------------------------------------------
    # Reward shaping (optional) for off-policy training batches
    # ------------------------------------------------------------------
    def _shape_rewards_in_batch(self, batch: Batch) -> None:
        """
        Apply PPO-like shaping to batch.rew *in-place* before TD learning.

        This is intentionally conservative:
          - Only uses action histogram in the sampled batch for p_curr
          - Uses good_action_probs learned from good episodes for p_good
          - If good_action_probs is None -> no shaping

        batch.rew is expected to be numpy-like; we keep it numpy.
        """
        if self.action_dim is None:
            return
        if self.shaping_mode == "none":
            return
        if self.good_action_probs is None:
            return

        acts = np.asarray(batch.act, dtype=np.int64).reshape(-1)
        acts = np.clip(acts, 0, self.action_dim - 1)

        # current batch action distribution
        counts = np.bincount(acts, minlength=self.action_dim).astype(np.float32)
        p_curr = counts / (counts.sum() + 1e-8)

        p_good = self.good_action_probs.detach().cpu().numpy().astype(np.float32)

        rew = np.asarray(batch.rew, dtype=np.float32)
        new_rew = rew.copy()

        shaping_deltas = []
        for i, a in enumerate(acts):
            pg = float(p_good[a])
            pc = float(p_curr[a])

            if self.shaping_mode == "good_episode":
                factor = 1.0 + (pg - pc)
                new_rew[i] = rew[i] * factor
                shaping_deltas.append(abs(factor - 1.0))

            elif self.shaping_mode == "directional_kl":
                delta = np.log(pg + 1e-8) - np.log(pc + 1e-8)
                delta = float(np.clip(delta, -self.clip_shaping, self.clip_shaping))
                new_rew[i] = rew[i] * (1.0 + self.shaping_scale * delta)
                shaping_deltas.append(abs(delta))

            else:
                new_rew[i] = rew[i]

        batch.rew = new_rew

        # optional logging
        self.last_shaping_mean = float(np.mean(new_rew - rew))
        self.last_shaping_mag = float(np.mean(shaping_deltas)) if shaping_deltas else 0.0

    # ------------------------------------------------------------------
    # Hook into per-batch learning.
    #
    # Tianshou versions differ: some trainers call algorithm.learn(...),
    # some call algorithm.update(...). We override both.
    # ------------------------------------------------------------------
    def learn(self, batch: Batch, *args, **kwargs):  # type: ignore[override]
        self._shape_rewards_in_batch(batch)
        return super().learn(batch, *args, **kwargs)

    # def update(self, batch: Batch, *args, **kwargs):  # type: ignore[override]
    #     self._shape_rewards_in_batch(batch)
    #     return super().update(batch, *args, **kwargs)

    # ------------------------------------------------------------------
    # Behavior cloning on good episodes
    # ------------------------------------------------------------------
    def train_bc_policy(
        self,
        good_episodes: List[Tuple[float, list]],
        epochs: int = 1,
        batch_size: int = 256,
    ) -> None:
        """
        Auxiliary BC step on good episodes.

        Implementation:
          - forward RainbowNet -> logits [B, A, atoms]
          - expected Q -> [B, A]
          - use Q/tau as logits for CE against good action

        Updates:
          - policy.model parameters via self._bc_optimizer
          - good_action_probs from the BC dataset actions
          - last_bc_loss for trainer logging
        """
        if not self.enable_bc or self._bc_optimizer is None:
            return
        if self.action_dim is None:
            return
        if len(good_episodes) == 0:
            return

        # Keep top-k by return (trainer already selects, but keep consistent)
        good_episodes = sorted(good_episodes, key=lambda x: x[0], reverse=True)
        if self.topk > 0:
            good_episodes = good_episodes[: self.topk]

        obs_list = []
        act_list = []

        for _, ep in good_episodes:
            for step in ep:
                if len(step) < 2:
                    continue
                s, a = step[0], step[1]
                obs_list.append(s)
                act_list.append(int(a))

        if not obs_list:
            return

        device = self._device()
        obs = torch.as_tensor(np.stack(obs_list, axis=0), device=device).float()
        act = torch.as_tensor(np.asarray(act_list, dtype=np.int64), device=device).long()
        act = act.clamp(min=0, max=self.action_dim - 1)

        # Update good action distribution for shaping
        with torch.no_grad():
            self.good_action_probs = self._compute_good_action_probs_from_actions(act).to(device)

        model = self.policy.model  # type: ignore[attr-defined]
        model.train()

        N = obs.shape[0]
        bs = min(batch_size, N)

        losses: list[float] = []
        for _ in range(int(epochs)):
            perm = torch.randperm(N, device=device)
            for start in range(0, N, bs):
                idx = perm[start : start + bs]

                logits = model(obs[idx])
                if isinstance(logits, tuple):
                    logits = logits[0]
                q = self._expected_q_from_logits(logits)
                pi_logits = q / max(self.bc_tau, 1e-8)

                loss = F.cross_entropy(pi_logits, act[idx])

                self._bc_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self._bc_optimizer.step()

                losses.append(float(loss.detach().cpu()))

        if losses:
            self.last_bc_loss = float(np.mean(losses))

    # ------------------------------------------------------------------
    # Optional: expose stats for logging
    # ------------------------------------------------------------------
    def get_logging_stats(self) -> dict:
        out = {}
        if self.last_bc_loss is not None:
            out["opr/bc_loss"] = float(self.last_bc_loss)
        if self.last_shaping_mean is not None:
            out["opr/shaping_mean"] = float(self.last_shaping_mean)
        if self.last_shaping_mag is not None:
            out["opr/shaping_mag"] = float(self.last_shaping_mag)
        if self.good_action_probs is not None:
            out["opr/good_action_entropy"] = float(
                (-self.good_action_probs * torch.log(self.good_action_probs + 1e-8)).sum().item()
            )
        return out
