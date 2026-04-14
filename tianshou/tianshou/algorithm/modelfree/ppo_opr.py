import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import Counter
from typing import List, Dict, Any

from tianshou.algorithm.modelfree.ppo import PPO
from tianshou.data import ReplayBuffer
from tianshou.data.types import LogpOldProtocol, RolloutBatchProtocol



class DynamicTopKPPO(PPO):
    """
    PPO + dynamic good-episode distribution + reward shaping + optional BC.

    - `train_bc_policy(good_episodes, epochs)` is called from the trainer.
    - Reward shaping is applied in `_preprocess_batch` *before* GAE/returns.
    """

    def __init__(
        self,
        *args,
        topk: int = 10,
        shaping_mode: str = "directional_kl", #directional_kl",  # ["directional_kl", "good_episode", "none"]
        shaping_scale: float = 0.5,
        clip_shaping: float = 2.0,
        action_dim: int | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        # top-K good episodes used in BC (trainer will pass many; we keep topk)
        self.topk = topk
        self.shaping_mode = shaping_mode
        self.shaping_scale = shaping_scale
        self.clip_shaping = clip_shaping
        self.action_dim = action_dim

        # empirical action distributions
        self.good_action_probs: torch.Tensor | None = None
        self.curr_action_probs: torch.Tensor | None = None
        
        # Running action counts for unbounded empirical distribution
        self._running_action_counts: torch.Tensor | None = None
        self._ema_alpha = 0.01  # EMA smoothing factor for action distribution

        # behavior cloning model on latent features
        self.bc_policy: nn.Module | None = None
        self.bc_optimizer: torch.optim.Optimizer | None = None

        self._eps = 1e-8

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _get_device(self) -> torch.device:
        try:
            return next(self.policy.actor.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    # ------------------------------------------------------------------
    # Reward shaping hook (before GAE / returns)
    # ------------------------------------------------------------------
    def _preprocess_batch(
        self,
        batch: RolloutBatchProtocol,
        buffer: ReplayBuffer,
        indices: np.ndarray,
    ) -> LogpOldProtocol:
        """
        Override PPO._preprocess_batch:

        1. Compute current batch action distribution.
        2. Apply reward shaping to `batch.rew` (numpy).
        3. Call parent `_preprocess_batch` to compute returns/advantages.
        """

        # If we don't know the action dimension, skip shaping entirely.
        if self.action_dim is not None and self.shaping_mode != "none":
            # ---- current action distribution (as torch) ----
            acts = batch.act
            if isinstance(acts, np.ndarray):
                acts_np = acts.astype(np.int64).ravel()
            else:
                acts_np = np.asarray(acts, dtype=np.int64).ravel()

            # keep indices in [0, action_dim-1]
            acts_clipped = np.clip(acts_np, 0, self.action_dim - 1)
            batch_counts = np.bincount(acts_clipped, minlength=self.action_dim)

            device = self._get_device()
            batch_counts_tensor = torch.as_tensor(batch_counts, dtype=torch.float32, device=device)
            
            # Initialize or update running counts (unbounded empirical distribution)
            if self._running_action_counts is None:
                self._running_action_counts = batch_counts_tensor.clone()
            else:
                # EMA update: slowly incorporate batch counts into running distribution
                self._running_action_counts = (
                    (1 - self._ema_alpha) * self._running_action_counts + 
                    self._ema_alpha * batch_counts_tensor
                )
            
            # Compute current action probs from running counts (smoothed)
            counts = self._running_action_counts
            self.curr_action_probs = (counts + 0.1) / (counts.sum() + 0.1 * self.action_dim)

            # ---- reward shaping (stays numpy for numba/GAE) ----
            rew = np.asarray(batch.rew, dtype=np.float32)
            new_rew = rew.copy()

            # 🚀 NEW: State-conditioned Additive Reward Shaping
            if self.bc_policy is not None:
                self.bc_policy.eval()
                encoder = self.policy.actor.get_preprocess_net()
                encoder.eval()
                
                with torch.no_grad():
                    # Batch observations to device
                    obs_torch = torch.as_tensor(batch.obs, dtype=torch.float32, device=device)
                    out = encoder(obs_torch)
                    feat = out[0] if isinstance(out, tuple) else out
                    feat = feat.view(feat.size(0), -1)
                    
                    # BC Logprobs: P_bc(a | s)
                    bc_logits = self.bc_policy(feat)
                    bc_log_probs = F.log_softmax(bc_logits, dim=-1)
                    
                    # Logprob of the actions actually taken
                    acts_torch = torch.as_tensor(acts_np, dtype=torch.long, device=device).unsqueeze(-1)
                    target_action_logp = bc_log_probs.gather(1, acts_torch).squeeze(-1).cpu().numpy()
                
                # Baseline: Global marginal distribution P(a)
                curr_probs = self.curr_action_probs.detach().cpu().numpy()
                
                for i, a in enumerate(acts_np):
                    if 0 <= a < self.action_dim:
                        p_curr_log = np.log(curr_probs[a] + 1e-8)
                        # delta = log P_bc(a|s) - log P_avg(a)
                        # Indicates if this action is better in this specific state than on average
                        delta = float(target_action_logp[i] - p_curr_log)
                    else:
                        delta = 0.0

                    if self.shaping_mode == "directional_kl":
                        # Smooth clipping to avoid extreme reward spikes
                        delta_clipped = 2.0 * np.tanh(delta / 2.0)
                        delta_clipped = np.clip(delta_clipped, -self.clip_shaping, self.clip_shaping)
                        
                        # ✅ ADDITIVE SHAPING
                        new_rew[i] = rew[i] + self.shaping_scale * delta_clipped
                    
                    elif self.shaping_mode == "good_episode":
                        # Legacy mode fallback: additive probability difference
                        p_good_s = np.exp(target_action_logp[i])
                        p_curr_a = curr_probs[a]
                        diff = 2.0 * np.tanh((p_good_s - p_curr_a))
                        new_rew[i] = rew[i] + self.shaping_scale * diff

            batch.rew = new_rew

            batch.rew = new_rew
        if np.isnan(batch.rew).any():
            import ipdb; ipdb.set_trace()
        # Now run the normal PPO preprocessing (GAE, returns, etc.)
        return super()._preprocess_batch(batch, buffer, indices)

    # ------------------------------------------------------------------
    # Behavior cloning on good episodes
    # ------------------------------------------------------------------
    def train_bc_policy(
        self,
        good_episodes: List[tuple[float, list]],
        epochs: int = 3,
    ) -> None:
        """
        Fit a simple BC model on latent features from top-K good episodes.

        `good_episodes` is a list of (episode_return, episode),
        where each `episode` is a list of (obs, act, rew, obs_next, done).
        
        Uses reward-weighted action distribution: transitions with higher rewards
        contribute more weight to the good action distribution, prioritizing
        peak reward behaviors.
        """
        if self.action_dim is None:
            return

        device = self._get_device()

        # sort by return, keep top-K
        sorted_eps = sorted(good_episodes, key=lambda x: x[0], reverse=True)
        if self.topk is not None and self.topk > 0:
            sorted_eps = sorted_eps[: self.topk]

        states_list: list[np.ndarray] = []
        actions_list: list[int] = []

        # ---- gather (state, action) pairs ----
        for _, episode in sorted_eps:
            for step in episode:
                # step is (s, a, r, ns, d)
                if len(step) < 2:
                    continue
                s, a = step[0], step[1]

                # decode scalar action
                if isinstance(a, torch.Tensor):
                    if a.numel() != 1:
                        continue
                    a = int(a.item())
                elif isinstance(a, np.ndarray):
                    if a.size != 1:
                        continue
                    a = int(a.item())
                else:
                    a = int(a)

                if a < 0 or a >= self.action_dim:
                    continue

                states_list.append(s)
                actions_list.append(a)

        if not states_list:
            return

        # batch states as numpy then torch
        states_np = np.stack(states_list, axis=0)
        all_states = torch.as_tensor(states_np, dtype=torch.float32, device=device)
        actions = torch.as_tensor(actions_list, dtype=torch.long, device=device)

        # ---- encoder from policy.actor ----
        encoder = self.policy.actor.get_preprocess_net().to(device)
        encoder.eval()

        # ---- initialize BC model lazily, based on encoder output dim ----
        if self.bc_policy is None:
            with torch.no_grad():
                sample_out = encoder(all_states[:1])
                # handle possible tuple (features, state)
                if isinstance(sample_out, tuple):
                    feat = sample_out[0]
                else:
                    feat = sample_out
                feat = feat.view(feat.size(0), -1)
                feat_dim = feat.size(1)

            self.bc_policy = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Linear(256, self.action_dim),
            ).to(device)
            self.bc_optimizer = torch.optim.Adam(self.bc_policy.parameters(), lr=1e-3)

            print(
                f"[DynamicTopKPPO] BC initialized: feature_dim={feat_dim}, "
                f"action_dim={self.action_dim}",
                flush=True,
            )

        assert self.bc_policy is not None
        assert self.bc_optimizer is not None

        self.bc_policy.train()
        encoder.eval()

        # ---- compute features for all states ----
        with torch.no_grad():
            out = encoder(all_states)
            if isinstance(out, tuple):
                features = out[0]
            else:
                features = out
            features = features.view(features.size(0), -1)

        # ---- update empirical good-action distribution for shaping ----
        with torch.no_grad():
            counts = torch.bincount(actions, minlength=self.action_dim).float().to(device)
            self.good_action_probs = (counts + 0.1) / (counts.sum() + 0.1 * self.action_dim)

        # ---- BC training loop ----
        N = features.size(0)
        batch_size = min(256, N)

        for _ in range(epochs):
            perm = torch.randperm(N, device=device)
            for start in range(0, N, batch_size):
                idx = perm[start : start + batch_size]
                f_batch = features[idx]
                a_batch = actions[idx]

                logits = self.bc_policy(f_batch)
                loss = F.cross_entropy(logits, a_batch)

                self.bc_optimizer.zero_grad()
                loss.backward()
                self.bc_optimizer.step()

    def get_logging_stats(self) -> dict:
        """Return everything that should be logged to wandb / tensorboard."""
        out = {}

        # --- PPO losses ---
        if hasattr(self, "last_actor_loss"):
            out["ppo/actor_loss"] = float(self.last_actor_loss)
        if hasattr(self, "last_critic_loss"):
            out["ppo/critic_loss"] = float(self.last_critic_loss)
        if hasattr(self, "last_entropy_loss"):
            out["ppo/entropy_loss"] = float(self.last_entropy_loss)
        if hasattr(self, "last_total_loss"):
            out["ppo/total_loss"] = float(self.last_total_loss)

        # --- Advantage stats ---
        if hasattr(self, "last_adv_mean"):
            out["ppo/adv_mean"] = float(self.last_adv_mean)
        if hasattr(self, "last_adv_std"):
            out["ppo/adv_std"] = float(self.last_adv_std)

        # --- Shaping ---
        if hasattr(self, "last_shaping_mean"):
            out["opr/shaping_mean"] = float(self.last_shaping_mean)
        if hasattr(self, "last_shaping_mag"):
            out["opr/shaping_mag"] = float(self.last_shaping_mag)

        # --- Behavior Cloning ---
        if hasattr(self, "last_bc_loss"):
            out["opr/bc_loss"] = float(self.last_bc_loss)

        # --- Top-K distribution stats ---
        if hasattr(self, "good_ep_threshold"):
            out["opr/good_ep_threshold"] = float(self.good_ep_threshold)
        if hasattr(self, "mean_good_reward"):
            out["opr/good_ep_mean_reward"] = float(self.mean_good_reward)

        return out
