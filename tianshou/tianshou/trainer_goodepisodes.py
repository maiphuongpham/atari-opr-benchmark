# from __future__ import annotations
# import numpy as np
# from collections import deque
# import torch

# from tianshou.trainer import OnPolicyTrainer


# class OnPolicyTrainerWithGoodEpisodes(OnPolicyTrainer):
#     """
#     Extends Tianshou's OnPolicyTrainer to support:
#     - Tracking and storing "good episodes" (full trajectories)
#     - Passing these to the PPO algorithm for BC/SIL / distribution fitting

#     Implementation detail:
#     We *do not* read from the ReplayBuffer at all.
#     We attach an `on_episode_done` hook to the train_collector which gives us
#     the full `episode_batch` directly whenever an episode finishes.
#     """

#     def __init__(
#         self,
#         *args,
#         good_ep_maxlen: int = 1000,
#         good_ep_percentile: float = 0.75,
#         enable_behavior_cloning: bool = True,
#         enable_sil: bool = False,
#         bc_epochs: int = 3,
#         distribution_update_interval: int = 50,
#         **kwargs,
#     ):
#         """
#         :param good_ep_maxlen: maximum stored good episodes in the replay deque.
#         :param good_ep_percentile: threshold for selecting good episodes each collect
#                                    (e.g. 0.75 = keep top 25% of episodes in that batch).
#         :param enable_behavior_cloning: call algo.train_bc_policy(good_episodes)
#         :param enable_sil: call algo.train_with_sil(good_episodes)
#         :param bc_epochs: epochs used in behavior-cloning updates.
#         :param distribution_update_interval: every N epochs recompute good-episode distribution.
#         """
#         super().__init__(*args, **kwargs)

#         self.good_episodes = deque(maxlen=good_ep_maxlen)
#         self.good_ep_percentile = good_ep_percentile

#         self.enable_bc = enable_behavior_cloning
#         self.enable_sil = enable_sil
#         self.bc_epochs = bc_epochs
#         self.distribution_update_interval = distribution_update_interval

#         self.epoch_counter = 0

#         # episodes collected in *current* collect() call
#         # list of (return, episode_list_of_(s, a, r, ns, d))
#         self._last_collection_episodes: list[tuple[float, list[tuple]]] = []

#         # ------------------------------------------------------------------
#         # Attach an episode hook to the train_collector
#         # ------------------------------------------------------------------
#         train_collector = self.params.train_collector
#         if train_collector is None:
#             raise RuntimeError("OnPolicyTrainerWithGoodEpisodes requires a train_collector.")

#         def _episode_done_hook(episode_batch):
#             """
#             Called by collector whenever an episode terminates.
#             We convert the episode_batch into a Python list of (s, a, r, ns, d)
#             and store it in `self._last_collection_episodes`.
#             """
#             # episode_batch.rew shape: (T,) or (T, 1)
#             ep_return = float(np.sum(episode_batch.rew))

#             states = episode_batch.obs
#             actions = episode_batch.act
#             rewards = episode_batch.rew
#             next_states = episode_batch.obs_next
#             dones = episode_batch.done

#             traj: list[tuple] = []
#             for s, a, r, ns, d in zip(states, actions, rewards, next_states, dones):
#                 traj.append((s, a, r, ns, d))

#             self._last_collection_episodes.append((ep_return, traj))

#             # We don't want to add extra fields to the buffer, so return None
#             return None

#         # install hook
#         train_collector.set_on_episode_done_hook(_episode_done_hook)

#     # -------------------------------------------------------------------------
#     # Overridden collect step: classify good episodes from last collect
#     # -------------------------------------------------------------------------
#     def _collect_training_data(self):
#         # clear per-collect cache
#         self._last_collection_episodes.clear()

#         # run the normal collection (this will invoke our episode hook)
#         stats = super()._collect_training_data()

#         if stats.n_collected_episodes == 0 or len(self._last_collection_episodes) == 0:
#             return stats

#         # Returns from episodes in this collect call
#         returns = np.array([R for (R, _) in self._last_collection_episodes], dtype=float)
#         threshold = np.percentile(returns, self.good_ep_percentile * 100)

#         # Keep only good episodes from this batch
#         for R, episode in self._last_collection_episodes:
#             if R >= threshold:
#                 self.good_episodes.append((R, episode))

#         return stats

#     # -------------------------------------------------------------------------
#     # Overridden update: after PPO update, run BC/SIL logic
#     # -------------------------------------------------------------------------
#     def _update_step(self, collect_stats):
#         training_stats = super()._update_step(collect_stats)

#         self.epoch_counter += 1
#         algo = self.algorithm  # your PPO subclass instance

#         # ----------------------------------------------------------
#         # Behavior Cloning: π_good ← fit on good episodes
#         # ----------------------------------------------------------
#         if self.enable_bc and len(self.good_episodes) > 5:
#             algo.train_bc_policy(self.good_episodes, epochs=self.bc_epochs)
#             bc_stats = {"opr/bc_loss": float(self.algorithm.last_bc_loss)}
#             self.logger.write(bc_stats, step=self.result.global_step)

#         # ----------------------------------------------------------
#         # Optional: Self-Imitation Learning
#         # ----------------------------------------------------------
#         # if self.enable_sil and hasattr(algo, "train_with_sil"):
#         #     if len(self.good_episodes) > 5:
#         #         algo.train_with_sil(self.good_episodes)

#         # ----------------------------------------------------------
#         # Periodically compute good-episode action distribution
#         # ----------------------------------------------------------
#         if (
#             self.enable_bc
#             and hasattr(algo, "compute_good_episode_distribution")
#             and self.epoch_counter % self.distribution_update_interval == 0
#         ):
#             # wrapped env is accessible via train collector
#             wrapped_env = self.params.train_collector.get_env()
#             dist = algo.compute_good_episode_distribution(
#                 self.good_episodes,
#                 wrapped_env,
#             )
#             algo.good_episode_distribution = dist

#         return training_stats

# from __future__ import annotations

from __future__ import annotations

import numpy as np
from collections import deque
from typing import Deque, List, Tuple

from tianshou.trainer import OnPolicyTrainer


class OnPolicyTrainerWithGoodEpisodes(OnPolicyTrainer):
    """
    On-policy trainer extended with:

      • collection of full trajectories per episode via Collector hook
      • maintaining a buffer of "good" episodes based on return percentile
      • optional behavior cloning / SIL hooks on the algorithm
      • extra logging via Tianshou's logger interface

    Intended to be used with DynamicTopKPPO, but degrades gracefully if the
    algorithm does not implement the extra methods.
    """

    def __init__(
        self,
        algorithm,
        params,
        *,
        good_ep_maxlen: int = 1000,
        good_ep_percentile: float = 0.75,
        enable_behavior_cloning: bool = False,
        enable_sil: bool = False,
        bc_epochs: int = 3,
        distribution_update_interval: int = 50,  # currently stored but not required
    ) -> None:
        # Call base trainer init with standard arguments
        super().__init__(algorithm, params)

        # Ring buffer of (episode_return, trajectory)
        # trajectory is List[(obs, act, rew, obs_next, done)]
        self.good_episodes: Deque[Tuple[float, list]] = deque(maxlen=good_ep_maxlen)
        self.good_ep_percentile = good_ep_percentile

        self.enable_bc = enable_behavior_cloning
        self.enable_sil = enable_sil
        self.bc_epochs = bc_epochs
        self.distribution_update_interval = distribution_update_interval

        # episodes collected in the last collection step
        self._last_collection_episodes: List[Tuple[float, list]] = []

        # -------- attach episode-done hook to train_collector --------
        train_collector = self.params.train_collector
        if train_collector is None:
            raise RuntimeError("OnPolicyTrainerWithGoodEpisodes requires a train_collector.")

        def _episode_done_hook(episode_batch):
            """Called by Collector when an episode has finished.

            episode_batch is a Batch with fields:
                obs, act, rew, obs_next, done, info, ...
            """
            ep_return = float(np.sum(episode_batch.rew))

            states = episode_batch.obs
            actions = episode_batch.act
            rewards = episode_batch.rew
            next_states = episode_batch.obs_next
            dones = episode_batch.done

            traj = [
                (s, a, r, ns, d)
                for s, a, r, ns, d in zip(
                    states, actions, rewards, next_states, dones, strict=False
                )
            ]
            self._last_collection_episodes.append((ep_return, traj))
            return None

        # Collector in recent Tianshou versions provides this hook
        train_collector.set_on_episode_done_hook(_episode_done_hook)

    # -------------------------------------------------------------------------
    # PHASE 1 — collect() with episode buffering
    # -------------------------------------------------------------------------
    def _collect_training_data(self):
        # reset episodes from previous collection step
        self._last_collection_episodes.clear()

        stats = super()._collect_training_data()

        # if no full episodes finished in this collection step, nothing to do
        if stats.n_collected_episodes == 0 or len(self._last_collection_episodes) == 0:
            return stats

        returns = np.array([R for (R, _) in self._last_collection_episodes], dtype=float)
        threshold = float(np.percentile(returns, self.good_ep_percentile * 100.0))

        # keep only episodes above percentile threshold
        for R, episode in self._last_collection_episodes:
            if R >= threshold:
                self.good_episodes.append((R, episode))

        # -------- LOGGING: basic buffer stats --------
        log_dict = {
            "opr/collected_ep_return_mean": float(returns.mean()),
            "opr/collected_ep_return_max": float(returns.max()),
            "opr/collected_ep_threshold": threshold,
            "opr/good_ep_buffer_size": len(self.good_episodes),
        }
        # consistent with base Trainer usage: log_update_data(step = _current_update_step)
        self._logger.log_update_data(log_dict, self._current_update_step)

        return stats

    # -------------------------------------------------------------------------
    # PHASE 2 — update() with BC/SIL hooks
    # -------------------------------------------------------------------------
    def _update_step(self, collect_stats):
        # run normal on-policy update via parent class
        training_stats = super()._update_step(collect_stats)
        algo = self.algorithm  # DynamicTopKPPO or plain PPO

        # ----- behavior cloning on top-K good episodes -----
        if (
            self.enable_bc
            and hasattr(algo, "train_bc_policy")
            and len(self.good_episodes) > 5
        ):
            # algo.train_bc_policy expects List[(return, episode)]
            algo.train_bc_policy(list(self.good_episodes), epochs=self.bc_epochs)

            # log BC loss if the algo exposes it
            if hasattr(algo, "last_bc_loss"):
                self._logger.log_update_data(
                    {
                        "opr/bc_loss": float(getattr(algo, "last_bc_loss")),
                        "opr/bc_epochs": float(self.bc_epochs),
                    },
                    self._current_update_step,
                )

        # ----- SIL (optional, only if algorithm implements it) -----
        if (
            self.enable_sil
            and hasattr(algo, "train_with_sil")
            and len(self.good_episodes) > 5
        ):
            algo.train_with_sil(list(self.good_episodes))
            if hasattr(algo, "last_sil_loss"):
                self._logger.log_update_data(
                    {"opr/sil_loss": float(getattr(algo, "last_sil_loss"))},
                    self._current_update_step,
                )

        # ----- LOGGING: distribution of episode returns in buffer -----
        if len(self.good_episodes) > 0:
            ep_returns = np.array([R for (R, _) in self.good_episodes], dtype=float)
            self._logger.log_update_data(
                {
                    "opr/good_ep_mean": float(ep_returns.mean()),
                    "opr/good_ep_median": float(np.median(ep_returns)),
                    "opr/good_ep_max": float(ep_returns.max()),
                    "opr/good_ep_min": float(ep_returns.min()),
                },
                self._current_update_step,
            )

        return training_stats


import numpy as np
from collections import deque
from typing import Deque, List, Tuple

from tianshou.trainer import OffPolicyTrainer


class OffPolicyTrainerWithGoodEpisodes(OffPolicyTrainer):
    """
    Off-policy trainer extended with:
      - per-episode trajectory capture via Collector hook
      - a deque of "good" episodes selected by return percentile
      - optional behavior cloning hook on the algorithm (train_bc_policy)
      - extra logging
    """

    def __init__(
        self,
        algorithm,
        params,
        *,
        good_ep_maxlen: int = 1000,
        good_ep_percentile: float = 0.75,
        enable_behavior_cloning: bool = True,
        bc_epochs: int = 1,
        distribution_update_interval: int = 50,  # kept for parity
    ) -> None:
        super().__init__(algorithm, params)

        self.good_episodes: Deque[Tuple[float, list]] = deque(maxlen=good_ep_maxlen)
        self.good_ep_percentile = good_ep_percentile

        self.enable_bc = enable_behavior_cloning
        self.bc_epochs = bc_epochs
        self.distribution_update_interval = distribution_update_interval

        self._last_collection_episodes: List[Tuple[float, list]] = []

        train_collector = self.params.train_collector
        if train_collector is None:
            raise RuntimeError("OffPolicyTrainerWithGoodEpisodes requires a train_collector.")

        def _episode_done_hook(episode_batch):
            ep_return = float(np.sum(episode_batch.rew))

            states = episode_batch.obs
            actions = episode_batch.act
            rewards = episode_batch.rew
            next_states = episode_batch.obs_next
            dones = episode_batch.done

            traj = [
                (s, a, r, ns, d)
                for s, a, r, ns, d in zip(
                    states, actions, rewards, next_states, dones, strict=False
                )
            ]
            self._last_collection_episodes.append((ep_return, traj))
            return None

        train_collector.set_on_episode_done_hook(_episode_done_hook)

    # ------------------------------------------------------------
    # Phase 1: collect + populate good_episodes
    # ------------------------------------------------------------
    def _collect_training_data(self):
        self._last_collection_episodes.clear()

        stats = super()._collect_training_data()

        if stats.n_collected_episodes == 0 or len(self._last_collection_episodes) == 0:
            return stats

        returns = np.array([R for (R, _) in self._last_collection_episodes], dtype=float)
        threshold = float(np.percentile(returns, self.good_ep_percentile * 100.0))

        for R, episode in self._last_collection_episodes:
            if R >= threshold:
                self.good_episodes.append((R, episode))

        # logging
        self._logger.log_update_data(
            {
                "opr/collected_ep_return_mean": float(returns.mean()),
                "opr/collected_ep_return_max": float(returns.max()),
                "opr/collected_ep_threshold": threshold,
                "opr/good_ep_buffer_size": float(len(self.good_episodes)),
            },
            self._current_update_step,
        )

        return stats

    # ------------------------------------------------------------
    # Phase 2: TD update + optional BC
    # ------------------------------------------------------------
    def _update_step(self, collect_stats):
        training_stats = super()._update_step(collect_stats)

        algo = self.algorithm

        if (
            self.enable_bc
            and hasattr(algo, "train_bc_policy")
            and len(self.good_episodes) > 5
        ):
            algo.train_bc_policy(list(self.good_episodes), epochs=self.bc_epochs)
            if hasattr(algo, "last_bc_loss") and getattr(algo, "last_bc_loss") is not None:
                self._logger.log_update_data(
                    {"opr/bc_loss": float(getattr(algo, "last_bc_loss"))},
                    self._current_update_step,
                )

        if len(self.good_episodes) > 0:
            ep_returns = np.array([R for (R, _) in self.good_episodes], dtype=float)
            self._logger.log_update_data(
                {
                    "opr/good_ep_mean": float(ep_returns.mean()),
                    "opr/good_ep_median": float(np.median(ep_returns)),
                    "opr/good_ep_max": float(ep_returns.max()),
                    "opr/good_ep_min": float(ep_returns.min()),
                },
                self._current_update_step,
            )

        return training_stats
