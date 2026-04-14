# # ==========================================================
# # Guaranteed-safe Collector monkey patch
# # ==========================================================
# from tianshou.data import Collector

# def _patch_collector_collect():
#     if hasattr(Collector, "_good_ep_patched"):
#         return  # already patched

#     original_collect = Collector.collect

#     def patched_collect(self, *args, **kwargs):
#         stats = original_collect(self, *args, **kwargs)

#         # No episodes collected → nothing to do
#         if stats.n_collected_episodes == 0:
#             return stats

#         lens = stats.lens
#         if lens is None or len(lens) == 0:
#             return stats

#         # Compute episode boundaries in *buffer index space*
#         starts, ends = [], []
#         cursor = 0
#         for L in lens:
#             starts.append(cursor)
#             ends.append(cursor + L)
#             cursor += L

#         # Attach episode indices onto stats
#         stats.episode_start_indices = starts
#         stats.episode_end_indices = ends

#         # Attach them to the buffer so ReplayBuffer.get_episode can see them
#         if self.buffer is not None:
#             self.buffer._latest_episode_boundaries = (starts, ends)

#         return stats

#     Collector.collect = patched_collect
#     Collector._good_ep_patched = True

# _patch_collector_collect()


# from tianshou.data import ReplayBuffer, VectorReplayBuffer
# import numpy as np

# def rb_get_episode(self, ep_idx: int):
#     """
#     Return the ep_idx-th episode *from the most recent collect call*,
#     using episode boundaries attached by the Collector monkey-patch.
#     """
#     if not hasattr(self, "_latest_episode_boundaries"):
#         raise RuntimeError(
#             "ReplayBuffer has no _latest_episode_boundaries. "
#             "Ensure the Collector.collect monkey-patch ran before training."
#         )

#     starts, ends = self._latest_episode_boundaries
#     start, end = int(starts[ep_idx]), int(ends[ep_idx])

#     # Handle circular buffer wrap-around
#     if end >= start:
#         idxs = np.arange(start, end, dtype=int)
#     else:
#         idxs = np.concatenate([
#             np.arange(start, self._size, dtype=int),
#             np.arange(0, end, dtype=int),
#         ]).astype(int)

#     return self[idxs]

# # Patch BOTH base and vector buffer classes
# ReplayBuffer.get_episode = rb_get_episode
# VectorReplayBuffer.get_episode = rb_get_episode

# import argparse
# import datetime
# import os
# import pprint
# import sys
# from collections.abc import Sequence
# from typing import cast

# import numpy as np
# import torch

# from tianshou.algorithm import DynamicTopKPPO  # <-- your extended PPO class with top-K, shaping, BC, etc.
# from tianshou.algorithm.algorithm_base import Algorithm
# from tianshou.algorithm.modelbased.icm import ICMOnPolicyWrapper
# from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
# from tianshou.algorithm.optim import AdamOptimizerFactory, LRSchedulerFactoryLinear
# # from tianshou.data import Collector, CollectStats, VectorReplayBuffer
# from tianshou.data import CollectStats
# from tianshou.env.atari.atari_network import (
#     DQNet,
#     ScaledObsInputActionReprNet,
#     layer_init,
# )
# from tianshou.env.atari.atari_wrapper import make_atari_env
# from tianshou.highlevel.logger import LoggerFactoryDefault
# from tianshou.trainer import OnPolicyTrainerParams
# from tianshou.utils.net.discrete import (
#     DiscreteActor,
#     DiscreteCritic,
#     IntrinsicCuriosityModule,
# )

# from tianshou.trainer_goodepisodes import OnPolicyTrainerWithGoodEpisodes

# def get_args() -> argparse.Namespace:
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--task", type=str, default="PongNoFrameskip-v4")  # or ALE/Pong-v5 if patched
#     parser.add_argument("--seed", type=int, default=4213)
#     parser.add_argument("--scale_obs", type=int, default=1)
#     parser.add_argument("--buffer_size", type=int, default=100000)
#     parser.add_argument("--lr", type=float, default=2.5e-4)
#     parser.add_argument("--gamma", type=float, default=0.99)
#     parser.add_argument("--epoch", type=int, default=100)
#     parser.add_argument("--epoch_num_steps", type=int, default=100000)
#     parser.add_argument("--collection_step_num_env_steps", type=int, default=1000)
#     parser.add_argument("--update_step_num_repetitions", type=int, default=4)
#     parser.add_argument("--batch_size", type=int, default=256)
#     parser.add_argument("--hidden_size", type=int, default=512)
#     parser.add_argument("--num_train_envs", type=int, default=10)
#     parser.add_argument("--num_test_envs", type=int, default=10)
#     parser.add_argument("--return_scaling", type=int, default=False)
#     parser.add_argument("--vf_coef", type=float, default=0.25)
#     parser.add_argument("--ent_coef", type=float, default=0.01)
#     parser.add_argument("--gae_lambda", type=float, default=0.95)
#     parser.add_argument("--lr_decay", type=int, default=True)
#     parser.add_argument("--max_grad_norm", type=float, default=0.5)
#     parser.add_argument("--eps_clip", type=float, default=0.1)
#     parser.add_argument("--dual_clip", type=float, default=None)
#     parser.add_argument("--value_clip", type=int, default=1)
#     parser.add_argument("--advantage_normalization", type=int, default=1)
#     parser.add_argument("--recompute_adv", type=int, default=0)
#     parser.add_argument("--logdir", type=str, default="log")
#     parser.add_argument("--render", type=float, default=0.0)
#     parser.add_argument(
#         "--device",
#         type=str,
#         default="cuda" if torch.cuda.is_available() else "cpu",
#     )
#     parser.add_argument("--frames_stack", type=int, default=4)
#     parser.add_argument("--resume_path", type=str, default=None)
#     parser.add_argument("--resume_id", type=str, default=None)
#     parser.add_argument(
#         "--logger",
#         type=str,
#         default="tensorboard",
#         choices=["tensorboard", "wandb"],
#     )
#     parser.add_argument("--wandb_project", type=str, default="atari.benchmark")
#     parser.add_argument(
#         "--watch",
#         default=False,
#         action="store_true",
#         help="watch the play of pre-trained policy only",
#     )
#     parser.add_argument("--save_buffer_name", type=str, default=None)
#     parser.add_argument(
#         "--icm_lr_scale",
#         type=float,
#         default=0.0,
#         help="use intrinsic curiosity module with this lr scale",
#     )
#     parser.add_argument(
#         "--icm_reward_scale",
#         type=float,
#         default=0.01,
#         help="scaling factor for intrinsic curiosity reward",
#     )
#     parser.add_argument(
#         "--icm_forward_loss_weight",
#         type=float,
#         default=0.2,
#         help="weight for the forward model loss in ICM",
#     )

#     # 🔧 OPR / good-episode specific args
#     parser.add_argument("--opr_topk", type=int, default=100, help="top-K episodes to keep")
#     parser.add_argument(
#         "--opr_shaping_mode",
#         type=str,
#         default="directional_kl",
#         choices=["directional_kl", "good_episode", "none"],
#         help="reward shaping mode in PPO_OPR",
#     )
#     parser.add_argument(
#         "--opr_shaping_scale",
#         type=float,
#         default=0.5,
#         help="scale factor for shaping term (e.g. directional KL)",
#     )
#     parser.add_argument(
#         "--opr_clip_shaping",
#         type=float,
#         default=2.0,
#         help="clip shaping delta in [-clip, clip]",
#     )
#     parser.add_argument(
#         "--opr_enable_bc",
#         type=int,
#         default=1,
#         help="whether to enable behavior cloning on top-K episodes (1/0)",
#     )
#     parser.add_argument(
#         "--opr_enable_sil",
#         type=int,
#         default=0,
#         help="whether to enable SIL on top-K episodes (1/0)",
#     )
#     parser.add_argument(
#         "--opr_bc_epochs",
#         type=int,
#         default=3,
#         help="BC epochs per call",
#     )
#     parser.add_argument(
#         "--opr_dist_update_interval",
#         type=int,
#         default=50,
#         help="epochs between recomputing good-episode distribution",
#     )
#     parser.add_argument(
#         "--opr_good_ep_percentile",
#         type=float,
#         default=0.75,
#         help="percentile for selecting good episodes (0.0-1.0)",
#     )

#     return parser.parse_args()


# def main(args: argparse.Namespace = get_args()) -> None:
#     # envs
#     env, train_envs, test_envs = make_atari_env(
#         args.task,
#         args.seed,
#         args.num_train_envs,
#         args.num_test_envs,
#         scale=0,
#         frame_stack=args.frames_stack,
#     )
#     args.state_shape = cast(tuple[int, ...], env.observation_space.shape)
#     args.action_shape = cast(Sequence[int] | int, env.action_space.shape or env.action_space.n)  # type: ignore

#     print("Observations shape:", args.state_shape)
#     print("Actions shape:", args.action_shape)

#     # seed
#     np.random.seed(args.seed)
#     torch.manual_seed(args.seed)

#     # model
#     c, h, w = args.state_shape
#     net: ScaledObsInputActionReprNet | DQNet
#     net = DQNet(
#         c=c,
#         h=h,
#         w=w,
#         action_shape=args.action_shape,
#         features_only=True,
#         output_dim_added_layer=args.hidden_size,
#         layer_init=layer_init,
#     )
#     if args.scale_obs:
#         net = ScaledObsInputActionReprNet(net)
#     actor = DiscreteActor(preprocess_net=net, action_shape=args.action_shape, softmax_output=False)
#     critic = DiscreteCritic(preprocess_net=net)
#     optim = AdamOptimizerFactory(lr=args.lr, eps=1e-5)

#     if args.lr_decay:
#         optim.with_lr_scheduler_factory(
#             LRSchedulerFactoryLinear(
#                 max_epochs=args.epoch,
#                 epoch_num_steps=args.epoch_num_steps,
#                 collection_step_num_env_steps=args.collection_step_num_env_steps,
#             )
#         )

#     # algorithm: DiscreteActorPolicy + PPO_OPR
#     policy = DiscreteActorPolicy(
#         actor=actor,
#         action_space=env.action_space,
#     )

#     action_dim = int(np.prod(args.action_shape))

#     algorithm: PPO_OPR = DynamicTopKPPO(
#         policy=policy,
#         critic=critic,
#         optim=optim,
#         gamma=args.gamma,
#         gae_lambda=args.gae_lambda,
#         max_grad_norm=args.max_grad_norm,
#         vf_coef=args.vf_coef,
#         ent_coef=args.ent_coef,
#         return_scaling=args.return_scaling,
#         eps_clip=args.eps_clip,
#         value_clip=bool(args.value_clip),
#         dual_clip=args.dual_clip,
#         advantage_normalization=bool(args.advantage_normalization),
#         recompute_advantage=bool(args.recompute_adv),
#         # 🔧 OPR / distribution-shaping specific
#         topk=args.opr_topk,
#         shaping_mode=args.opr_shaping_mode,
#         shaping_scale=args.opr_shaping_scale,
#         clip_shaping=args.opr_clip_shaping,
#         action_dim=action_dim,
#     ).to(args.device)

#     # optional ICM wrapper (still works, wraps PPO_OPR)
#     if args.icm_lr_scale > 0:
#         c, h, w = args.state_shape
#         feature_net = DQNet(c=c, h=h, w=w, action_shape=args.action_shape, features_only=True)
#         feature_dim = feature_net.output_dim
#         icm_net = IntrinsicCuriosityModule(
#             feature_net=feature_net.net,
#             feature_dim=feature_dim,
#             action_dim=action_dim,
#             hidden_sizes=[args.hidden_size],
#         )
#         icm_optim = AdamOptimizerFactory(lr=args.lr)
#         algorithm = ICMOnPolicyWrapper(  # type: ignore[assignment]
#             wrapped_algorithm=algorithm,
#             model=icm_net,
#             optim=icm_optim,
#             lr_scale=args.icm_lr_scale,
#             reward_scale=args.icm_reward_scale,
#             forward_loss_weight=args.icm_forward_loss_weight,
#         ).to(args.device)

#     # resume
#     if args.resume_path:
#         algorithm.load_state_dict(torch.load(args.resume_path, map_location=args.device))
#         print("Loaded agent from: ", args.resume_path)

#     # buffer
#     buffer = VectorReplayBuffer(
#         args.buffer_size,
#         buffer_num=len(train_envs),
#         ignore_obs_next=True,
#         save_only_last_obs=True,
#         stack_num=args.frames_stack,
#     )

#     # collectors
#     train_collector = Collector[CollectStats](
#         algorithm, train_envs, buffer, exploration_noise=True
#     )
#     test_collector = Collector[CollectStats](algorithm, test_envs, exploration_noise=True)

#     # logging
#     now = datetime.datetime.now().strftime("%y%m%d-%H%M%S")
#     args.algo_name = "ppo_icm" if args.icm_lr_scale > 0 else "ppo_opr"
#     log_name = os.path.join(args.task, args.algo_name, str(args.seed), now)
#     log_path = os.path.join(args.logdir, log_name)

#     logger_factory = LoggerFactoryDefault()
#     if args.logger == "wandb":
#         logger_factory.logger_type = "wandb"
#         logger_factory.wandb_project = args.wandb_project
#     else:
#         logger_factory.logger_type = "tensorboard"

#     logger = logger_factory.create_logger(
#         log_dir=log_path,
#         experiment_name=log_name,
#         run_id=args.resume_id,
#         config_dict=vars(args),
#     )

#     def save_best_fn(policy: Algorithm) -> None:
#         torch.save(policy.state_dict(), os.path.join(log_path, "policy.pth"))

#     def stop_fn(mean_rewards: float) -> bool:
#         if env.spec.reward_threshold:  # type: ignore
#             return mean_rewards >= env.spec.reward_threshold  # type: ignore
#         if "Pong" in args.task:
#             return mean_rewards >= 20
#         return False

#     def save_checkpoint_fn(epoch: int, env_step: int, gradient_step: int) -> str:
#         ckpt_path = os.path.join(log_path, f"checkpoint_{epoch}.pth")
#         torch.save({"model": algorithm.state_dict()}, ckpt_path)
#         return ckpt_path

#     def watch() -> None:
#         print("Setup test envs ...")
#         test_envs.seed(args.seed)
#         if args.save_buffer_name:
#             print(f"Generate buffer with size {args.buffer_size}")
#             buffer = VectorReplayBuffer(
#                 args.buffer_size,
#                 buffer_num=len(test_envs),
#                 ignore_obs_next=True,
#                 save_only_last_obs=True,
#                 stack_num=args.frames_stack,
#             )
#             collector = Collector[CollectStats](
#                 algorithm, test_envs, buffer, exploration_noise=True
#             )
#             result = collector.collect(n_step=args.buffer_size, reset_before_collect=True)
#             print(f"Save buffer into {args.save_buffer_name}")
#             buffer.save_hdf5(args.save_buffer_name)
#         else:
#             print("Testing agent ...")
#             test_collector.reset()
#             result = test_collector.collect(n_episode=args.num_test_envs, render=args.render)
#         result.pprint_asdict()

#     if args.watch:
#         watch()
#         sys.exit(0)

#     # warmup: collect some transitions
#     train_collector.reset()
#     train_collector.collect(n_step=args.batch_size * args.num_train_envs)

#     # trainer params (same as before)
#     trainer_params = OnPolicyTrainerParams(
#         train_collector=train_collector,
#         test_collector=test_collector,
#         max_epochs=args.epoch,
#         epoch_num_steps=args.epoch_num_steps,
#         update_step_num_repetitions=args.update_step_num_repetitions,
#         test_step_num_episodes=args.num_test_envs,
#         batch_size=args.batch_size,
#         collection_step_num_env_steps=args.collection_step_num_env_steps,
#         stop_fn=stop_fn,
#         save_best_fn=save_best_fn,
#         logger=logger,
#         test_in_train=False,
#         resume_from_log=args.resume_id is not None,
#         save_checkpoint_fn=save_checkpoint_fn,
#     )

#     # ✅ use your good-episode-aware trainer instead of algorithm.run_training(...)
#     trainer = OnPolicyTrainerWithGoodEpisodes(
#         algorithm=algorithm,
#         params=trainer_params,
#         good_ep_maxlen=1000,
#         good_ep_percentile=args.opr_good_ep_percentile,
#         enable_behavior_cloning=bool(args.opr_enable_bc),
#         enable_sil=bool(args.opr_enable_sil),
#         bc_epochs=args.opr_bc_epochs,
#         distribution_update_interval=args.opr_dist_update_interval,
#     )
#     result = trainer.run()

#     pprint.pprint(result)
#     watch()


# if __name__ == "__main__":
#     main(get_args())

# ==========================================================
# Monkey patch Collector.collect to expose episode boundaries
# ==========================================================
from tianshou.data import Collector, CollectStats, ReplayBuffer, VectorReplayBuffer

def _patch_collector_collect() -> None:
    if hasattr(Collector, "_good_ep_patched"):
        return  # already patched

    original_collect = Collector.collect

    def patched_collect(self, *args, **kwargs):
        stats: CollectStats = original_collect(self, *args, **kwargs)

        # No episodes collected → nothing to do
        if stats.n_collected_episodes == 0:
            return stats

        lens = stats.lens
        if lens is None or len(lens) == 0:
            return stats

        # Compute episode boundaries in buffer index space
        starts, ends = [], []
        cursor = 0
        for L in lens:
            starts.append(cursor)
            ends.append(cursor + L)
            cursor += L

        # Attach episode indices onto stats
        stats.episode_start_indices = starts
        stats.episode_end_indices = ends

        # Attach them to the buffer so ReplayBuffer.get_episode can see them
        if self.buffer is not None:
            self.buffer._latest_episode_boundaries = (starts, ends)

        return stats

    Collector.collect = patched_collect
    Collector._good_ep_patched = True  # type: ignore[attr-defined]


_patch_collector_collect()


# ==========================================================
# Monkey patch ReplayBuffer.{base,vector}.get_episode
# ==========================================================
import numpy as np

def rb_get_episode(self, ep_idx: int):
    """
    Return the ep_idx-th episode *from the most recent collect call*,
    using episode boundaries attached by the Collector monkey-patch.
    """
    if not hasattr(self, "_latest_episode_boundaries"):
        raise RuntimeError(
            "ReplayBuffer has no _latest_episode_boundaries. "
            "Ensure the Collector.collect monkey-patch ran before training."
        )

    starts, ends = self._latest_episode_boundaries
    start, end = int(starts[ep_idx]), int(ends[ep_idx])

    # Handle circular buffer wrap-around
    if end >= start:
        idxs = np.arange(start, end, dtype=int)
    else:
        idxs = np.concatenate(
            [
                np.arange(start, self._size, dtype=int),
                np.arange(0, end, dtype=int),
            ]
        ).astype(int)

    return self[idxs]


ReplayBuffer.get_episode = rb_get_episode  # type: ignore[assignment]
VectorReplayBuffer.get_episode = rb_get_episode  # type: ignore[assignment]

# ==========================================================
# Standard Atari PPO + OPR imports
# ==========================================================
import argparse
import datetime
import os
import pprint
import sys
from collections.abc import Sequence
from typing import cast

import torch

from tianshou.algorithm import DynamicTopKPPO
from tianshou.algorithm.algorithm_base import Algorithm
from tianshou.algorithm.modelbased.icm import ICMOnPolicyWrapper
from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory, LRSchedulerFactoryLinear
from tianshou.env.atari.atari_network import (
    DQNet,
    ScaledObsInputActionReprNet,
    layer_init,
)
from tianshou.env.atari.atari_wrapper import make_atari_env
from tianshou.highlevel.logger import LoggerFactoryDefault
from tianshou.trainer import OnPolicyTrainerParams
from tianshou.utils.net.discrete import (
    DiscreteActor,
    DiscreteCritic,
    IntrinsicCuriosityModule,
)

from tianshou.trainer_goodepisodes import OnPolicyTrainerWithGoodEpisodes


# ==========================================================
# Argument parsing
# ==========================================================
def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="PongNoFrameskip-v4")
    parser.add_argument("--seed", type=int, default=4213)
    parser.add_argument("--scale_obs", type=int, default=1)
    parser.add_argument("--buffer_size", type=int, default=100000)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epoch", type=int, default=500) # 100
    parser.add_argument("--epoch_num_steps", type=int, default=100000)
    parser.add_argument("--collection_step_num_env_steps", type=int, default=1000)
    parser.add_argument("--update_step_num_repetitions", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--hidden_size", type=int, default=512)
    parser.add_argument("--num_train_envs", type=int, default=10) # 10
    parser.add_argument("--num_test_envs", type=int, default=10) # 10
    parser.add_argument("--return_scaling", type=int, default=False)
    parser.add_argument("--vf_coef", type=float, default=0.25)
    parser.add_argument("--ent_coef", type=float, default=0.01)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--lr_decay", type=int, default=True)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--eps_clip", type=float, default=0.1)
    parser.add_argument("--dual_clip", type=float, default=None)
    parser.add_argument("--value_clip", type=int, default=1)
    parser.add_argument("--advantage_normalization", type=int, default=1)
    parser.add_argument("--recompute_adv", type=int, default=0)
    parser.add_argument("--logdir", type=str, default="log")
    parser.add_argument("--render", type=float, default=0.0)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--frames_stack", type=int, default=4)
    parser.add_argument("--resume_path", type=str, default=None)
    parser.add_argument("--resume_id", type=str, default=None)
    parser.add_argument(
        "--logger",
        type=str,
        default="tensorboard",
        choices=["tensorboard", "wandb"],
    )
    parser.add_argument("--wandb_project", type=str, default="atari.benchmark")
    parser.add_argument(
        "--watch",
        default=False,
        action="store_true",
        help="watch the play of pre-trained policy only",
    )
    parser.add_argument("--save_buffer_name", type=str, default=None)
    parser.add_argument(
        "--icm_lr_scale",
        type=float,
        default=0.0,
        help="use intrinsic curiosity module with this lr scale",
    )
    parser.add_argument(
        "--icm_reward_scale",
        type=float,
        default=0.01,
        help="scaling factor for intrinsic curiosity reward",
    )
    parser.add_argument(
        "--icm_forward_loss_weight",
        type=float,
        default=0.2,
        help="weight for the forward model loss in ICM",
    )

    # OPR / good-episode specific args
    parser.add_argument("--opr_topk", type=int, default=100, help="top-K episodes to keep")
    parser.add_argument(
        "--opr_shaping_mode",
        type=str,
        default="directional_kl",
        choices=["directional_kl", "good_episode", "none"],
        help="reward shaping mode in PPO_OPR",
    )
    parser.add_argument(
        "--opr_shaping_scale",
        type=float,
        default=0.5,
        help="scale factor for shaping term",
    )
    parser.add_argument(
        "--opr_clip_shaping",
        type=float,
        default=2.0,
        help="clip shaping delta in [-clip, clip]",
    )
    parser.add_argument(
        "--opr_enable_bc",
        type=int,
        default=1,
        help="whether to enable behavior cloning on top-K episodes (1/0)",
    )
    parser.add_argument(
        "--opr_enable_sil",
        type=int,
        default=0,
        help="whether to enable SIL on top-K episodes (1/0)",
    )
    parser.add_argument(
        "--opr_bc_epochs",
        type=int,
        default=3,
        help="BC epochs per call",
    )
    parser.add_argument(
        "--opr_dist_update_interval",
        type=int,
        default=50,
        help="epochs between recomputing good-episode distribution (currently stored only)",
    )
    parser.add_argument(
        "--opr_good_ep_percentile",
        type=float,
        default=0.75,
        help="percentile for selecting good episodes (0.0–1.0)",
    )

    return parser.parse_args()


# ==========================================================
# Main
# ==========================================================
def main(args: argparse.Namespace = get_args()) -> None:
    # envs
    env, train_envs, test_envs = make_atari_env(
        args.task,
        args.seed,
        args.num_train_envs,
        args.num_test_envs,
        scale=0,
        frame_stack=args.frames_stack,
    )
    args.state_shape = cast(tuple[int, ...], env.observation_space.shape)
    args.action_shape = cast(
        Sequence[int] | int,
        env.action_space.shape or env.action_space.n,  # type: ignore
    )

    print("Observations shape:", args.state_shape)
    print("Actions shape:", args.action_shape)

    # seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # model
    c, h, w = args.state_shape
    net: ScaledObsInputActionReprNet | DQNet
    net = DQNet(
        c=c,
        h=h,
        w=w,
        action_shape=args.action_shape,
        features_only=True,
        output_dim_added_layer=args.hidden_size,
        layer_init=layer_init,
    )
    if args.scale_obs:
        net = ScaledObsInputActionReprNet(net)

    actor = DiscreteActor(
        preprocess_net=net,
        action_shape=args.action_shape,
        softmax_output=False,
    )
    critic = DiscreteCritic(preprocess_net=net)
    optim = AdamOptimizerFactory(lr=args.lr, eps=1e-5)

    if args.lr_decay:
        optim.with_lr_scheduler_factory(
            LRSchedulerFactoryLinear(
                max_epochs=args.epoch,
                epoch_num_steps=args.epoch_num_steps,
                collection_step_num_env_steps=args.collection_step_num_env_steps,
            )
        )

    # algorithm: DiscreteActorPolicy + DynamicTopKPPO
    policy = DiscreteActorPolicy(
        actor=actor,
        action_space=env.action_space,
    )

    # Atari action_dim (discrete)
    if isinstance(args.action_shape, int):
        action_dim = args.action_shape
    else:
        action_dim = int(np.prod(args.action_shape))

    algorithm = DynamicTopKPPO(
        policy=policy,
        critic=critic,
        optim=optim,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        max_grad_norm=args.max_grad_norm,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        return_scaling=bool(args.return_scaling),
        eps_clip=args.eps_clip,
        value_clip=bool(args.value_clip),
        dual_clip=args.dual_clip,
        advantage_normalization=bool(args.advantage_normalization),
        recompute_advantage=bool(args.recompute_adv),
        # OPR-specific
        topk=args.opr_topk,
        shaping_mode=args.opr_shaping_mode,
        shaping_scale=args.opr_shaping_scale,
        clip_shaping=args.opr_clip_shaping,
        action_dim=action_dim,
    ).to(args.device)

    # optional ICM wrapper (only needed if you actually use icm_lr_scale > 0)
    if args.icm_lr_scale > 0:
        feature_net = DQNet(
            c=c,
            h=h,
            w=w,
            action_shape=args.action_shape,
            features_only=True,
        )
        feature_dim = feature_net.output_dim
        icm_net = IntrinsicCuriosityModule(
            feature_net=feature_net.net,
            feature_dim=feature_dim,
            action_dim=action_dim,
            hidden_sizes=[args.hidden_size],
        )
        icm_optim = AdamOptimizerFactory(lr=args.lr)
        algorithm = ICMOnPolicyWrapper(  # type: ignore[assignment]
            wrapped_algorithm=algorithm,
            model=icm_net,
            optim=icm_optim,
            lr_scale=args.icm_lr_scale,
            reward_scale=args.icm_reward_scale,
            forward_loss_weight=args.icm_forward_loss_weight,
        ).to(args.device)

    # resume
    if args.resume_path:
        algorithm.load_state_dict(torch.load(args.resume_path, map_location=args.device))
        print("Loaded agent from:", args.resume_path)

    # buffer (already patched with get_episode)
    buffer = VectorReplayBuffer(
        args.buffer_size,
        buffer_num=len(train_envs),
        ignore_obs_next=True,
        save_only_last_obs=True,
        stack_num=args.frames_stack,
    )

    # collectors
    train_collector = Collector(
        algorithm, train_envs, buffer, exploration_noise=True
    )
    test_collector = Collector(
        algorithm, test_envs, exploration_noise=True
    )

    # logging
    now = datetime.datetime.now().strftime("%y%m%d-%H%M%S")
    args.algo_name = "ppo_icm" if args.icm_lr_scale > 0 else "ppo_opr"
    log_name = os.path.join(args.task, args.algo_name, str(args.seed), now)
    log_path = os.path.join(args.logdir, log_name)

    logger_factory = LoggerFactoryDefault()
    if args.logger == "wandb":
        logger_factory.logger_type = "wandb"
        logger_factory.wandb_project = args.wandb_project
    else:
        logger_factory.logger_type = "tensorboard"

    logger = logger_factory.create_logger(
        log_dir=log_path,
        experiment_name=log_name,
        run_id=args.resume_id,
        config_dict=vars(args),
    )

    def save_best_fn(policy: Algorithm) -> None:
        torch.save(policy.state_dict(), os.path.join(log_path, "policy.pth"))

    def stop_fn(mean_rewards: float) -> bool:
        if env.spec.reward_threshold:  # type: ignore[truthy-function]
            return mean_rewards >= env.spec.reward_threshold  # type: ignore[index]
        if "Pong" in args.task:
            return mean_rewards >= 20
        return False

    def save_checkpoint_fn(epoch: int, env_step: int, gradient_step: int) -> str:
        # Save every 50 epochs as requested
        if epoch % 50 == 0:
            ckpt_path = os.path.join(log_path, f"checkpoint_epoch{epoch}_seed{args.seed}.pth")
            # Save the full state for seamless resumption
            checkpoint_data = {
                "model": algorithm.state_dict(),
                "optim": algorithm.optim.state_dict(),
                "epoch": epoch,
                "env_step": env_step,
            }
            # Also save the BC policy weights if available (essential for OPR shaping resume)
            if hasattr(algorithm, "bc_policy") and algorithm.bc_policy is not None:
                checkpoint_data["bc_model"] = algorithm.bc_policy.state_dict()

            torch.save(checkpoint_data, ckpt_path)
            return ckpt_path
        return ""

    def watch() -> None:
        print("Setup test envs ...")
        test_envs.seed(args.seed)
        if args.save_buffer_name:
            print(f"Generate buffer with size {args.buffer_size}")
            buf = VectorReplayBuffer(
                args.buffer_size,
                buffer_num=len(test_envs),
                ignore_obs_next=True,
                save_only_last_obs=True,
                stack_num=args.frames_stack,
            )
            collector = Collector(algorithm, test_envs, buf, exploration_noise=True)
            result = collector.collect(
                n_step=args.buffer_size,
                reset_before_collect=True,
            )
            print(f"Save buffer into {args.save_buffer_name}")
            buf.save_hdf5(args.save_buffer_name)
        else:
            print("Testing agent ...")
            test_collector.reset()
            result = test_collector.collect(
                n_episode=args.num_test_envs,
                render=args.render,
            )
        result.pprint_asdict()

    if args.watch:
        watch()
        sys.exit(0)

    # warmup: collect some transitions
    train_collector.reset()
    train_collector.collect(n_step=args.batch_size * args.num_train_envs)

    # trainer params
    trainer_params = OnPolicyTrainerParams(
        train_collector=train_collector,
        test_collector=test_collector,
        max_epochs=args.epoch,
        epoch_num_steps=args.epoch_num_steps,
        update_step_num_repetitions=args.update_step_num_repetitions,
        test_step_num_episodes=args.num_test_envs,
        batch_size=args.batch_size,
        collection_step_num_env_steps=args.collection_step_num_env_steps,
        stop_fn=stop_fn,
        save_best_fn=save_best_fn,
        logger=logger,
        test_in_train=False,
        resume_from_log=args.resume_id is not None,
        save_checkpoint_fn=save_checkpoint_fn,
    )

    # good-episode-aware trainer
    trainer = OnPolicyTrainerWithGoodEpisodes(
        algorithm=algorithm,
        params=trainer_params,
        good_ep_maxlen=1000,
        good_ep_percentile=args.opr_good_ep_percentile,
        enable_behavior_cloning=bool(args.opr_enable_bc),
        enable_sil=bool(args.opr_enable_sil),
        bc_epochs=args.opr_bc_epochs,
        distribution_update_interval=args.opr_dist_update_interval,
    )

    result = trainer.run()

    pprint.pprint(result)
    watch()


if __name__ == "__main__":
    main(get_args())
