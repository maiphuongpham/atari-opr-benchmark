import subprocess
import argparse
import os
import multiprocessing as mp
from datetime import datetime

# Standard Atari-49 Games (ALE v5)
ATARI_49 = [
    "ALE/Alien-v5", "ALE/Amidar-v5", "ALE/Assault-v5", "ALE/Asterix-v5",
    "ALE/Asteroids-v5", "ALE/Atlantis-v5", "ALE/BankHeist-v5", "ALE/BattleZone-v5",
    "ALE/BeamRider-v5", "ALE/Bowling-v5", "ALE/Boxing-v5", "ALE/Breakout-v5",
    "ALE/Centipede-v5", "ALE/ChopperCommand-v5", "ALE/CrazyClimber-v5", "ALE/DemonAttack-v5",
    "ALE/DoubleDunk-v5", "ALE/Enduro-v5", "ALE/FishingDerby-v5", "ALE/Freeway-v5",
    "ALE/Frostbite-v5", "ALE/Gopher-v5", "ALE/Gravitar-v5", "ALE/Hero-v5",
    "ALE/IceHockey-v5", "ALE/Jamesbond-v5", "ALE/Kangaroo-v5", "ALE/Krull-v5",
    "ALE/KungFuMaster-v5", "ALE/MontezumaRevenge-v5", "ALE/MsPacman-v5", "ALE/NameThisGame-v5",
    "ALE/Pong-v5", "ALE/PrivateEye-v5", "ALE/Qbert-v5", "ALE/Riverraid-v5",
    "ALE/RoadRunner-v5", "ALE/Robotank-v5", "ALE/Seaquest-v5", "ALE/SpaceInvaders-v5",
    "ALE/StarGunner-v5", "ALE/Tennis-v5", "ALE/TimePilot-v5", "ALE/Tutankham-v5",
    "ALE/UpNDown-v5", "ALE/Venture-v5", "ALE/VideoPinball-v5", "ALE/WizardOfWor-v5",
    "ALE/Zaxxon-v5"
]

def worker(gpu_id, task_queue, logdir, epochs, extra_args):
    """
    Worker process pinned to a specific GPU. 
    Pulls trial tasks from the queue until empty.
    """
    env_vars = os.environ.copy()
    env_vars["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    
    python_path = "/scratch3/maip/miniconda/envs/opr/bin/python"
    script_path = "tianshou/examples/atari/atari_ppo_opr.py"

    while not task_queue.empty():
        try:
            task, seed = task_queue.get_nowait()
        except:
            break
            
        safe_name = task.replace("/", "_")
        trial_logdir = os.path.join(logdir, safe_name)
        
        # Ensure log directory exists
        os.makedirs(trial_logdir, exist_ok=True)
        trial_log_file = os.path.join(trial_logdir, f"seed_{seed}.log")

        print(f"[GPU {gpu_id}] Starting {task} (Seed {seed})")
        
        cmd = [
            python_path, script_path,
            "--task", task,
            "--seed", str(seed),
            "--epoch", str(epochs),
            "--logdir", logdir,
            "--logger", "wandb",
            "--wandb_project", "opr_atari_seeds"
        ] + extra_args

        try:
            with open(trial_log_file, "a") as f:
                f.write(f"\n--- TRIAL START: {datetime.now()} ---\n")
                subprocess.run(cmd, env=env_vars, check=True, stdout=f, stderr=f)
            print(f"[GPU {gpu_id}] Completed {task} (Seed {seed})")
        except Exception as e:
            print(f"!!! Error on GPU {gpu_id} for {task} (Seed {seed}): {str(e)}")

def main():
    parser = argparse.ArgumentParser(description="Parallel Atari-49 Seed Runner")
    parser.add_argument("--games", type=str, nargs="+", default=["all"], help="List of games or 'all'")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 421, 4213])
    parser.add_argument("--gpus", type=int, nargs="+", default=[4, 5, 6, 7])
    parser.add_argument("--workers_per_gpu", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--logdir", type=str, default="logs_seeds")
    
    args, unknown = parser.parse_known_args()
    
    target_games = ATARI_49 if args.games == ["all"] else args.games
    
    # Create Task Queue
    task_queue = mp.Queue()
    for game in target_games:
        for seed in args.seeds:
            task_queue.put((game, seed))
            
    total_tasks = task_queue.qsize()
    print(f"Total Trials to Run: {total_tasks} across {len(args.gpus)} GPUs")

    # Launch processes
    processes = []
    for gpu in args.gpus:
        for _ in range(args.workers_per_gpu):
            p = mp.Process(target=worker, args=(gpu, task_queue, args.logdir, args.epochs, unknown))
            p.start()
            processes.append(p)

    for p in processes:
        p.join()

    print("\n🎯 All experiments finished.")

if __name__ == "__main__":
    main()
