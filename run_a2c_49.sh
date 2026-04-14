#!/usr/bin/env bash
set -euo pipefail

# ----------------------------------------------------------
# CPU thread caps (prevents MKL/OpenMP oversubscription)
# ----------------------------------------------------------
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export NUMEXPR_NUM_THREADS=${NUMEXPR_NUM_THREADS:-1}
export VECLIB_MAXIMUM_THREADS=${VECLIB_MAXIMUM_THREADS:-1}

# PyTorch thread caps (CPU ops + interop)
export TORCH_NUM_THREADS=${TORCH_NUM_THREADS:-1}
export TORCH_NUM_INTEROP_THREADS=${TORCH_NUM_INTEROP_THREADS:-1}

### ----------------------------------------------------------

# --- Resolve paths (so python never gets a directory by mistake) ---
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${SCRIPT_DIR}/tianshou/examples/atari/atari_ppo_opr.py"

if [[ ! -f "$PY" ]]; then
  echo "ERROR: $PY not found. Ensure the Tianshou repo is cloned next to this script."
  exit 1
fi

# --- GPUs to use (avoid 0–3) ---
GPU_IDS=(2 3 4 5)
NUM_GPUS=${#GPU_IDS[@]}   # 4 workers

# --- Training budget placeholder (unused for now, controlled in Python) ---
TOTAL_STEPS=${TOTAL_STEPS:-1000000}

# --- Game list (49 Atari) ---
GAMES=(
ALE/Alien-v5 ALE/Amidar-v5 ALE/Assault-v5 ALE/Asterix-v5 
ALE/Asteroids-v5 ALE/Atlantis-v5
ALE/BankHeist-v5 ALE/BattleZone-v5 
ALE/BeamRider-v5 ALE/Bowling-v5 ALE/Boxing-v5 ALE/Breakout-v5
ALE/Centipede-v5 ALE/ChopperCommand-v5 ALE/CrazyClimber-v5 ALE/DemonAttack-v5 ALE/DoubleDunk-v5 ALE/Enduro-v5
ALE/FishingDerby-v5 ALE/Freeway-v5 ALE/Frostbite-v5 ALE/Gopher-v5 ALE/Gravitar-v5 ALE/Hero-v5
ALE/IceHockey-v5 ALE/Jamesbond-v5 ALE/Kangaroo-v5 ALE/Krull-v5 ALE/KungFuMaster-v5 ALE/MontezumaRevenge-v5
ALE/MsPacman-v5 ALE/NameThisGame-v5 ALE/Pong-v5 ALE/PrivateEye-v5 ALE/Qbert-v5 ALE/Riverraid-v5
ALE/RoadRunner-v5 ALE/Robotank-v5 ALE/Seaquest-v5 ALE/SpaceInvaders-v5 ALE/StarGunner-v5 ALE/Tennis-v5
ALE/TimePilot-v5 ALE/Tutankham-v5 ALE/UpNDown-v5 ALE/Venture-v5 ALE/VideoPinball-v5 ALE/WizardOfWor-v5
ALE/Zaxxon-v5
)

# Worker: each worker is pinned to a single GPU and runs every NUM_GPUS-th game
worker() {
  local GPU_ID="$1"
  local OFFSET="$2"

  local N_GAMES="${#GAMES[@]}"
  local i="$OFFSET"

  echo "[WORKER GPU ${GPU_ID}] starting, offset ${OFFSET}, total games ${N_GAMES}"

  # pin all games in this worker to this GPU
  export CUDA_VISIBLE_DEVICES="${GPU_ID}"

  while (( i < N_GAMES )); do
    local GAME="${GAMES[$i]}"
    local SAFE="${GAME//\//_}"
    local LOGDIR="${SCRIPT_DIR}/logs_ppo/${SAFE}"

    echo "========== TRAINING (PPO): $GAME  [physical GPU ${GPU_ID}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}] =========="

    /scratch3/maip/miniconda/envs/opr/bin/python "$PY" \
      --task "$GAME" \
      --logdir "$LOGDIR" \
      --logger wandb \
      --wandb_project opr_atari \
      --epoch 500 \
      --opr_enable_bc 1 \
      --opr_shaping_mode directional_kl \
      --opr_topk 100 \
      --opr_bc_epochs 3 \
      --opr_good_ep_percentile 0.75

    echo "✅ DONE: $GAME  [GPU ${GPU_ID}]"

    (( i += NUM_GPUS ))
  done

  echo "[WORKER GPU ${GPU_ID}] finished all assigned games."
}

export SCRIPT_DIR PY GAMES NUM_GPUS

# Launch one worker per GPU
for idx in "${!GPU_IDS[@]}"; do
  GPU_ID="${GPU_IDS[$idx]}"
  worker "${GPU_ID}" "${idx}" &
done

# Wait for all workers
wait
echo "🎯 All Atari runs completed."
