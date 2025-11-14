#!/bin/bash
#SBATCH --job-name=decoder_improved
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --partition=mtech
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

echo "Job starting..."
echo "Loading environment modules..."
module load python/3.10.pytorch
module list
echo ""

echo "Starting training for relu4_1 with IMPROVED architecture..."

# Go to project directory
cd /csehome/m25csa007/m25csa007 || exit 1
echo "Changed directory to: $(pwd)"

# Activate virtual environment
source .venv/bin/activate
echo "Activated venv"

# Set Python path
export PYTHONPATH=/csehome/m25csa007/m25csa007:$PYTHONPATH
echo "PYTHONPATH set"

# Train with IMPROVED decoder architecture
python -m ust_wct.train_notebook_decoder \
    --data train2017 \
    --layer relu4_1 \
    --batch-size 8 \
    --epochs 50 \
    --lr 1e-3 \
    --image-size 256 \
    --out checkpoints/decoder_relu4_1_2_improved.pth \
    --device cuda \
    --data-mode flat \
    --num-workers 4 \
    --log-interval 1000 \
    --save-interval 5000 \
    --adaptive-loss \
    --optimizer adam \
    --scheduler steplr \
    --step-size 15 \
    --step-gamma 0.5 \
    --improved-decoder

echo "Job finished."
