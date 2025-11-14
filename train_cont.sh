#!/bin/bash

# --- SLURM Directives (from your PDF) ---
#
#Job name:
#SBATCH --job-name=continue_decoder
#
# Partition:
# Using 'mtech' partition based on your sinfo output
#SBATCH --partition=mtech 
#
# Resources:
#SBATCH --nodes=1       
#SBATCH --ntasks=1      
#SBATCH --cpus-per-task=2 
#SBATCH --gres=gpu:1      # <-- This is essential for '--device cuda'
#
# --- End of SLURM Directives ---


# --- Environment Setup (from your PDF) ---
echo "Job starting..."
echo "Loading environment modules..."

# Start with a clean environment
module purge 

# Load the PyTorch module (provides CUDA-enabled PyTorch)
module load python/3.10.pytorch 

# List the loaded modules for verification
echo "Loaded modules:"
module list 


# --- Your Training Command (Continue from checkpoint) ---
echo "Continuing training from checkpoint..."

# 1. Change to your project directory
cd /csehome/m25csa007/m25csa007
echo "Changed directory to: $(pwd)"

# 2. Activate your virtual environment
source .venv/bin/activate
echo "Activated venv"

# 3. Set the PYTHONPATH
export PYTHONPATH=.
echo "PYTHONPATH set"

# 4. Run your training script with --resume flag
# This continues training from an existing checkpoint
python -m ust_wct.train_decoder_stub \
    --data train2017 \
    --layer relu4_1 \
    --epochs 10 \
    --batch-size 4 \
    --lr 1e-3 \
    --device cuda \
    --out checkpoints/decoder_r41_complex_continued.pth \
    --num-workers 1 \
    --resume checkpoints/decoder_r41_complex.pth \
    --start-epoch 16

echo "Job finished."
