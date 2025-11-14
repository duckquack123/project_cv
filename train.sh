#!/bin/bash

# --- SLURM Directives (from your PDF) ---
#
#Job name:
#SBATCH --job-name=train_decoder_r41_notebook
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


# --- Your Training Command ---
echo "Starting training for relu4_1 with notebook architecture..."

# 1. Change to your project directory
cd /csehome/m25csa007/m25csa007
echo "Changed directory to: $(pwd)"

# 2. Activate your virtual environment
source .venv/bin/activate
echo "Activated venv"

# 3. Set the PYTHONPATH
export PYTHONPATH=.
echo "PYTHONPATH set"

# 4. Run your training script (FRESH START with HIGHER LR + ADAPTIVE LOSS)
# This uses the 'python' from your activated venv,
# but the CUDA from the 'module load' command.
python -m ust_wct.train_notebook_decoder \
    --data train2017 \
    --layer relu4_1 \
    --epochs 50 \
    --batch-size 8 \
    --lr 1e-3 \
    --optimizer adam \
    --device cuda \
    --out checkpoints/decoder_relu4_1_notebook_final_2.pth \
    --num-workers 2 \
    --log-interval 1000 \
    --save-interval 5000 \
    --scheduler steplr \
    --step-size 15 \
    --step-gamma 0.5 \


echo "Job finished."