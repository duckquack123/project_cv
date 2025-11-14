#!/bin/bash

#SBATCH --job-name=resume_decoder_r41
#SBATCH --partition=mtech 
#SBATCH --nodes=1       
#SBATCH --ntasks=1      
#SBATCH --cpus-per-task=2 
#SBATCH --gres=gpu:1

echo "Job starting..."
echo "Loading environment modules..."

# Start with a clean environment
module purge 

# Load the PyTorch module (provides CUDA-enabled PyTorch)
module load python/3.10.pytorch 

# List the loaded modules for verification
echo "Loaded modules:"
module list 

echo "Resuming training for relu4_1 with notebook architecture..."

# 1. Change to your project directory
cd /csehome/m25csa007/m25csa007
echo "Changed directory to: $(pwd)"

# 2. Activate your virtual environment
source .venv/bin/activate
echo "Activated venv"

# 3. Set the PYTHONPATH
export PYTHONPATH=.
echo "PYTHONPATH set"

# 4. Find the latest checkpoint
LATEST_CKPT=$(ls -t checkpoints/decoder_relu4_1_notebook_adaptive_*.pth 2>/dev/null | head -1)

if [ -z "$LATEST_CKPT" ]; then
    echo "No checkpoint found to resume from!"
    exit 1
fi

echo "Resuming from: $LATEST_CKPT"

# 5. Resume training with Adam optimizer
python -m ust_wct.train_notebook_decoder \
    --data train2017 \
    --layer relu4_1 \
    --epochs 25 \
    --batch-size 8 \
    --lr 5e-4 \
    --optimizer adam \
    --device cuda \
    --out checkpoints/decoder_relu4_1_notebook_final.pth \
    --num-workers 2 \
    --log-interval 1000 \
    --save-interval 5000 \
    --scheduler steplr \
    --step-size 15 \
    --step-gamma 0.5 \
    --adaptive-loss \
    --resume-checkpoint "$LATEST_CKPT"

echo "Job finished."
