#!/bin/bash
#SBATCH --job-name=train_pretrained_style
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
#SBATCH --partition=mtech
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

echo "=========================================="
echo "Training Pretrained-Style Decoder"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "=========================================="
echo ""

# Activate virtual environment
source .venv/bin/activate

# Run training with pretrained-style decoder architecture
python -m ust_wct.train_notebook_decoder \
    --data train2017 \
    --layer relu4_1 \
    --pretrained-style-decoder \
    --optimizer adam \
    --lr 5e-4 \
    --epochs 50 \
    --batch-size 8 \
    --image-size 256 \
    --scheduler steplr \
    --step-size 15 \
    --step-gamma 0.5 \
    --adaptive-loss \
    --num-workers 4 \
    --log-interval 100 \
    --save-interval 5000 \
    --out checkpoints/decoder_relu4_1_pretrained_style.pth

echo ""
echo "=========================================="
echo "Training completed!"
echo "=========================================="
