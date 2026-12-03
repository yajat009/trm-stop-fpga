#!/bin/bash
# Generic one-GPU job for the novelty experiments: sbatch -J name scripts/hpc3_gpu.sbatch python ...
#SBATCH -A eecs195221_class_gpu
#SBATCH -p gpu
#SBATCH --gres=gpu:A100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /data/homezvol1/ynagaraj/trm/runs/%x-%j.out
source ~/miniconda3/etc/profile.d/conda.sh; conda activate latentmas
cd /data/homezvol1/ynagaraj/trm/code
nvidia-smi -L
"$@"
