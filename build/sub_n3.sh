cd ~/trm/code
O=~/trm/runs/nq16
mkdir -p $O
sbatch --parsable --gres=gpu:A30:1 -c 16 -J n3-nq16 scripts/hpc3_gpu.sbatch bash -c "
set -e
python experiments/nqueens/train_nq.py gen --n 16 --train 300000 --test 1200 --workers 16 --out $O/data
python experiments/nqueens/train_nq.py train --data $O/data --hours 4 --out $O/run
for s in 0 1 2; do python experiments/nqueens/train_nq.py trace --data $O/data --weights $O/run/weights.npz --copies 8 --seed \$s --out results/nqueens/traces_nq16_k8_seed\$s.npz; done
"
