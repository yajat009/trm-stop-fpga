cd ~/trm/code
W=~/trm/runs/extC/weights.npz; D=~/trm/data/test.csv; O=results/novelty/extC
S="sbatch --parsable --gres=gpu:A30:1"
# 1. bit-exact check (also builds the int8 q cache), int4 q cache via int4 bit-exact check
b8=$($S -J n1-bitexact scripts/hpc3_gpu.sbatch python experiments/novelty/check_bitexact.py --weights $W --data $D --qcache build/q_extC.pkl --out $O/bitexact.json)
b4=$($S -J n1-bitexact4 scripts/hpc3_gpu.sbatch python experiments/novelty/check_bitexact.py --weights $W --data $D --wbits 4 --n 8 --rounds 4 --qcache build/q_extC_w4.pkl --out $O/bitexact_int4.json)
# 2. GAR-comparison traces (y, sym, sym+y; 17 draws; 3 seeds)
for s in 0 1 2; do for src in y sym sym+y; do n=$(echo $src | tr '+' 'p')
  $S --dependency=afterok:$b8 -J n1-$n-s$s scripts/hpc3_gpu.sbatch python experiments/novelty/run_traces.py --weights $W --data $D --qcache build/q_extC.pkl --seed $s --copies 17 --rounds 16 --source $src --out $O/traces_${n}_k17_seed$s.npz
done; done
# 3. int4 race traces
$S --dependency=afterok:$b4 -J n1-int4 scripts/hpc3_gpu.sbatch python experiments/novelty/run_traces.py --weights $W --data $D --qcache build/q_extC_w4.pkl --wbits 4 --seed 0 --copies 16 --rounds 16 --source sym --out $O/traces_int4_k16_seed0.npz
# N5: extA, 65 draws (R = 64), y and sym, seed 0
for src in y sym; do
  $S -J n5-$src scripts/hpc3_gpu.sbatch python experiments/novelty/run_traces.py --weights ~/trm/runs/extA/weights.npz --data $D --qcache build/q_extA.pkl --seed 0 --copies 65 --rounds 16 --source $src --out results/novelty/n5/traces_${src}_k65_seed0.npz
done
sleep 5; squeue -u $USER -o "%i %j %T %R"
