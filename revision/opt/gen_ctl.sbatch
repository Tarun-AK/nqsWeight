#!/bin/bash
#SBATCH --partition=defq
#SBATCH --job-name=gen-ctl
#SBATCH --cpus-per-task=3
#SBATCH --time=01:00:00
#SBATCH --output=/mnt/beegfs/tkumar/runs/slurm/%x-%j.out
# Fixed-sector (PQV3) L=6 samples at the three missing 0.005-grid points p = 0.005, 0.015, 0.025, for the transfer chain.
# 100k each; train seed 11, test seed 12 (unused so far). Test-set probabilities are computed in the chain job.
set -e
R=/mnt/beegfs/tkumar/nqsWeight
for sp in traindata testdata; do for q in 005 015 025; do
  f=$R/$sp/toricopenpqv3/d=2/measurements_L=6_p=0.$q.csv; [ -e $f ] && { echo "REFUSING: $f exists"; exit 1; }
done; done
cd ~/nqsWeight/gen; export OMP_NUM_THREADS=3
./gen 6 6 2 100000 11 $R v 0.005 0.01 3 3 traindata
./gen 6 6 2 100000 12 $R v 0.005 0.01 3 3 testdata
for sp in traindata testdata; do for q in 005 015 025; do
  n=$(wc -l < $R/$sp/toricopenpqv3/d=2/measurements_L=6_p=0.$q.csv); [ $n -eq 100000 ] || { echo "BAD $sp $q: $n"; exit 1; }
done; done
echo "gen-ctl OK"
