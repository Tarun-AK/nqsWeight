#!/bin/bash
# Campaign 5 (review point 4): per-parameter signal-to-noise with which training gradients separate the fixed logical
# sector from the mixed one, along AdaBelief trajectories (Campaign 1, layers 4, plus layers 6 at L=6 where some
# seeds learn the sector at p=0), from their saved checkpoints: no new training. The job may run on h200q or
# h200longq, whichever frees first.
set -e; module load slurm; cd ~/nqsWeight/opt
R=/mnt/beegfs/tkumar/runs; M=$R/MANIFEST.tsv; Q="-p h200q,h200longq"
rec() { printf "%s\t%s\t%s\t%s\t%s\n" "$1" "$2" "$3" "$4" "$(date +%F\ %T)" >> $M; echo "$1 $2"; }
# AdaBelief trajectories (exist): mixed (the proof's reference trajectory) and fixed partners
A=()
for L in 4 6 8 10; do for s in pquv3:mixed pqv3:fixed; do A+=("$R/c1/${s%%:*}_L${L}_l4:adab_L${L}_l4_${s##*:}"); done; done
A+=("$R/c1/pquv3_L6_l6:adab_L6_l6_mixed" "$R/c1/pqv3_L6_l6:adab_L6_l6_fixed")
j=$(sbatch --parsable $Q --job-name=c5_lsq_adab c5_lsq.sbatch "${A[@]}"); rec $j c5_lsq_adab $R/c5/lsq "${A[*]}"
