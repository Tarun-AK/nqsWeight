#!/bin/bash
# Campaign 1w, round 2: L=10, mixed sector, p = 0.040..0.085. 20 more seeds per depth (layers 3-7), taking every
# depth to 50 seeds in that window (round 1, submit_c1w.sh, brought each to 30). Same settings as round 1: dropout 0.4,
# dh 24, batch 128, AdaBelief 5e-5, 400k steps, final checkpoint only. New base keys 20-29 (distinct from 0-2, 10-17),
# two jobs of 10 seeds per depth. Each training job is followed by its 100k-sample evaluation (afterok dependency).
# Run on the login node:  bash -lc 'bash ~/nqsWeight/opt/submit_c1w2.sh'
set -e
module load slurm
cd ~/nqsWeight/opt
R=/mnt/beegfs/tkumar/runs
mkdir -p $R/c1w $R/eval100k/c1w ~/nqsWeight/opt/c1w_eval
PS=0.040,0.045,0.050,0.055,0.060,0.065,0.070,0.075,0.080,0.085
# layers seeds base_key   (measured hours per 100 models: l3 5.2, l4 6.7, l5 8.2, l6 9.7, l7 11.3)
while read l s k; do
  run=pquv3_L10_l${l}_k${k}; out=$R/c1w/$run
  jid=$(sbatch --parsable -p h200q,h200longq --job-name=c1w_$run run.sbatch \
        --out $out --ds toricopenpquv3 --L 10 --layers $l --dropout 0.4 --ps $PS \
        --seeds $s --base-key $k --ckpt-steps final)
  lst=~/nqsWeight/opt/c1w_eval/$run.txt
  echo "$out 400000 $R/eval100k/c1w/$run/kl_step400000.json" > $lst
  eid=$(sbatch --parsable -p h200q,h200longq --dependency=afterok:$jid --job-name=e100k_c1w_$run eval100k.sbatch $lst)
  echo "$run  train $jid  eval $eid"
done <<'END'
7 10 20
7 10 21
6 10 22
6 10 23
5 10 24
5 10 25
4 10 26
4 10 27
3 10 28
3 10 29
END
