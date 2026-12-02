#!/bin/bash
# Campaign 1w: L=10, mixed sector (toricopenpquv3), extra seeds in the KL-peak window p = 0.040..0.085 so that every
# depth 3..7 has 30 seeds there. Layers 4-6 already have 15 (c1, c1_s1, c1_s2 at base keys 0-2), so they get 15 more;
# layers 3 and 7 get 30. Same settings as Campaign 1 seed sets s1/s2: dropout 0.4, dh 24, batch 128, AdaBelief 5e-5,
# 400k steps, final checkpoint only. New base keys 10-17 (distinct from 0-2).
# Each training job is followed by its 100k-sample evaluation at step 400000 (afterok dependency).
# Run on the login node:  bash -lc 'bash ~/nqsWeight/opt/submit_c1w.sh'
set -e
module load slurm
cd ~/nqsWeight/opt
R=/mnt/beegfs/tkumar/runs
mkdir -p $R/c1w $R/eval100k/c1w ~/nqsWeight/opt/c1w_eval
PS=0.040,0.045,0.050,0.055,0.060,0.065,0.070,0.075,0.080,0.085
# layers seeds base_key   (estimated hours: l3 8.0, l4 10.2, l5 12.4, l6 14.6, l7 x10 seeds 11.3)
while read l s k; do
  run=pquv3_L10_l${l}_k${k}; out=$R/c1w/$run
  jid=$(sbatch --parsable -p h200q,h200longq --job-name=c1w_$run run.sbatch \
        --out $out --ds toricopenpquv3 --L 10 --layers $l --dropout 0.4 --ps $PS \
        --seeds $s --base-key $k --ckpt-steps final)
  lst=~/nqsWeight/opt/c1w_eval/$run.txt
  echo "$out 400000 $R/eval100k/c1w/$run/kl_step400000.json" > $lst
  eid=$(sbatch --parsable -p h200q,h200longq --dependency=afterok:$jid --job-name=e100k_c1w_$run eval100k.sbatch $lst)
  echo "$run  train $jid  eval $eid"
done <<'EOF'
3 15 10
3 15 11
4 15 12
5 15 13
6 15 14
7 10 15
7 10 16
7 10 17
EOF
