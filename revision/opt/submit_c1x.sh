#!/bin/bash
# Campaign 1x: L=10, layers 4-6, both sectors to 30 seeds at every p (Campaign 1 has 15 = base keys 0-2).
#   fixed sector (toricopenpqv3):  +15 seeds at all 29 p of the 'fine' grid
#   mixed sector (toricopenpquv3): +15 seeds at the 19 p outside 0.040-0.085 (that window already has 50, Campaign 1w)
# Same settings as Campaign 1 seed sets s1/s2: dropout 0.4, dh 24, batch 128, AdaBelief 5e-5, 400k steps, final
# checkpoint only. New base keys 30-32 (distinct from 0-2, 10-17, 20-29), 5 seeds per job as in Campaign 1.
# Each training job is followed by its 100k-sample evaluation at step 400000 (afterok dependency).
# Measured hours per 100 models: l4 6.7, l5 8.2, l6 9.7  ->  ~177 GPU-hours in all, longest job ~14 h.
# Run on the login node:  bash -lc 'bash ~/nqsWeight/opt/submit_c1x.sh'
set -e
module load slurm
cd ~/nqsWeight/opt
R=/mnt/beegfs/tkumar/runs
mkdir -p $R/c1x $R/eval100k/c1x ~/nqsWeight/opt/c1x_eval
OUTSIDE=0.000,0.010,0.020,0.030,0.035,0.090,0.095,0.100,0.105,0.110,0.115,0.120,0.130,0.140,0.150,0.160,0.170,0.180,0.190
for l in 6 5 4; do
  for k in 30 31 32; do
    for sec in pqv3 pquv3; do
      if [ $sec = pqv3 ]; then PS=fine; else PS=$OUTSIDE; fi
      run=${sec}_L10_l${l}_k${k}; out=$R/c1x/$run
      jid=$(sbatch --parsable -p h200q,h200longq --job-name=c1x_$run run.sbatch \
            --out $out --ds toricopen$sec --L 10 --layers $l --dropout 0.4 --ps $PS \
            --seeds 5 --base-key $k --ckpt-steps final)
      lst=~/nqsWeight/opt/c1x_eval/$run.txt
      echo "$out 400000 $R/eval100k/c1x/$run/kl_step400000.json" > $lst
      eid=$(sbatch --parsable -p h200q,h200longq --dependency=afterok:$jid --job-name=e100k_c1x_$run eval100k.sbatch $lst)
      echo "$run  train $jid  eval $eid"
    done
  done
done
