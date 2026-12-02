#!/bin/bash
# Every run on the slides, at the step(s) the slides use (final step; the 4M run at its checkpoints nearest
# 126k / 400k / 1.26M / 4M; distillation and MSE also at the end of the MSE phase). -> eval_list.txt
R=/mnt/beegfs/tkumar/runs; E=$R/eval100k
add() { [ -f $R/$1/ckpt_step$2.pkl ] && echo "$R/$1 $2 $E/$1/kl_step$2.json" || echo "MISSING $1 $2" >&2; }
{
for s in c1 c1_s1 c1_s2; do for ds in pquv3 pqv3; do for L in 4 6 8 10; do for l in 4 5 6; do add $s/${ds}_L${L}_l$l 400000; done; done; done; done
for r in c1b/pquv3_L8_l4_4M c1b/pqv3_L8_l4_4M; do for t in 119814 385797 1242251 4000000; do add $r $t; done; done
for c in c2 c2_pqv3; do for r in batch32 batch64 batch256 batch512 n10000 n30000 n300000 n1000000; do add $c/$r 400000; done; done
for c in c4 c4_pqv3; do for r in adabelief sgd sgd_noise; do add $c/$r 400000; done; done
add c3/distill_L10_l4 200000; add c3/distill_L10_l4 400000
for r in nll jeffreys jeffreys_warm js_warm mse; do add closs/$r 400000; done; add closs/mse 200000
for p in 0.005 0.010 0.015 0.020 0.025 0.030 0.035 0.040; do add ctl/p$p 400000; done
} > eval_list.txt
wc -l < eval_list.txt
