#!/usr/bin/env bash
# 官方 MiniZero（改特徵）訓練＋dev 選 checkpoint＋打分（ACT-27d2894368614a80）。用法：bash mzo_train.sh A|B
H=$1; SE=/root/sebuild/se; TD=/mnt/aicup/mzo/train_$H; S=/mnt/aicup/repo/exp/t2/analysis/mzse_20261120/score_mzo.py
source /mnt/aicup/env.sh >/dev/null 2>&1; export PYTHONPATH=$SE OMP_NUM_THREADS=4; cd $SE
mkdir -p $TD/model; cp $SE/cfg/r2_go_$H.cfg $TD/
{ [ -f $TD/model/weight_iter_0.pkl ] || python strength/trainer/train.py go $TD "" $TD/r2_go_$H.cfg > $TD/init.log 2>&1; } && \
python strength/trainer/train.py go $TD weight_iter_0.pkl $TD/r2_go_$H.cfg > $TD/op.log 2>&1 && \
python $S devsel --half $H --dir $TD > $TD/devsel.log 2>&1 && python $S score --half $H --dir $TD > $TD/score.log 2>&1 && touch /mnt/aicup/mzse/done_mzo_$H || touch /mnt/aicup/mzse/fail_mzo_$H
