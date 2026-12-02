#!/usr/bin/env bash
set -eo pipefail

#Times-batch
# Data: --dataset --num_classes --no-aug --require_times --forget_task --forget_perc
# Model: --arch --model_path --save_dir
# Unlearning: --unlearn_scenario --unlearn --unlearn_epochs --unlearn_lr

forget_perc_values=(0.02 0.04 0.06 0.08 0.1)  # Store different forget_perc values corresponding to num

for num in $(seq 1 +1 5); do
  model_path="./results-cifar20/train/resnet18-cifar20-20/model_SA_best.pth.tar"
  if ((num > 1)); then
    model_path="./results-cifar20/unlearn/Times_batch/random/resnet18-cifar20-20-aug_0-fp_0.02/blindspot/blindspotcheckpoint.pth.tar"
  fi
  forget_perc=${forget_perc_values[num - 1]}  # Select corresponding forget_perc value based on num
  mkdir -p "./results-cifar20/unlearn/Times_batch/random/resnet18-cifar20-20-aug_0-fp_0.02/blindspot"
  python -u main_forget.py --task unlearn --forget_task Times_batch --model_path "$model_path" --gpu "${gpu:-0}" \
  --arch resnet18 --dataset cifar20 --num_classes 20 --require_times "$num" --save_dir ./results-cifar20 \
  --unlearn_scenario random --forget_perc "$forget_perc" --unlearn_alg blindspot --unlearn_epochs 4 --unlearn_lr 0.003 --no-aug\
  | tee -a ./results-cifar20/unlearn/Times_batch/random/resnet18-cifar20-20-aug_0-fp_0.02/blindspot/log.txt
done

#Times-once
# Data: --dataset --num_classes --no-aug --require_times --forget_task --forget_perc
# Model: --arch --save_dir
# Unlearning: --unlearn_scenario --unlearn --unlearn_epochs --unlearn_lr

# Unlearning once
mkdir -p "./results-cifar20/unlearn/Times_once/random/resnet18-cifar20-20-aug_0-fp_0.1/blindspot"
python -u main_forget.py --task unlearn --forget_task Times_once --require_times 1 --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 \
--unlearn_scenario random --forget_perc 0.1 --unlearn_alg blindspot --unlearn_epochs 4 --unlearn_lr 0.003 --no-aug\
| tee -a ./results-cifar20/unlearn/Times_once/random/resnet18-cifar20-20-aug_0-fp_0.1/blindspot/log.txt
