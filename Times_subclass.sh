#!/usr/bin/env bash
set -eo pipefail

#Times-batch

for num in $(seq 1 +1 5); do
  model_path="./results-cifar20/train/resnet18-cifar20-20/model_SA_best.pth.tar"
  if [ "$num" -gt 1 ]; then
    model_path="./results-cifar20/unlearn/Times_batch/subclass-random/resnet18-cifar20-20-aug_0/blindspot/blindspotcheckpoint.pth.tar"
  fi
  mkdir -p "./results-cifar20/unlearn/Times_batch/subclass-random/resnet18-cifar20-20-aug_0/blindspot"
  python -u ./main_forget.py --task unlearn --gpu "${gpu:-0}" --dataset cifar20 --num_classes 20 \
  --forget_task "Times_batch" --no-aug --require_times $num --super_class -2 \
  --save_dir ./results-cifar20 --arch resnet18 --model_path $model_path \
  --unlearn_scenario subclass --unlearn_alg blindspot --unlearn_epochs 26 --unlearn_lr 0.0001 \
 | tee -a ./results-cifar20/unlearn/Times_batch/subclass-random/resnet18-cifar20-20-aug_0/blindspot/log.txt
done

#Times-once

mkdir -p "./results-cifar20/unlearn/Times_once/subclass-random/resnet18-cifar20-20-aug_0-rt_5/blindspot"
python -u ./main_forget.py --task unlearn --gpu "${gpu:-0}" --save_dir ./results-cifar20 --arch resnet18 \
--forget_task "Times_once" --no-aug --require_times 5 --super_class -2 \
 --dataset cifar20 --num_classes 20 \
--unlearn_scenario subclass --unlearn_alg blindspot --unlearn_epochs 26 --unlearn_lr 0.0001 \
| tee -a ./results-cifar20/unlearn/Times_once/subclass-random/resnet18-cifar20-20-aug_0-rt_5/blindspot/log.txt
