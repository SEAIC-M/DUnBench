#!/usr/bin/env bash
set -eo pipefail

: "${unlearn:?Set unlearn to the method name}" "${unlearn_epochs:?Set unlearn_epochs}" "${unlearn_lr:?Set unlearn_lr}"

mkdir -p "./results-cifar20/unlearn/Times_once/class/resnet18-cifar20-20-aug_0-rt_5/${unlearn}"
python -u main_forget.py --task unlearn --gpu "${gpu:-0}" --forget_task Times_once --model_path "./results-cifar20/train/resnet18-cifar20-20/model_SA_best.pth.tar" \
--arch resnet18 --dataset cifar20 --num_classes 20 --require_times 5 --save_dir ./results-cifar20 \
--unlearn_scenario class --unlearn_alg ${unlearn} --unlearn_epochs ${unlearn_epochs} --unlearn_lr ${unlearn_lr} --no-aug\
| tee ./results-cifar20/unlearn/Times_once/class/resnet18-cifar20-20-aug_0-rt_5/${unlearn}/log.txt

for num in $(seq 1 +1 5); do
  model_path="./results-cifar20/train/resnet18-cifar20-20/model_SA_best.pth.tar"
  if [ "$num" -gt 1 ]; then
    model_path="./results-cifar20/unlearn/Times_batch/class/resnet18-cifar20-20-aug_0/${unlearn}/${unlearn}checkpoint.pth.tar"
  fi
  mkdir -p "./results-cifar20/unlearn/Times_batch/class/resnet18-cifar20-20-aug_0/${unlearn}"
  python -u ./main_forget.py --task unlearn --gpu "${gpu:-0}" --dataset cifar20 --num_classes 20 \
  --forget_task "Times_batch" --no-aug --require_times $num \
  --save_dir ./results-cifar20 --arch resnet18 --model_path $model_path \
  --unlearn_scenario class --unlearn_alg ${unlearn} --unlearn_epochs ${unlearn_epochs} --unlearn_lr ${unlearn_lr} \
 | tee -a ./results-cifar20/unlearn/Times_batch/class/resnet18-cifar20-20-aug_0/${unlearn}/log.txt
done
