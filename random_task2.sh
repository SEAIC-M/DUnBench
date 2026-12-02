#!/usr/bin/env bash
set -eo pipefail

# Number

mkdir -p "./results-cifar20/unlearn/Number/random/resnet18-cifar20-20-aug_0-fp_0.05/RL"
python -u main_forget.py --task unlearn --forget_task Number --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 \
--unlearn_scenario random --forget_perc 0.05 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 --no-aug \
| tee -a ./results-cifar20/unlearn/Number/random/resnet18-cifar20-20-aug_0-fp_0.05/RL/log.txt

#aug
mkdir -p "./results-cifar20/unlearn/Number/random/resnet18-cifar20-20-aug_1-fp_0.05/RL"
python -u main_forget.py --task unlearn --forget_task Number --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 \
--unlearn_scenario random --forget_perc 0.05 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar20/unlearn/Number/random/resnet18-cifar20-20-aug_1-fp_0.05/RL/log.txt

#forget_perc  100
#no_aug
mkdir -p "./results-cifar20/unlearn/Number/random/resnet18-cifar20-20-aug_0-fn_100/RL"
python -u main_forget.py --task unlearn --forget_task Number --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 \
--unlearn_scenario random --forget_nums 100 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 --no-aug \
| tee -a ./results-cifar20/unlearn/Number/random/resnet18-cifar20-20-aug_0-fn_100/RL/log.txt

#aug
mkdir -p "./results-cifar20/unlearn/Number/random/resnet18-cifar20-20-aug_1-fn_100/RL"
python -u main_forget.py --task unlearn --forget_task Number --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 \
--unlearn_scenario random --forget_nums 100 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar20/unlearn/Number/random/resnet18-cifar20-20-aug_1-fn_100/RL/log.txt
