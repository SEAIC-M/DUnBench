#!/usr/bin/env bash
set -eo pipefail

#Scenarios

# cifar20  no aug
mkdir -p "./results-cifar20/unlearn/Scenarios/subclass/resnet18-cifar20-20-aug_0/RL"
python -u main_forget.py --task unlearn --gpu "${gpu:-0}" --save_dir ./results-cifar20 --arch resnet18 \
--dataset cifar20 --num_classes 20 --no-aug  --forget_task Scenarios --forget_class 69 \
--unlearn_scenario subclass --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar20/unlearn/Scenarios/subclass/resnet18-cifar20-20-aug_0/RL/log.txt

#cifar20 aug
mkdir -p "./results-cifar20/unlearn/Scenarios/subclass/resnet18-cifar20-20-aug_1/RL"
python -u main_forget.py --task unlearn --gpu "${gpu:-0}" --save_dir ./results-cifar20 --arch resnet18 \
--dataset cifar20 --num_classes 20 --forget_task Scenarios --forget_class 69 \
--unlearn_scenario subclass --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar20/unlearn/Scenarios/subclass/resnet18-cifar20-20-aug_1/RL/log.txt
