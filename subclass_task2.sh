#!/usr/bin/env bash
set -eo pipefail

# Number

#super_class 19  forget_nums_class 1
#no_aug
mkdir -p "./results-cifar20/unlearn/Number/subclass-same/resnet18-cifar20-20-aug_0-fnc_1/RL"
python -u main_forget.py --task unlearn --forget_task Number --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 --super_class 19 \
--unlearn_scenario subclass --forget_nums_class 1 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 --no-aug \
| tee -a ./results-cifar20/unlearn/Number/subclass-same/resnet18-cifar20-20-aug_0-fnc_1/RL/log.txt

#aug
mkdir -p "./results-cifar20/unlearn/Number/subclass-same/resnet18-cifar20-20-aug_1-fnc_1/RL"
python -u main_forget.py --task unlearn --forget_task Number --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 --super_class 19 \
--unlearn_scenario subclass --forget_nums_class 1 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar20/unlearn/Number/subclass-same/resnet18-cifar20-20-aug_1-fnc_1/RL/log.txt

#super_class -1
#forget_nums_class 1
#no_aug
mkdir -p "./results-cifar20/unlearn/Number/subclass-different/resnet18-cifar20-20-aug_0-fnc_1/RL"
python -u main_forget.py --task unlearn --forget_task Number --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 --super_class -1 \
--unlearn_scenario subclass --forget_nums_class 1 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 --no-aug \
| tee -a ./results-cifar20/unlearn/Number/subclass-different/resnet18-cifar20-20-aug_0-fnc_1/RL/log.txt

#aug
mkdir -p "./results-cifar20/unlearn/Number/subclass-different/resnet18-cifar20-20-aug_1-fnc_1/RL"
python -u main_forget.py --task unlearn --forget_task Number --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 --super_class -1 \
--unlearn_scenario subclass --forget_nums_class 1 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar20/unlearn/Number/subclass-different/resnet18-cifar20-20-aug_1-fnc_1/RL/log.txt

#super_class -2
#forget_nums_class 1
#no_aug
mkdir -p "./results-cifar20/unlearn/Number/subclass-random/resnet18-cifar20-20-aug_0-fnc_1/RL"
python -u main_forget.py --task unlearn --forget_task Number --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 --super_class -2 \
--unlearn_scenario subclass --forget_nums_class 1 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 --no-aug \
| tee -a ./results-cifar20/unlearn/Number/subclass-random/resnet18-cifar20-20-aug_0-fnc_1/RL/log.txt

#aug
mkdir -p "./results-cifar20/unlearn/Number/subclass-random/resnet18-cifar20-20-aug_1-fnc_1/RL"
python -u main_forget.py --task unlearn --forget_task Number --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 --super_class -2 \
--unlearn_scenario subclass --forget_nums_class 1 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar20/unlearn/Number/subclass-random/resnet18-cifar20-20-aug_1-fnc_1/RL/log.txt
