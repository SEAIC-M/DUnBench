#!/usr/bin/env bash
set -eo pipefail

#Scenarios

# task1  cifar10  no aug

mkdir -p "./results-cifar10/unlearn/Scenarios/random/resnet18-cifar10-10-aug_0-fn_4500/RL"
python -u main_forget.py --task unlearn --forget_task Scenarios --gpu "${gpu:-0}" \
--save_dir ./results-cifar10 --arch resnet18 --dataset cifar10 --num_classes 10 --no-aug \
--unlearn_scenario random --forget_nums 4500 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar10/unlearn/Scenarios/random/resnet18-cifar10-10-aug_0-fn_4500/RL/log.txt

mkdir -p "./results-cifar10/unlearn/Scenarios/random/resnet18-cifar10-10-aug_0-fn_4500/blindspot"
python -u main_forget.py --task unlearn --forget_task Scenarios --gpu "${gpu:-0}" \
--save_dir ./results-cifar10 --arch resnet18 --dataset cifar10 --num_classes 10 --no-aug \
--unlearn_scenario random --forget_nums 4500 --unlearn_alg blindspot --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar10/unlearn/Scenarios/random/resnet18-cifar10-10-aug_0-fn_4500/blindspot/log.txt

# l1 test
mkdir -p "./results-cifar10/unlearn/Scenarios/random/resnet18-cifar10-10-aug_0-fn_4500/RL_l1"
python -u main_forget.py --task unlearn --forget_task Scenarios --gpu "${gpu:-0}" \
--save_dir ./results-cifar10 --arch resnet18 --dataset cifar10 --num_classes 10 --no-aug \
--unlearn_scenario random --forget_nums 4500 --unlearn_alg RL_l1 --unlearn_epochs 30 --unlearn_lr 0.003 --alpha 3e-4 \
| tee -a ./results-cifar10/unlearn/Scenarios/random/resnet18-cifar10-10-aug_0-fn_4500/RL_l1/log.txt

# task1 cifar10 aug

mkdir -p "./results-cifar10/unlearn/Scenarios/random/resnet18-cifar10-10-aug_1-fn_4500/RL"
python -u main_forget.py --task unlearn --forget_task Scenarios --gpu "${gpu:-0}" \
--save_dir ./results-cifar10 --arch resnet18 --dataset cifar10 --num_classes 10 \
--unlearn_scenario random --forget_nums 4500 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar10/unlearn/Scenarios/random/resnet18-cifar10-10-aug_1-fn_4500/RL/log.txt

#task1 cifar100 no aug

mkdir -p "./results-cifar100/unlearn/Scenarios/random/resnet18-cifar100-100-aug_0-fn_4500/RL"
python -u main_forget.py --task unlearn --forget_task Scenarios --gpu "${gpu:-0}" \
--save_dir ./results-cifar100 --arch resnet18 --dataset cifar100 --num_classes 100 --no-aug \
--unlearn_scenario random --forget_nums 4500 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar100/unlearn/Scenarios/random/resnet18-cifar100-100-aug_0-fn_4500/RL/log.txt

# task1 cifar100 aug

mkdir -p "./results-cifar100/unlearn/Scenarios/random/resnet18-cifar100-100-aug_1-fn_4500/RL"
python -u main_forget.py --task unlearn --forget_task Scenarios --gpu "${gpu:-0}" \
--save_dir ./results-cifar100 --arch resnet18 --dataset cifar100 --num_classes 100 \
--unlearn_scenario random --forget_nums 4500 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar100/unlearn/Scenarios/random/resnet18-cifar100-100-aug_1-fn_4500/RL/log.txt

# task1  cifar20  no aug

mkdir -p "./results-cifar20/unlearn/Scenarios/random/resnet18-cifar20-20-aug_0-fn_4500/RL"
python -u main_forget.py --task unlearn --forget_task Scenarios --gpu "${gpu:-0}" \
--save_dir ./results-cifar20 --arch resnet18 --dataset cifar20 --num_classes 20 --no-aug \
--unlearn_scenario random --forget_nums 4500 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar20/unlearn/Scenarios/random/resnet18-cifar20-20-aug_0-fn_4500/RL/log.txt

# task1 cifar20 aug

mkdir -p "./results-cifar20/unlearn/Scenarios/random/resnet18-cifar20-20-aug_1-fn_4500/RL"
python -u main_forget.py --task unlearn --forget_task Scenarios --gpu "${gpu:-0}" \
--save_dir ./results-cifar20 --arch resnet18 --dataset cifar20 --num_classes 20 \
--unlearn_scenario random --forget_nums 4500 --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.003 \
| tee -a ./results-cifar20/unlearn/Scenarios/random/resnet18-cifar20-20-aug_1-fn_4500/RL/log.txt
