#!/usr/bin/env bash
set -eo pipefail

#Maturity

#train_withretain   CR
 mkdir -p "./results-cifar20/unlearn/Maturity/random/resnet18-cifar20-20-aug_0-Mat_161/CR"
 python -u main_forget.py --task unlearn --forget_task Maturity --gpu "${gpu:-0}" --model_path ./results-cifar20/train/resnet18-cifar20-20/epoch_161_training_process.pt \
 --save_dir ./results-cifar20 --arch resnet18 --dataset cifar20 --num_classes 20 --no-aug \
 --unlearn_scenario random --unlearn_alg CR --forget_nums 4500 \
 | tee -a ./results-cifar20/unlearn/Maturity/random/resnet18-cifar20-20-aug_0-Mat_161/CR/log.txt

#RL 121Mar
mkdir -p "./results-cifar20/unlearn/Maturity/random/resnet18-cifar20-20-aug_0-Mat_121/RL"
python -u main_forget.py --task unlearn --forget_task Maturity --gpu "${gpu:-0}" --model_path ./results-cifar20/train/resnet18-cifar20-20/epoch_121_training_process.pt \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 \
--unlearn_scenario random --forget_nums 4500 --unlearn_alg RL --unlearn_epochs 5 --unlearn_lr 0.003 --no-aug \
| tee -a ./results-cifar20/unlearn/Maturity/random/resnet18-cifar20-20-aug_0-Mat_121/RL/log.txt

#retrain
mkdir -p "./results-cifar20/unlearn/Maturity/random/resnet18-cifar20-20-aug_0-Mat_182/retrain"
python -u main_forget.py --task unlearn --forget_task Maturity --gpu "${gpu:-0}" \
--arch resnet18 --dataset cifar20 --num_classes 20 --save_dir ./results-cifar20 \
--unlearn_scenario random --forget_nums 4500 --unlearn_alg retrain --unlearn_epochs 182 --unlearn_lr 0.1 --no-aug \
| tee -a ./results-cifar20/unlearn/Maturity/random/resnet18-cifar20-20-aug_0-Mat_182/retrain/log.txt
