#!/usr/bin/env bash
set -eo pipefail

#Maturity

# Maturity 161

mkdir -p "./results-cifar20/unlearn/Maturity/subclass/resnet18-cifar20-20-aug_0-Mat_161/boundary_expanding"
python -u main_forget.py --task unlearn --gpu "${gpu:-0}" --save_dir ./results-cifar20 --arch resnet18 \
--model_path ./results-cifar20/train/resnet18-cifar20-20/epoch_161_training_process.pt \
--forget_task Maturity --dataset cifar20 --num_classes 20 --forget_class 69 --no-aug \
--unlearn_scenario subclass --unlearn_alg boundary_expanding --unlearn_epochs 30 --unlearn_lr 1e-05 \
| tee -a ./results-cifar20/unlearn/Maturity/subclass/resnet18-cifar20-20-aug_0-Mat_161/boundary_expanding/log.txt

mkdir -p "./results-cifar20/unlearn/Maturity/subclass/resnet18-cifar20-20-aug_0-Mat_161/RL"
python -u main_forget.py --task unlearn --gpu "${gpu:-0}" --save_dir ./results-cifar20 --arch resnet18 \
--model_path ./results-cifar20/train/resnet18-cifar20-20/epoch_161_training_process.pt \
--forget_task Maturity --dataset cifar20 --num_classes 20 --forget_class 69 --no-aug \
--unlearn_scenario subclass --unlearn_alg RL --unlearn_epochs 30 --unlearn_lr 0.0001 \
| tee -a ./results-cifar20/unlearn/Maturity/subclass/resnet18-cifar20-20-aug_0-Mat_161/RL/log.txt

mkdir -p "./results-cifar20/unlearn/Maturity/subclass/resnet18-cifar20-20-aug_0-Mat_161/GA"
python -u main_forget.py --task unlearn --gpu "${gpu:-0}" --save_dir ./results-cifar20 --arch resnet18 \
--model_path ./results-cifar20/train/resnet18-cifar20-20/epoch_161_training_process.pt \
--forget_task Maturity --dataset cifar20 --num_classes 20 --forget_class 69 --no-aug \
--unlearn_scenario subclass --unlearn_alg GA --unlearn_epochs 30 --unlearn_lr 0.0001 \
| tee -a ./results-cifar20/unlearn/Maturity/subclass/resnet18-cifar20-20-aug_0-Mat_161/GA/log.txt

mkdir -p "./results-cifar20/unlearn/Maturity/subclass/resnet18-cifar20-20-aug_0-Mat_182/wfisher"
python -u main_forget.py --task unlearn --gpu "${gpu:-0}" --save_dir ./results-cifar20 --arch resnet18 \
--forget_task Maturity --dataset cifar20 --num_classes 20 --forget_class 69 --no-aug \
--unlearn_scenario subclass --unlearn_alg wfisher --alpha 92 \
| tee -a ./results-cifar20/unlearn/Maturity/subclass/resnet18-cifar20-20-aug_0-Mat_182/wfisher/log.txt
