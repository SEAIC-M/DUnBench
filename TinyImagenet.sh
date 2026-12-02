#!/usr/bin/env bash
set -eo pipefail

for alpha in $(seq -f "%.1f" 230 -30 0); do
    mkdir -p "./results-TinyImagenet/unlearn/Scenarios/class/resnet18-TinyImagenet-200-aug_1/ssd"
    python -u main_forget.py \
        --task unlearn \
        --forget_task Scenarios \
        --gpu "${gpu:-0}" \
        --save_dir ./results-TinyImagenet \
        --arch resnet18 \
        --dataset TinyImagenet \
        --data_dir ./data/tiny-imagenet-200 \
        --num_classes 200 \
        --unlearn_scenario class \
        --forget_class 8 \
        --unlearn_alg ssd \
        --alpha $alpha \
    | tee -a ./results-TinyImagenet/unlearn/Scenarios/class/resnet18-TinyImagenet-200-aug_1/ssd/log.txt
done
