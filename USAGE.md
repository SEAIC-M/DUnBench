# **DUnBench: A Data-centric Benchmark of Machine Unlearning**

****

This repository provides the source code for the paper **DUnBench: A Data-centric Benchmark of Machine Unlearning**. 



# **Requirements**

From the repository root, run `conda env create -f environment.yml`



# **Code Structure**

The source code is organized as follows:

`evaluation`: contains MIA evaluation code.

`utils.py`: contains the utility functions.

`main_forget.py`: contains the main executable code for unlearning.

`dataset.py`:contains data processing related functions

`models`: contains the model definitions.



# Train

`python -u main_train.py --task train --gpu ${gpu} --arch resnet18 --save_dir ${save_dir} --dataset ${dataset} --num_classes ${num_classes}`

# Unlearning

## Scenarios-random

### config

`data: --dataset --num_classes --no-aug --forget_task --forget_nums`

`model: --arch --save_dir`

`unlearn: --unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u main_forget.py --task unlearn --gpu ${gpu} --arch resnet18 --dataset ${dataset} --num_classes ${num_classes} --save_dir ${save_dir} --unlearn_scenario random --forget_nums ${forget_nums} --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr  ${unlearn_lr} --forget_task Scenarios --alpha ${alpha}`

## Scenarios-class

### config

`data: --dataset --num_classes --no-aug --forget_task --forget_class`

`model: --arch --save_dir`

`unlearn: --unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u main_forget.py --task unlearn --gpu ${gpu} --arch resnet18 --dataset ${dataset} --num_classes ${num_classes} --save_dir ${save_dir} --unlearn_scenario class --forget_class ${forget_class} --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr  ${unlearn_lr} --forget_task Scenarios --alpha ${alpha}`

## Scenarios-subclass

### config

`data: --dataset --num_classes --no-aug --forget_task --forget_class`

`model：--arch --save_dir`

`unlearn：--unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u main_forget.py --task unlearn --forget_task Scenarios --gpu ${gpu} --save_dir ${save_dir} --arch resnet18 --dataset ${dataset} --num_classes ${num_classes} --forget_class ${forget_class} --unlearn_scenario subclass --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr ${unlearn_lr} --alpha ${alpha}`



## Number-random

### config

`data: --dataset --num_classes --no-aug --forget_task --forget_perc/--forget_nums` 

`model: --arch --save_dir`

`unlearn: --unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u main_forget.py --task unlearn --gpu ${gpu} --arch resnet18 --dataset ${dataset} --num_classes ${num_classes} --save_dir ${save_dir} --forget_perc ${forget_perc} --unlearn_scenario random --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr  ${unlearn_lr} --forget_task Number --alpha ${alpha}`

## Number-class

### config

`data: --dataset --num_classes --no-aug --forget_task --forget_nums_class`

`model: --arch --save_dir`

`unlearn: --unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u main_forget.py --task unlearn --gpu ${gpu} --arch resnet18 --dataset ${dataset} --num_classes ${num_classes} --save_dir ${save_dir} --unlearn_scenario class --forget_nums_class ${forget_nums_class} --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr  ${unlearn_lr} --forget_task Number --alpha ${alpha}`

## Number-subclass

### config

`data: --dataset --num_classes --no-aug --super_class --forget_nums_class --forget_task`

`model：--arch --save_dir`

`unlearn：--unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u main_forget.py --task unlearn --forget_task Number --gpu ${gpu} --save_dir ${save_dir} --arch resnet18 --dataset ${dataset} --num_classes ${num_classes} --super_class ${super_class} --unlearn_scenario subclass --forget_nums_class ${forget_nums_class} --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr ${unlearn_lr} --alpha ${alpha}`



## Maturity-random

### config

`data: --dataset --num_classes --no-aug --forget_task --forget_nums`

`model: --arch --save_dir --model_path`

`unlearn: --unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u main_forget.py --task unlearn --gpu ${gpu} --arch resnet18 --model_path ${model_path} --dataset ${dataset} --num_classes ${num_classes} --save_dir ${save_dir} --unlearn_scenario random --forget_nums ${forget_nums} --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr  ${unlearn_lr} --forget_task Maturity --alpha ${alpha} `

## Maturity-class

### config

`data: --dataset --num_classes --no-aug --forget_task --forget_class`

`model: --arch --save_dir --model_path`

`unlearn: --unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u main_forget.py --task unlearn --gpu ${gpu} --arch resnet18 --model_path ${model_path} --dataset ${dataset} --num_classes ${num_classes} --save_dir ${save_dir} --unlearn_scenario class --forget_class ${forget_class} --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr  ${unlearn_lr} --forget_task Maturity --alpha ${alpha} `

## Maturity-subclass

### config

`data：--dataset --num_classes --no-aug --forget_class --forget_task`

`model：--arch --model_path`

`unlean：--unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u main_forget.py --task unlearn --forget_task Maturity --gpu ${gpu} --save_dir ${save_dir} --arch resnet18 --model_path ${model_path} --dataset ${dataset} --num_classes ${num_classes} --forget_class ${forget_class} --unlearn_scenario subclass --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr ${unlearn_lr} --alpha ${alpha}`



## Times-random

### config

`data: --dataset --num_classes --no-aug --forget_task --require_times --forget_perc`

`model: --arch --save_dir --model_path`

`unlearn: --unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u main_forget.py --task unlearn --gpu ${gpu} --arch resnet18 --model_path ${model_path} --dataset ${dataset} --num_classes ${num_classes} --save_dir ${save_dir} --unlearn_scenario random --forget_perc ${forget_perc} --require_times ${require_times} --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr  ${unlearn_lr} --forget_task Times_batch --alpha ${alpha} `

**or**

`bash Times_random.sh`

## Times-class

### config

`data: --dataset --num_classes --no-aug --forget_task --require_times`

`model: --arch --save_dir --model_path`

`unlearn: --unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u main_forget.py --task unlearn --gpu ${gpu} --arch resnet18 --model_path ${model_path} --dataset ${dataset} --num_classes ${num_classes} --save_dir ${save_dir} --unlearn_scenario class --forget_class ${forget_class} --require_times ${require_times} --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr  ${unlearn_lr} --forget_task Times_batch --alpha ${alpha} `

**or**

`unlearn=blindspot unlearn_epochs=4 unlearn_lr=0.003 bash Times_class.sh`

## Times-subclass

### config

`data：--dataset --num_classes --no-aug --require_times --forget_task --super_class`

`model：--arch --model_path --save_dir`

`unlearn：--unlearn_scenario --unlearn_alg --unlearn_epochs --unlearn_lr --alpha`

### run

`python -u ./main_forget.py --task unlearn --forget_task "Times_batch" --gpu ${gpu} --save_dir ${save_dir} --arch resnet18 --model_path ${model_path} --dataset ${dataset} --num_classes ${num_classes} --require_times ${require_times} --super_class ${super_class} --unlearn_scenario subclass --unlearn_alg ${unlearn_alg} --unlearn_epochs ${unlearn_epochs} --unlearn_lr ${unlearn_lr} --alpha ${alpha}`

**or**

`bash Times_subclass.sh`