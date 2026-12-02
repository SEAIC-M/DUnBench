"""
    setup model and datasets
"""

import shutil
import time
from collections import OrderedDict
from dataset import *
from dataset import TinyImageNet
from models import *
from torchvision import transforms
import re
import random
import os
from torch.utils.data import ConcatDataset
import torch.nn as nn

__all__ = [
    "setup_model_dataset",
    "AverageMeter",
    "warmup_lr",
    "save_checkpoint",
    "setup_seed",
    "accuracy",
    "get_epoch_decreasing_lr",
    "set_save_dir",
    "get_x_y_from_data_dict"
]


def set_save_dir(args):
    # tail is the suffix of the save file name
    # Scenarios Number, Times_batch, and Times_once need to distinguish files based on data volume;
    # Maturity needs to distinguish files based on model maturity
    tail = ""
    if args.forget_task == "Scenarios" :
        if args.unlearn_scenario != "random":
            tail = ""
        else :
            tail = ("-fn_" + str(args.forget_nums) if args.forget_nums is not None else "-fp_" + str(args.forget_perc))
    elif args.forget_task == "Number":
        if args.unlearn_scenario != "random":
            tail = "-fnc_" + str(args.forget_nums_class) if args.forget_nums_class is not None else ""
        else:
            tail = "-fp_" + str(args.forget_perc) if args.forget_perc is not None else ("-fn_" + str(args.forget_nums))
    elif args.forget_task == "Maturity":
        match = re.search(r'epoch_(\d+)_training_process', args.model_path)
        number = 182
        if match:
            number = match.group(1)
        tail = "-Mat_" + str(number)
    elif args.forget_task == "Times_batch":
        if args.unlearn_scenario != "random":
            tail = ""
        else :
            tail = ("" if args.forget_perc is None else "-fp_" + str(args.forget_perc / args.require_times))
    elif args.forget_task == "Times_once":
        if args.unlearn_scenario != "random":
            tail = ("" if args.require_times is None else "-rt_" + str(args.require_times))
        else:
            tail = "-fp_" + str(args.forget_perc) if args.forget_perc is not None else ""


    args.save_dir = os.path.join(args.save_dir,
                                 "unlearn",
                                 "{forget_task}".format(forget_task=args.forget_task),
                                 "{unlearning_scenarios}{super_class}".format(
                                     unlearning_scenarios=args.unlearn_scenario,
                                     super_class="" if args.super_class is None
                                        else ("-same" if args.super_class > 0
                                        else ("-different" if args.super_class == -1 else "-random"))),
                                 "{net}-{dataset}-{classes}-aug_{aug}{tail}".format(net=args.arch,
                                                                                    dataset=args.dataset,
                                                                                    classes=args.num_classes,
                                                                                    aug=int(
                                                                                        not (args.no_aug)),
                                                                                    tail=tail),
                                 "{unlearning_method}".format(unlearning_method=args.unlearn_alg), )
    print(args.save_dir)




# Use regular expressions to calculate the number of epochs needed to run on the remaining data
def get_epoch_decreasing_lr(args):
    string = args.model_path
    # Use regular expressions to match numbers to extract the training end epoch from the file name  epoch_41_training_process.pt
    # If not found, it indicates it's not the third task
    match = re.search(r'epoch_(\d+)_training_process', string)
    number = 282
    if match:
        number = match.group(1)
    number = int(number)
    unlearn_epochs = 282 - number
    # 91-41,136-41  41
    unlearn_lr = 0.1
    # Modify the learning rate decay positions
    decreasing_lr = list(map(int, args.decreasing_lr.split(",")))
    for i in range(len(decreasing_lr)):
        if (decreasing_lr[i] - number) < 0:
            unlearn_lr = unlearn_lr * 0.1
            decreasing_lr[i] = 182
        else:
            decreasing_lr[i] = decreasing_lr[i] - number
    str1 = ""
    for i, v in enumerate(decreasing_lr):
        if i == 0:
            str1 = str1 + str(v)
        else:
            str1 = str1 + "," + str(v)
    decreasing_lr = str1
    # unlearn_lr = 0.03
    print("decreasing_lr: ", decreasing_lr)
    return unlearn_epochs, unlearn_lr, decreasing_lr


def warmup_lr(epoch, step, optimizer, one_epoch_step, args):
    overall_steps = args.warmup * one_epoch_step
    current_steps = epoch * one_epoch_step + step

    lr = args.lr * current_steps / overall_steps
    lr = min(lr, args.lr)

    for p in optimizer.param_groups:
        p["lr"] = lr


def save_checkpoint(state, is_SA_best, save_path, filename="checkpoint.pth.tar", unlearn=None):
    filepath = os.path.join(save_path, (filename if unlearn is None else str(unlearn) + filename))
    torch.save(state, filepath)
    if is_SA_best:
        shutil.copyfile(filepath, os.path.join(save_path, "model_SA_best.pth.tar"))


def load_checkpoint(device, save_path, filename="checkpoint.pth.tar"):
    filepath = os.path.join(save_path, filename)
    if os.path.exists(filepath):
        print("Load checkpoint from:{}".format(filepath))
        return torch.load(filepath, device)
    print("Checkpoint not found! path:{}".format(filepath))
    return None


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def dataset_convert_to_train(dataset):
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    dataset.transform = train_transform
    dataset.train = False


def dataset_convert_to_test(dataset, args=None):
    test_transform = transforms.Compose([transforms.ToTensor(), ])
    while hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    dataset.transform = test_transform
    dataset.train = False


def get_model(args):
    if args.dataset == "cifar10":
        classes = 10
        assert classes == args.num_classes

        normalization = NormalizeByChannelMeanStd(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])

    elif args.dataset == "cifar100":
        classes = 100
        assert classes == args.num_classes

        normalization = NormalizeByChannelMeanStd(mean=[0.5071, 0.4866, 0.4409], std=[0.2673, 0.2564, 0.2762])

    elif args.dataset == "cifar20":
        classes = 20
        assert classes == args.num_classes
        normalization = NormalizeByChannelMeanStd(mean=[0.5071, 0.4866, 0.4409], std=[0.2673, 0.2564, 0.2762])

    elif args.dataset == "TinyImagenet":
        classes = 200
        assert classes == args.num_classes
        normalization = NormalizeByChannelMeanStd(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    else:
        raise ValueError("Dataset not supprot yet !")
    if args.train_seed is None:
        args.train_seed = args.seed
    setup_seed(args.train_seed)
    model = model_dict[args.arch](num_classes=classes)
    model.normalize = normalization
    if args.task == "unlearn":
        unlearning_teacher = model_dict[args.arch](num_classes=classes)
        unlearning_teacher.normalize = normalization
        return model, unlearning_teacher
    return model


def get_dataloader(args):
    if args.dataset == "cifar10":
        if args.task == "unlearn":
            train_full_loader, val_loader, test_loader, retain_loader, forget_loader = cifar10_dataloaders(
                args)
        else:  # "train"
            train_full_loader, val_loader, test_loader = cifar10_dataloaders(args)

    elif args.dataset == "cifar100":
        if args.task == "unlearn":
            train_full_loader, val_loader, test_loader, retain_loader, forget_loader = cifar100_dataloaders(
                args)
        else:
            train_full_loader, val_loader, test_loader = cifar100_dataloaders(args)

    elif args.dataset == "cifar20":
        if args.task == "unlearn":
            train_full_loader, val_loader, test_loader, retain_loader, forget_loader  = cifar20_dataloaders(
                args)
        else:  # "train"
            train_full_loader, val_loader, test_loader = cifar20_dataloaders(args)
    elif args.dataset == "TinyImagenet":
        if args.task == "unlearn":
            train_full_loader, val_loader, test_loader, retain_train_indices, forget_train_indices = TinyImageNet(args).data_loaders()
            return train_full_loader, val_loader, test_loader, retain_train_indices, forget_train_indices
        else:  # "train"
            train_full_loader, val_loader, test_loader = TinyImageNet(args).data_loaders()
    
    if args.task == "unlearn":
        return train_full_loader, val_loader, test_loader, retain_loader, forget_loader
    else:  # "train"
        return train_full_loader, val_loader, test_loader


def setup_model_dataset(args):
    if args.task == "unlearn":
        model, unlearning_teacher = get_model(args)
        print(model)
        (train_full_loader, val_loader, test_loader, retain_loader, forget_loader) = get_dataloader(args)
        unlearn_data_loaders = OrderedDict(retain=retain_loader, forget=forget_loader, val=val_loader, test=test_loader)
        evaluate_data_loaders = unlearn_data_loaders
        unlearn_data_loaders_aug = None

        if args.forget_task == "Maturity":
            temp = args.no_aug
            args.no_aug = False
            # Get datasets with data augmentation
            (train_full_loader, val_loader, test_loader, retain_loader, forget_loader) = get_dataloader(args)
            unlearn_data_loaders_aug = OrderedDict(retain=retain_loader, forget=forget_loader, val=val_loader,
                                                   test=test_loader)
            args.no_aug = temp

        # Obtain the forget data for the current forget request
        if args.forget_task == "Times_batch":
            # Create evaluation datasets for Times_batch (complete)
            args.forget_task = "Times_once"
            (train_full_loader, val_loader, test_loader, retain_loader, forget_loader) = get_dataloader(args)
            evaluate_data_loaders = OrderedDict(retain=retain_loader, forget=forget_loader, val=val_loader,
                                                test=test_loader)
            args.forget_task = "Times_batch"
        return model,train_full_loader, unlearning_teacher, unlearn_data_loaders, unlearn_data_loaders_aug, evaluate_data_loaders
    else:  # train
        model = get_model(args)
        print(model)
        (train_full_loader, val_loader, test_loader) = get_dataloader(args)
        return model, train_full_loader, val_loader, test_loader


def setup_seed(seed):
    print("setup random seed = {}".format(seed))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


class NormalizeByChannelMeanStd(torch.nn.Module):
    def __init__(self, mean, std):
        super(NormalizeByChannelMeanStd, self).__init__()
        if not isinstance(mean, torch.Tensor):
            mean = torch.tensor(mean)
        if not isinstance(std, torch.Tensor):
            std = torch.tensor(std)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, tensor):
        return self.normalize_fn(tensor, self.mean, self.std)

    def extra_repr(self):
        return "mean={}, std={}".format(self.mean, self.std)

    def normalize_fn(self, tensor, mean, std):
        """Differentiable version of torchvision.functional.normalize"""
        # here we assume the color channel is in at dim=1
        mean = mean[None, :, None, None]
        std = std[None, :, None, None]
        return tensor.sub(mean).div(std)


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k"""
    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def run_commands(gpus, commands, call=False, dir="commands", shuffle=True, delay=0.5):
    if len(commands) == 0:
        return
    if os.path.exists(dir):
        shutil.rmtree(dir)
    if shuffle:
        random.shuffle(commands)
        random.shuffle(gpus)
    os.makedirs(dir, exist_ok=True)

    fout = open("stop_{}.sh".format(dir), "w")
    print("kill $(ps aux|grep 'bash " + dir + "'|awk '{print $2}')", file=fout)
    fout.close()

    n_gpu = len(gpus)
    for i, gpu in enumerate(gpus):
        i_commands = commands[i::n_gpu]
        if len(i_commands) == 0:
            continue
        prefix = "CUDA_VISIBLE_DEVICES={} ".format(gpu)

        sh_path = os.path.join(dir, "run{}.sh".format(i))
        fout = open(sh_path, "w")
        for com in i_commands:
            print(prefix + com, file=fout)
        fout.close()
        if call:
            os.system("bash {}&".format(sh_path))
            time.sleep(delay)


def get_x_y_from_data_dict(data, device):
    x, y = data.values()
    if isinstance(x, list):
        x, y = x[0].to(device), y[0].to(device)
    else:
        x, y = x.to(device), y.to(device)
    return x, y