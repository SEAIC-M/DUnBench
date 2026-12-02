import sys
import time

import torch
import utils
from itertools import cycle
from .impl import iterative_unlearn

sys.path.append(".")
from utils import get_x_y_from_data_dict


def l1_regularization(model):
    params_vec = []
    for param in model.parameters():
        params_vec.append(param.view(-1))
    return torch.linalg.norm(torch.cat(params_vec), ord=1)


def GA_iter(data_loaders, model, criterion, optimizer, epoch, args, model_path=None, with_l1=False):
    train_loader = data_loaders["forget"]
    print(len(train_loader))
    losses = utils.AverageMeter()
    top1 = utils.AverageMeter()

    # switch to train mode
    model.train()

    start = time.time()
    if args.imagenet_arch:
        device = (
            torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )
        for i, data in enumerate(train_loader):
            image, target = get_x_y_from_data_dict(data, device)
            if epoch < args.warmup:
                utils.warmup_lr(
                    epoch, i + 1, optimizer, one_epoch_step=len(train_loader), args=args
                )

            # compute output
            output_clean = model(image)

            loss = -criterion(output_clean, target)
            optimizer.zero_grad()
            loss.backward()

            if model_path:
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        param.grad *= model_path[name]
                        # print(model_path[name])

            optimizer.step()

            output = output_clean.float()
            loss = loss.float()
            # measure accuracy and record loss
            prec1 = utils.accuracy(output.data, target)[0]

            losses.update(loss.item(), image.size(0))
            top1.update(prec1.item(), image.size(0))

            if (i + 1) % args.print_freq == 0:
                end = time.time()
                print(
                    "Epoch: [{0}][{1}/{2}]\t"
                    "Loss {loss.val:.4f} ({loss.avg:.4f})\t"
                    "Accuracy {top1.val:.3f} ({top1.avg:.3f})\t"
                    "Time {3:.2f}".format(
                        epoch, i, len(train_loader), end - start, loss=losses, top1=top1
                    )
                )
                start = time.time()
    else:
        for i, (image, target) in enumerate(train_loader):
            if epoch < args.warmup:
                utils.warmup_lr(epoch, i + 1, optimizer, one_epoch_step=len(train_loader), args=args)

            image = image.cuda()
            target = target.cuda()

            # compute output
            output_clean = model(image)
            loss = -criterion(output_clean, target)
            if with_l1:
                if epoch < args.unlearn_epochs - args.no_l1_epochs:
                    current_alpha = args.alpha * (1 - epoch / (args.unlearn_epochs - args.no_l1_epochs))
                else:
                    current_alpha = 0
                loss += current_alpha * l1_regularization(model)

            optimizer.zero_grad()
            loss.backward()

            if model_path:
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        param.grad *= model_path[name]

            optimizer.step()

            output = output_clean.float()
            loss = loss.float()
            # measure accuracy and record loss
            prec1 = utils.accuracy(output.data, target)[0]

            losses.update(loss.item(), image.size(0))
            top1.update(prec1.item(), image.size(0))

            if (i + 1) % args.print_freq == 0:
                end = time.time()
                print(
                    "Epoch: [{0}][{1}/{2}]\t"
                    "Loss {loss.val:.4f} ({loss.avg:.4f})\t"
                    "Accuracy {top1.val:.3f} ({top1.avg:.3f})\t"
                    "Time {3:.2f}".format(
                        epoch, i, len(train_loader), end - start, loss=losses, top1=top1
                    )
                )
                start = time.time()

    print("train_accuracy {top1.avg:.3f}".format(top1=top1))

    return top1.avg

def l2_penalty(model, model_init, weight_decay):
    l2_loss = 0
    for (k, p), (k_init, p_init) in zip(model.named_parameters(), model_init.named_parameters()):
        if p.requires_grad:
            l2_loss += (p - p_init).pow(2).sum()
    l2_loss *= (weight_decay / 2.)
    return l2_loss

def GA_withretain_iter(data_loaders, model, full_trained_teacher, criterion, optimizer, epoch, args, model_path=None, with_l1=False):
    forget_loader = data_loaders["forget"]
    retain_loader = data_loaders["retain"]

    # print(len(train_loader))
    losses = utils.AverageMeter()
    top1 = utils.AverageMeter()

    # switch to train mode
    model.train()

    start = time.time()
    for i, (batch_retain, batch_forget) in enumerate(zip(retain_loader, cycle(forget_loader))):
        if epoch < args.warmup:
            utils.warmup_lr(epoch, i + 1, optimizer, one_epoch_step=len(retain_loader), args=args)

        batch_retain = [tensor.to(next(model.parameters()).device) for tensor in batch_retain]
        batch_forget = [tensor.to(next(model.parameters()).device) for tensor in batch_forget]
        input_r,target_r = batch_retain
        input_f,target_f = batch_forget
        output_f = model(input_f)
        output_r = model(input_r)
        alpha = 0.95 
        loss = alpha * (criterion(output_r, target_r) + l2_penalty(model, full_trained_teacher, weight_decay=0.1)) - (1 - alpha) * criterion(output_f, target_f)
        if with_l1:
            if epoch < args.unlearn_epochs - args.no_l1_epochs:
                current_alpha = args.alpha * (1 - epoch / (args.unlearn_epochs - args.no_l1_epochs))
            else:
                current_alpha = 0
            loss += current_alpha * l1_regularization(model)

        optimizer.zero_grad()
        loss.backward()

        if model_path:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    param.grad *= model_path[name]

        optimizer.step()


@iterative_unlearn
def GA_withretain(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, optimizer, epoch, args, model_path=None):
    # return GA_iter(data_loaders, model, criterion, optimizer, epoch, args, model_path)
    return GA_withretain_iter(data_loaders, model, full_trained_teacher, criterion, optimizer, epoch, args, model_path)


@iterative_unlearn
def GA_withretain_l1(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, optimizer, epoch, args, model_path=None):
    # return GA_iter(data_loaders, model, criterion, optimizer, epoch, args, model_path, with_l1=True)
    return GA_withretain_iter(data_loaders, model, full_trained_teacher, criterion, optimizer, epoch, args, model_path, with_l1=True)

