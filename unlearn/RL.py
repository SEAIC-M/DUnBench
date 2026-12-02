import time
from copy import deepcopy

import numpy as np
import torch
import utils

from .impl import iterative_unlearn

def l1_regularization(model):
    params_vec = []
    for param in model.parameters():
        params_vec.append(param.view(-1))
    return torch.linalg.norm(torch.cat(params_vec), ord=1)

def RL_iter(data_loaders, model, criterion, optimizer, epoch, args, model_path=None, with_l1=False):
    forget_loader = data_loaders["forget"]
    retain_loader = data_loaders["retain"]
    forget_dataset = deepcopy(forget_loader.dataset)
    
    if args.dataset == "cifar10" or args.dataset == "cifar20" or args.dataset == "cifar100" or args.dataset == "TinyImagenet":
        try:
            # utils.setup_seed(args.seed) ####
            if args.forget_class is not None:
                # Replace labels of some samples with retain random classes
                unlearninglabels = []
                for label in retain_loader.dataset.targets:
                    if label not in unlearninglabels:
                        unlearninglabels.append(label)
                        
                forget_dataset.targets = np.random.choice(unlearninglabels,size=forget_dataset.targets.shape)
            else:
                forget_dataset.targets = np.random.randint(0, args.num_classes, forget_dataset.targets.shape)
        except:
            print(forget_dataset.dataset.targets[:10])
            forget_dataset.dataset.targets = np.random.randint(0, args.num_classes, len(forget_dataset.dataset.targets))
            print(forget_dataset.dataset.targets[:10])
    
        retain_dataset = retain_loader.dataset
        train_dataset = torch.utils.data.ConcatDataset([forget_dataset,retain_dataset])
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        
        losses = utils.AverageMeter()
        top1 = utils.AverageMeter()
      
        # switch to train mode
        model.train()
      
        start = time.time()
        loader_len = len(forget_loader) + len(retain_loader)
      
              
        for it, (image, target) in enumerate(train_loader):
            i = it + len(forget_loader)

            if epoch < args.warmup:
                utils.warmup_lr(epoch, i+1, optimizer, one_epoch_step=loader_len, args=args)

            image = image.cuda()
            target = target.cuda()

            output_clean = model(image)

            loss = criterion(output_clean, target)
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
                print('Epoch: [{0}][{1}/{2}]\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                      'Accuracy {top1.val:.3f} ({top1.avg:.3f})\t'
                      'Time {3:.2f}'.format(epoch, i, loader_len, end-start, loss=losses, top1=top1))
                start = time.time()

    elif args.dataset == "svhn":
        losses = utils.AverageMeter()
        top1 = utils.AverageMeter()
      
        # switch to train mode
        model.train()
      
        start = time.time()
        loader_len = len(forget_loader) + len(retain_loader)
      
        if epoch < args.warmup:
            utils.warmup_lr(epoch, i+1, optimizer, one_epoch_step=loader_len, args=args)
        
        for i, (image, target) in enumerate(forget_loader):
            image = image.cuda()
            target = torch.randint(0, args.num_classes, target.shape).cuda()
            
            # compute output
            output_clean = model(image)
            loss = criterion(output_clean, target)
            
            optimizer.zero_grad()
            loss.backward()
            
            if model_path:
                for name, param in model.named_parameters():
                    if param.grad is not None:
                        param.grad *= model_path[name]
            
            optimizer.step()
            
        for i, (image, target) in enumerate(retain_loader):
            image = image.cuda()
            target = target.cuda()
            
            # compute output
            output_clean = model(image)
            loss = criterion(output_clean, target)
            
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
               print('Epoch: [{0}][{1}/{2}]\t'
                     'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                     'Accuracy {top1.val:.3f} ({top1.avg:.3f})\t'
                     'Time {3:.2f}'.format(epoch, i, loader_len, end-start, loss=losses, top1=top1))
               start = time.time()


    return top1.avg

@iterative_unlearn
def RL(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, optimizer, epoch, args, model_path=None):
    return RL_iter(data_loaders, model, criterion, optimizer, epoch, args, model_path)


@iterative_unlearn
def RL_l1(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, optimizer, epoch, args, model_path=None):
    return RL_iter(data_loaders, model, criterion, optimizer, epoch, args, model_path, with_l1=True)
