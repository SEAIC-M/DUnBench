import numpy as np
from copy import deepcopy
import time
import torch
from torch.utils.data import DataLoader,Dataset
from torch.nn import functional as F
import utils
from .impl import iterative_unlearn

class UnLearningData(Dataset):
    def __init__(self, forget_data, retain_data):
        super().__init__()
        self.forget_data = forget_data
        self.retain_data = retain_data
        self.forget_len = len(forget_data)
        self.retain_len = len(retain_data)

    def __len__(self):
        return self.retain_len + self.forget_len

    def __getitem__(self, index):
        if index < self.forget_len:
            x = self.forget_data[index][0]
            y = 1
            return x, y
        else:
            x = self.retain_data[index - self.forget_len][0]
            y = 0
            return x, y
        
def UnlearnerLoss(output, labels, full_teacher_logits, unlearn_teacher_logits, KL_temperature):
    labels = torch.unsqueeze(labels, dim=1)

    f_teacher_out = F.softmax(full_teacher_logits / KL_temperature, dim=1)
    u_teacher_out = F.softmax(unlearn_teacher_logits / KL_temperature, dim=1)

    # label 1 means forget sample
    # label 0 means retain sample
    overall_teacher_out = labels * u_teacher_out + (1 - labels) * f_teacher_out
    student_out = F.log_softmax(output / KL_temperature, dim=1)
    return F.kl_div(student_out, overall_teacher_out, reduction = "batchmean")

def l1_regularization(model):
    params_vec = []
    for param in model.parameters():
        params_vec.append(param.view(-1))
    return torch.linalg.norm(torch.cat(params_vec), ord=1)

# def blindspot(model, unlearning_teacher, retain_train_dl, retain_valid_dl, forget_train_dl, forget_valid_dl, valid_dl, device, **kwargs,):
def blindspot_iter(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, optimizer, epoch, args, model_path=None, with_l1=False):
    forget_loader = data_loaders["forget"]
    retain_loader = data_loaders["retain"]
    forget_dataset = deepcopy(forget_loader.dataset)
    retain_dataset = deepcopy(retain_loader.dataset)
    retain_choice_idx = np.random.choice(len(retain_dataset), size=int(1 * len(retain_dataset)), replace=False) # 0.3->1
    if args.dataset == "svhn":
        retain_dataset.data = retain_dataset.data[retain_choice_idx]
        try:
            retain_dataset.targets = retain_dataset.targets[retain_choice_idx]
        except:
            retain_dataset.labels = retain_dataset.labels[retain_choice_idx]
        # print(len(retain_dataset))
    else:
        try:
            retain_dataset.data = retain_dataset.data[retain_choice_idx]
            retain_dataset.targets = retain_dataset.targets[retain_choice_idx]
            # print(len(retain_dataset))
        except:
            retain_dataset.imgs = retain_dataset.imgs[retain_choice_idx]
            retain_dataset.targets = retain_dataset.targets[retain_choice_idx]
            # print(len(retain_dataset))

    # creating the unlearning dataset.
    train_dataset = UnLearningData(forget_data=forget_dataset, retain_data=retain_dataset)
    # import utils
    # utils.setup_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    args.print_freq = int(len(train_loader)/2)
    # args.print_freq = 1
    
    KL_temperature = 1
    # unlearning_teacher = deepcopy(unlearning_teacher)
    # full_trained_teacher = deepcopy(full_trained_teacher)
    # if args.prune == "OMP": #不能直接copy，可能是prune有问题
    #     import pruner
    #     full_trained_teacher = deepcopy(unlearning_teacher)
    #     checkpoint = torch.load(args.model_path, map_location=torch.device(f"cuda:{int(args.gpu)}"))
    #     checkpoint = checkpoint["state_dict"]
    #     current_model_path = pruner.extract_model_path(checkpoint)
    #     pruner.prune_model_custom(full_trained_teacher, current_model_path)
    #     pruner.check_sparsity(full_trained_teacher)
    #     full_trained_teacher.load_state_dict(checkpoint, strict=False)
    # else:
    #     full_trained_teacher = deepcopy(model)


    losses = utils.AverageMeter()

    # switch to train mode
    unlearning_teacher.eval()
    full_trained_teacher.eval()
    model.train()

    start = time.time()
    for i, (image, target) in enumerate(train_loader):
        if epoch < args.warmup:
            utils.warmup_lr(epoch, i+1, optimizer, one_epoch_step=len(train_loader), args=args)

        image = image.cuda()
        target = target.cuda()

        # compute output
        with torch.no_grad():
            full_teacher_logits = full_trained_teacher(image)
            unlearn_teacher_logits = unlearning_teacher(image)
        output_clean = model(image)
        loss = UnlearnerLoss(output=output_clean, labels=target, full_teacher_logits=full_teacher_logits, unlearn_teacher_logits=unlearn_teacher_logits, KL_temperature=KL_temperature,)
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

        if (i + 1) % args.print_freq == 0:
            end = time.time()
            print("Epoch: [{0}][{1}/{2}]\t"
                  "Loss {loss.val:.4f} ({loss.avg:.4f})\t"
                  "Time {3:.2f}".format(epoch, i, len(train_loader), end - start, loss=losses))
            start = time.time()


@iterative_unlearn
def blindspot(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, optimizer, epoch, args, model_path=None):
    return blindspot_iter(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, optimizer, epoch, args, model_path)


@iterative_unlearn
def blindspot_l1(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, optimizer, epoch, args, model_path=None):
    return blindspot_iter(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, optimizer, epoch, args, model_path, with_l1=True)
