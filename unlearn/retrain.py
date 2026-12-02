from trainer import train

from .impl import iterative_unlearn


@iterative_unlearn
def retrain(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, optimizer, epoch, args, model_path):
    retain_loader = data_loaders["retain"]
    return train(retain_loader, model, criterion, optimizer, epoch, args, model_path)
