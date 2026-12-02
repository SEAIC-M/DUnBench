import os
import time
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
import torch
import utils
import evaluation


def plot_training_curve(training_result, save_dir, prefix):
    # plot training curve
    for name, result in training_result.items():
        plt.plot(result, label=f"{name}_acc")
    plt.legend()
    plt.savefig(os.path.join(save_dir, prefix + "_train.png"))
    plt.close()


def save_unlearn_checkpoint(model, evaluation_result, args):
    state = {"state_dict": model.state_dict(), "evaluation_result": evaluation_result}
    utils.save_checkpoint(state, False, args.save_dir, unlearn=args.unlearn_alg)
    utils.save_checkpoint(
        evaluation_result,
        False,
        args.save_dir,
        unlearn = args.unlearn_alg,
        filename="eval_result.pth.tar",
    )


def load_unlearn_checkpoint(model, device, args):
    checkpoint = utils.load_checkpoint(device, args.save_dir, args.unlearn_alg + "checkpoint.pth.tar")
    if checkpoint is None or checkpoint.get("state_dict") is None:
        return None

    model.load_state_dict(checkpoint["state_dict"])

    model.eval()

    evaluation_result = checkpoint.get("evaluation_result")
    return model, evaluation_result


def remove_added_layer(model):
    last_fc_name = None
    last_fc_layer = None

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_fc_name = name
            last_fc_layer = module

    if last_fc_name is None:
        raise ValueError("No Linear layer found in the model.")

    num_classes = last_fc_layer.out_features

    bias = last_fc_layer.bias is not None

    new_last_fc_layer = nn.Linear(
        in_features=last_fc_layer.in_features,
        out_features=num_classes - 1,
        bias=bias,
        device=last_fc_layer.weight.device,
        dtype=last_fc_layer.weight.dtype,
    )
    with torch.no_grad():
        new_last_fc_layer.weight = torch.nn.Parameter(last_fc_layer.weight[:-1].clone().detach())
        if bias:
            new_last_fc_layer.bias = torch.nn.Parameter(last_fc_layer.bias[:-1].clone().detach())
    parts = last_fc_name.split(".")
    current_module = model
    for part in parts[:-1]:
        current_module = getattr(current_module, part)
    setattr(current_module, parts[-1], new_last_fc_layer)


def _iterative_unlearn_impl(unlearn_iter_func):
    def _wrapped(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, args, model_path=None,
                 **kwargs):
        import copy
        test_data_loaders = copy.deepcopy(data_loaders)
        # print(len(data_loaders["retain"].dataset))
        decreasing_lr = list(map(int, args.decreasing_lr.split(",")))
        decreasing_lr.sort(reverse=False)
#        print(decreasing_lr)
        optimizer = torch.optim.SGD(model.parameters(),
                                    args.unlearn_lr,
                                    momentum=args.momentum,
                                    weight_decay=args.weight_decay, )
        # optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=decreasing_lr,
                                                         gamma=0.1)  # 0.1 is fixed
        for epoch in range(0, args.unlearn_epochs):
            # print(args.unlearn_epochs)
            start_time = time.time()
            print("Epoch #{}, Learning rate: {}".format(epoch, optimizer.state_dict()["param_groups"][0]["lr"]))

            train_acc = unlearn_iter_func(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion,
                                          optimizer, epoch, args, model_path, **kwargs)
            scheduler.step()

            evaluation_result = {}
            accuracy = {}
            for name, loader in test_data_loaders.items():
                if len(loader.dataset.transform.transforms) > 1:
                    utils.dataset_convert_to_test(loader.dataset, args)  # If there is augmentation, it needs to be converted
                from trainer import validate
                val_acc = validate(loader, model, criterion, args)
                accuracy[name] = val_acc
            evaluation_result["accuracy"] = accuracy

            # unlearn_data_loaders = OrderedDict(retain=retain_loader, forget=forget_loader, val=val_loader, test=test_loader)
            test_len = min(len(test_data_loaders["test"].dataset), len(test_data_loaders["retain"].dataset))
            shadow_train = torch.utils.data.Subset(test_data_loaders["retain"].dataset, list(range(test_len)))
            shadow_train_loader = torch.utils.data.DataLoader(shadow_train, batch_size=args.batch_size, shuffle=False)
            evaluation_result["SVC_MIA_forget_efficacy"] = evaluation.SVC_MIA(shadow_train=shadow_train_loader,
                                                                              shadow_test=test_data_loaders["test"],
                                                                              target_train=None,
                                                                              target_test=test_data_loaders["forget"],
                                                                              model=model, )
            print("log: ", str(evaluation_result["accuracy"]["forget"]) + '\t' + str(
                evaluation_result["accuracy"]["retain"]) + '\t' + str(
                evaluation_result["accuracy"]["test"]) + '\t' + str(
                evaluation_result["SVC_MIA_forget_efficacy"]["confidence"]))

            # print("forget: ", str(accuracy["forget"]), "test: ", str(accuracy["test"]))

            print("one epoch duration:{}".format(time.time() - start_time))
        if args.unlearn_alg == "boundary_expanding":
            remove_added_layer(model)
    return _wrapped


def iterative_unlearn(func):
    """usage:

    @iterative_unlearn

    def func(data_loaders, model, criterion, optimizer, epoch, args)"""
    return _iterative_unlearn_impl(func)
