import torch
from .SVC_MIA  import SVC_MIA
import utils
from trainer import validate
import unlearn


def evaluate(evaluation_result, unlearn_data_loaders, criterion, model, args, end=0, start=0):
    if evaluation_result is None:
        evaluation_result = {"time": end - start if start is not None else None}

    if "accuracy" not in evaluation_result:
        accuracy = {}
        for name, loader in unlearn_data_loaders.items():
            utils.dataset_convert_to_test(loader.dataset, args)
            val_acc = validate(loader, model, criterion, args)
            accuracy[name] = val_acc
            print(f"{name} acc: {val_acc}")

        evaluation_result["accuracy"] = accuracy
        unlearn.save_unlearn_checkpoint(model, evaluation_result, args)

    for deprecated in ["MIA", "SVC_MIA", "SVC_MIA_forget"]:
        if deprecated in evaluation_result:
            evaluation_result.pop(deprecated)

    test_loader = unlearn_data_loaders["test"]
    forget_loader = unlearn_data_loaders["forget"]
    retain_loader = unlearn_data_loaders["retain"]

    """forget efficacy MIA:
        in distribution: retain
        out of distribution: test
        target: (, forget)"""
    if "SVC_MIA_forget_efficacy" not in evaluation_result:
        test_len = min(len(retain_loader.dataset), len(test_loader.dataset))

        utils.dataset_convert_to_test(retain_loader, args)
        utils.dataset_convert_to_test(forget_loader, args)
        utils.dataset_convert_to_test(test_loader, args)

        shadow_train = torch.utils.data.Subset(retain_loader.dataset, list(range(test_len)))
        shadow_train_loader = torch.utils.data.DataLoader(shadow_train, batch_size=args.batch_size, shuffle=False)

        evaluation_result["SVC_MIA_forget_efficacy"] = SVC_MIA(shadow_train=shadow_train_loader,
                                                               shadow_test=test_loader,
                                                               target_train=None,
                                                               target_test=forget_loader,
                                                               model=model, )
        unlearn.save_unlearn_checkpoint(model, evaluation_result, args)

    return evaluation_result
