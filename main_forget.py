import copy
import os
import arg_parser
import evaluation
import torch
import torch.nn as nn
import torch.optim
import torch.utils.data
import unlearn
import utils
from utils import *
import time
import pprint


def main():
    args = arg_parser.parse_args()
    if torch.cuda.is_available():
        torch.cuda.set_device(int(args.gpu))
        device = torch.device(f"cuda:{int(args.gpu)}")
    else:
        device = torch.device("cpu")

    if args.seed is not None:
        utils.setup_seed(args.seed)
    print("#####################", args.unlearn_alg)

    if args.model_path is None:
        args.model_path = os.path.join(args.save_dir,
                                 "{task}".format(task='train'),
                                 "{net}-{dataset}-{classes}".format(net=args.arch, dataset=args.dataset,
                                                                    classes=args.num_classes),
                                 "model_SA_best.pth.tar")

    set_save_dir(args)

    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    # Get the dataset and model
    (model, train_full_loader, unlearning_teacher, unlearn_data_loaders,unlearn_data_loaders_aug,evaluate_data_loaders) = utils.setup_model_dataset(args)

    model.cuda()
    unlearning_teacher.cuda()



    print(f"number of retain dataset {len(unlearn_data_loaders['retain'].dataset)}")
    print(f"number of forget dataset {len(unlearn_data_loaders['forget'].dataset)}")

    pprint.pprint(vars(args), width=30)  # Print parameters

    criterion = nn.CrossEntropyLoss()
    evaluation_result = None

    if args.resume:
        checkpoint = unlearn.load_unlearn_checkpoint(model, device, args)
    if args.resume and checkpoint is not None:
        model, evaluation_result = checkpoint
        start = end = None
    else:
        checkpoint = torch.load(args.model_path, map_location=device)
        if "state_dict" in checkpoint.keys():
            checkpoint = checkpoint["state_dict"]

        full_trained_teacher = copy.deepcopy(unlearning_teacher)
        model_path = None

        if args.unlearn_alg != "retrain":
            model.load_state_dict(checkpoint, strict=False)
            full_trained_teacher.load_state_dict(checkpoint, strict=False)

        # Execute unlearn
        # If args.unlearn_alg is empty, do not use unlearning method; otherwise, execute unlearning
        start = time.time()
        if args.unlearn_alg != "CR":
            unlearn_method = unlearn.get_unlearn_method(args.unlearn_alg)
            unlearn_method(unlearn_data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, args,
                       model_path)
        end = time.time()
        if args.forget_task == "Maturity":
            args.unlearn_epochs, args.unlearn_lr, args.decreasing_lr = get_epoch_decreasing_lr(args)
            args.unlearn_epochs = 30
            if args.unlearn_epochs > 0:  # continue train with retain dataset
                # Data augmentation version
                args.no_aug = False

                unlearn.retrain(unlearn_data_loaders_aug, model, full_trained_teacher, unlearning_teacher,
                                criterion, args, model_path)

        evaluation_result = {"time": end - start}
        unlearn.save_unlearn_checkpoint(model, evaluation_result, args)

    # Evaluate the effect of unlearning
    evaluation_result = evaluation.evaluate(evaluation_result, evaluate_data_loaders, criterion, model, args, end, start)
    print("log: ", str(evaluation_result["accuracy"]["forget"]) + '\t' + str(
        evaluation_result["accuracy"]["retain"]) + '\t' + str(evaluation_result["accuracy"]["test"]) + '\t' + str(
        evaluation_result["SVC_MIA_forget_efficacy"]["confidence"]))
    print(
        str(evaluation_result["accuracy"]["forget"]) + '\t' + str(evaluation_result["accuracy"]["retain"]) + '\t' + str(
            evaluation_result["accuracy"]["test"]) + '\t' + str(
            evaluation_result["SVC_MIA_forget_efficacy"]["confidence"]) + '\t' + str(evaluation_result["time"]))




if __name__ == "__main__":
    main()

