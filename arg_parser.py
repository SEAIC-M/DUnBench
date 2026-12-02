import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="DUnBench classification experiments")
    parser.add_argument("--task", type=str, default="train", choices=["train", "unlearn"])

    ##################################### Dataset #################################################
    parser.add_argument("--data", type=str, default="./data", help="location of the data corpus")
    parser.add_argument("--dataset", type=str, default="cifar10", help="dataset")
    parser.add_argument("--num_classes", type=int, default=10)
    parser.add_argument("--input_size", type=int, default=32, help="size of input images")
    parser.add_argument("--data_dir", type=str, default="./tiny-imagenet-200", help="dir to tiny-imagenet",)
    parser.add_argument("--num_workers", type=int, default=4)
    ##################################### Architecture ############################################
    parser.add_argument("--arch", type=str, default="resnet18", help="model architecture")
    parser.add_argument("--imagenet_arch", action="store_true", help="architecture for imagenet size samples",)
    parser.add_argument("--train_y_file", type=str, default="./labels/train_ys.pth", help="labels for training files",)
    parser.add_argument("--val_y_file", type=str, default="./labels/val_ys.pth", help="labels for validation files",)
    ##################################### General setting ############################################
    parser.add_argument("--seed", default=2, type=int, help="random seed")
    parser.add_argument("--train_seed", default=2, type=int, help="seed for training (default value same as args.seed)",)
    parser.add_argument("--gpu", type=int, default=0, help="gpu device id")
    parser.add_argument("--workers", type=int, default=4, help="number of workers in dataloader")
    parser.add_argument("--resume", action="store_true", help="resume from checkpoint")
    parser.add_argument("--checkpoint", type=str, default=None, help="checkpoint file")
    parser.add_argument("--save_dir", type=str, default="./results-cifar10", help="The directory used to save the trained models") #"./results/test/l1-sparse/class/with_0"
    parser.add_argument("--model_path", type=str, default=None, help="original model")  #checkpoint.pth.tar "./results/test/model_SA_best.pth.tar"
    ##################################### Training setting #################################################
    parser.add_argument("--batch_size", type=int, default=256, help="batch size")
    parser.add_argument("--lr", default=0.1, type=float, help="initial learning rate")
    parser.add_argument("--momentum", default=0.9, type=float, help="momentum")
    parser.add_argument("--weight_decay", default=5e-4, type=float, help="weight decay")
    parser.add_argument("--epochs", default=182, type=int, help="number of total epochs to run")
    parser.add_argument("--warmup", default=0, type=int, help="warm up epochs")
    parser.add_argument("--print_freq", default=50, type=int, help="print frequency")
    parser.add_argument("--decreasing_lr", default="91,136", help="decreasing strategy")
    parser.add_argument("--no-aug", action="store_true", default=False, help="No augmentation in training dataset (transformation).",)
    parser.add_argument("--no-l1-epochs", default=0, type=int, help="non l1 epochs")
    ##################################### Unlearn setting #################################################
    parser.add_argument("--unlearn_scenario", type=str, default="class", choices=["class", "subclass", "random"])
    parser.add_argument("--unlearn_alg", type=str, default=None, help="method to unlearn")
    parser.add_argument("--unlearn_lr", default=0.01, type=float, help="initial learning rate")
    parser.add_argument("--unlearn_epochs", default=10, type=int, help="number of total epochs for unlearn to run",)
    parser.add_argument("--forget_perc", type=float, default=None, help="Percentage of training set to forget")
    parser.add_argument("--forget_nums", type=int, default=None, nargs="?", help="number of training set to forget")
    parser.add_argument("--forget_nums_class", type=int, default=None, nargs="?", help="number of class to forget")
    parser.add_argument("--forget_class", type=int, default=None, nargs="?", help="class to forget")###### "rocket"-69
    parser.add_argument("--require_times", type=int, default=None, nargs="?", help="The number of consecutive forgetting requests")
    parser.add_argument("--forget_task", type=str, default=None, choices=["Scenarios", "Number", "Maturity", "Times_batch", "Times_once"], help="the task of unlearn")
    # super_class used for different cases in the forgetting experiment of sub-classes
    # >=0 indicates forgetting forget_nums sub-classes within the same super-class
    # ==-1 indicates forgetting forget_nums sub-classes from different super-classes
    # ==-2 indicates forgetting forget_nums sub-classes out of 100 sub-classes
    parser.add_argument("--super_class", type=int, default=None, nargs="?", help="super class to forget")
    parser.add_argument("--alpha", default=0, type=float, help="unlearn noise")

    parser.add_argument("--model_path_ratio", type=float, help="Proximal parameter fraction for RL_proximal")
    args = parser.parse_args()
    if args.unlearn_alg == "RL_proximal" and not (args.model_path_ratio is not None and 0 < args.model_path_ratio <= 1):
        parser.error("RL_proximal requires --model_path_ratio in (0, 1]")
    return args
