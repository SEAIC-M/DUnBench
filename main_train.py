import os
import time
import arg_parser
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim
import torch.utils.data
from trainer import train, validate
from utils import *


best_sa = 0


def main():
    global args, best_sa
    args = arg_parser.parse_args()
    
    torch.cuda.set_device(int(args.gpu))

    if args.seed is not None:
        setup_seed(args.seed)

    # prepare dataset
    (model, train_loader, val_loader, test_loader) = setup_model_dataset(args)
    model.cuda()

    args.save_dir = os.path.join(args.save_dir, 
                                "{task}".format(task=args.task), 
                                "{net}-{dataset}-{classes}".format(net=args.arch,dataset=args.dataset,classes=args.num_classes))
    print(args.save_dir)
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
        
    # print(args)
    import pprint
    pprint.pprint(vars(args), width=30)
    print(f"number of train dataset {len(train_loader.dataset)}")
    print(f"number of val dataset {len(val_loader.dataset)}")

    criterion = nn.CrossEntropyLoss()
    decreasing_lr = list(map(int, args.decreasing_lr.split(",")))
    optimizer = torch.optim.SGD(model.parameters(),
                                args.lr,
                                momentum=args.momentum,
                                weight_decay=args.weight_decay,)

    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=decreasing_lr, gamma=0.1)  # 0.1 is fixed
    if args.resume:
        print("resume from checkpoint {}".format(args.checkpoint))
        checkpoint = torch.load(args.checkpoint, map_location=torch.device("cuda:" + str(args.gpu)))
        best_sa = checkpoint["best_sa"]
        print(best_sa)
        start_epoch = checkpoint["epoch"]
        all_result = checkpoint["result"]

        model.load_state_dict(checkpoint["state_dict"], strict=False)
        # adding an extra forward process to enable the model_paths
        x_rand = torch.rand(1, 3, args.input_size, args.input_size).cuda()
        model.eval()
        with torch.no_grad():
            model(x_rand)

        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        initalization = checkpoint["init_weight"]
        print("loading from epoch: ", start_epoch, "best_sa=", best_sa)
    else:
        all_result = {}
        all_result["train_ta"] = []
        all_result["test_ta"] = []
        all_result["val_ta"] = []

        start_epoch = 0

    print('######################################## Start Standard Training ########################################')



    for epoch in range(start_epoch, args.epochs):
        print("Epoch #{}, Learning rate: {}".format(epoch, optimizer.state_dict()["param_groups"][0]["lr"]))
        acc = train(train_loader, model, criterion, optimizer, epoch, args)

        if (epoch+1) in [i * 20+1 for i in range(9)]:  # [1, 21, 41, 61, 81, 101, 121, 141, 161]
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'epoch_{}_training_process.pt'.format(epoch+1)))

        # evaluate on validation set
        tacc = validate(val_loader, model, criterion, args)
        # evaluate on test set
        test_tacc = validate(test_loader, model, criterion, args)

        scheduler.step()

        all_result["train_ta"].append(acc)
        all_result["val_ta"].append(tacc)
        all_result['test_ta'].append(test_tacc)

        # remember best prec@1 and save checkpoint
        is_best_sa = tacc > best_sa
        best_sa = max(tacc, best_sa)
        initalization = None
        save_checkpoint({
            'result': all_result,
            'epoch': epoch + 1,
            'state_dict': model.state_dict(),
            'best_sa': best_sa,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'init_weight': initalization
        }, is_SA_best=is_best_sa, save_path=args.save_dir)

    # plot training curve
    plt.plot(all_result["train_ta"], label="train_acc")
    plt.plot(all_result["val_ta"], label="val_acc")
    plt.plot(all_result['test_ta'], label='test_acc')
    plt.legend()
    plt.savefig(os.path.join(args.save_dir, "net_train.png"))
    plt.close()

    print("Best validation accuracy")
    # test_tacc = validate(val_loader, model, criterion, args)
    if len(all_result["val_ta"]) != 0:
        val_pick_best_epoch = np.argmax(np.array(all_result["val_ta"]))
        print("* best SA = {}, Epoch = {}".format(all_result["val_ta"][val_pick_best_epoch], val_pick_best_epoch + 1))


if __name__ == "__main__":
    main()
