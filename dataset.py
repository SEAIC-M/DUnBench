"""
    function for loading datasets
    contains:
        CIFAR-10
        CIFAR-100
"""
import copy
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100, ImageFolder
import random
from PIL import Image
from tqdm import tqdm
import os
import glob
from shutil import move

def replace_loader_dataset(dataset, batch_size, seed=1, shuffle=True):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, num_workers=0, pin_memory=True,
                                       shuffle=shuffle)


# Split the dataset into forget and retain sets
def divide_dataset(train_loader, args, forget_train_indices, retain_train_indices):
    seed = args.seed
    if args.forget_task == "Times_batch" and args.unlearn_scenario == "random":
        # The seeded cumulative random sample is a prefix of the same permutation.
        request = args.require_times
        if request is None or request < 1:
            raise ValueError("Times_batch requires a positive --require_times")
        previous_count = len(forget_train_indices) * (request - 1) // request
        forget_train_indices = forget_train_indices[previous_count:]

    forget_dataset = copy.deepcopy(train_loader.dataset)
    forget_dataset.data = forget_dataset.data[forget_train_indices]
    forget_dataset.targets = forget_dataset.targets[forget_train_indices]
    forget_loader = replace_loader_dataset(forget_dataset, batch_size=args.batch_size, seed=seed, shuffle=True)
    retain_dataset = copy.deepcopy(train_loader.dataset)
    retain_dataset.data = retain_dataset.data[retain_train_indices]
    retain_dataset.targets = retain_dataset.targets[retain_train_indices]
    retain_loader = replace_loader_dataset(retain_dataset, batch_size=args.batch_size, seed=seed, shuffle=True)

    return forget_loader, retain_loader


class IndexDataset(torch.utils.data.Dataset):
    """
    The dataset also return index.
    """
    def __init__(self, dataset):
        self.dataset = dataset

    def __getitem__(self, idx):
        return idx, self.dataset[idx]

    def __len__(self):
        return len(self.dataset)
    

class TinyImageNetDataset(Dataset):
    def __init__(self, image_folder_set, norm_trans=None, start=0, end=None):
        self.data = []
        self.targets = []
        self.transform = image_folder_set.transform
        for sample in tqdm(image_folder_set.imgs[start:end]):
            self.targets.append(sample[1])
            img = transforms.ToTensor()(Image.open(sample[0]).convert("RGB"))
            if norm_trans is not None:
                img = norm_trans(img)
            self.data.append(img)
        self.data = torch.stack(self.data)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        if self.transform is not None:
            try:
                return self.transform(self.data[idx]), self.targets[idx]
            except TypeError:
                return self.data[idx], self.targets[idx]
        else:
            return self.data[idx], self.targets[idx]


class TinyImageNet:
    """
    TinyImageNet dataset.
    """

    def __init__(self, args, normalize=False):
        self.args = args

        self.norm_layer = (
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            if normalize
            else None
        )

        if args.no_aug:
            self.tr_train = transforms.Compose([])
        else:
            self.tr_train = [
                transforms.RandomCrop(64, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
            self.tr_train = transforms.Compose(self.tr_train)
        self.tr_test = transforms.Compose([])

        self.train_path = os.path.join(args.data_dir, "train/")
        self.val_path = os.path.join(args.data_dir, "val/")
        self.test_path = os.path.join(args.data_dir, "test/")

        if os.path.exists(os.path.join(self.val_path, "images")):
            if os.path.exists(self.test_path):
                os.rename(self.test_path, os.path.join(args.data_dir, "test_original"))
                os.mkdir(self.test_path)
            val_dict = {}
            val_anno_path = os.path.join(self.val_path, "val_annotations.txt")
            with open(val_anno_path, "r") as f:
                for line in f.readlines():
                    split_line = line.split("\t")
                    val_dict[split_line[0]] = split_line[1]

            paths = glob.glob(os.path.join(args.data_dir, "val/images/*"))
            for path in paths:
                file = path.split("/")[-1]
                folder = val_dict[file]
                if not os.path.exists(self.val_path + str(folder)):
                    os.mkdir(self.val_path + str(folder))
                    os.mkdir(self.val_path + str(folder) + "/images")
                if not os.path.exists(self.test_path + str(folder)):
                    os.mkdir(self.test_path + str(folder))
                    os.mkdir(self.test_path + str(folder) + "/images")

            for path in paths:
                file = path.split("/")[-1]
                folder = val_dict[file]
                if len(glob.glob(self.val_path + str(folder) + "/images/*")) < 25:
                    dest = self.val_path + str(folder) + "/images/" + str(file)
                else:
                    dest = self.test_path + str(folder) + "/images/" + str(file)
                move(path, dest)

            os.rmdir(os.path.join(self.val_path, "images"))

    def data_loaders(self):
        batch_size=self.args.batch_size
        seed=self.args.seed
        args=self.args

        train_set = ImageFolder(self.train_path, transform=self.tr_train)
        train_set = TinyImageNetDataset(train_set, self.norm_layer)
        valid_set = ImageFolder(self.val_path, transform=self.tr_test)
        valid_set = TinyImageNetDataset(valid_set, self.norm_layer)
        test_set = ImageFolder(self.test_path, transform=self.tr_test)
        test_set = TinyImageNetDataset(test_set, self.norm_layer)

        train_set.targets = np.array(train_set.targets)
        valid_set.targets = np.array(valid_set.targets)
        test_set.targets = np.array(test_set.targets)

        ### for dataloader
        loader_args = {"num_workers": 0, "pin_memory": True}
        def _init_fn(worker_id):
            np.random.seed(int(seed))
            
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, worker_init_fn=_init_fn if seed is not None else None, **loader_args,)

        if self.args.task == "unlearn":
            rng = np.random.RandomState(int(seed))
            if (args.unlearn_scenario == "random"):
                num_samples_to_forget = int(args.forget_perc * len(train_set)) if args.forget_perc is not None else args.forget_nums

                # Generate forget set indices
                forget_train_indices = rng.choice(len(train_set), size=num_samples_to_forget, replace=False)
            else:
                forget_class = self.args.forget_class  #int

                train_labels = train_set.targets
                val_labels = valid_set.targets
                test_labels = test_set.targets

                forget_train_indices = [i for i, label in enumerate(train_labels) if label == forget_class]
                
                # # Class forgetting requires removing the forget class from the validation and test sets
                # retain_val_indices = [i for i, label in enumerate(val_labels) if label != forget_class]
                # valid_set = Subset(valid_set, retain_val_indices)
                # retain_test_indices = [i for i, label in enumerate(test_labels) if label != forget_class]
                # test_set = Subset(test_set, retain_test_indices)
                # Class forgetting requires removing the forget class from the validation and test sets
                retain_val_indices = [i for i, label in enumerate(val_labels) if label != forget_class]
                valid_set.data = valid_set.data[retain_val_indices]
                valid_set.targets = valid_set.targets[retain_val_indices]
                retain_test_indices = [i for i, label in enumerate(test_labels) if label != forget_class]
                test_set.data = test_set.data[retain_test_indices]
                test_set.targets = test_set.targets[retain_test_indices]

            retain_train_indices = list(set(range(len(train_set))) - set(forget_train_indices))
            forget_loader, retain_loader = divide_dataset(train_loader, args, forget_train_indices, retain_train_indices)
    
        # train_set = IndexDataset(train_set)
        # valid_set = IndexDataset(valid_set)
        # test_set = IndexDataset(test_set)
        val_loader = DataLoader(valid_set, batch_size=batch_size, shuffle=False, worker_init_fn=_init_fn if seed is not None else None, **loader_args,)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, worker_init_fn=_init_fn if seed is not None else None, **loader_args,)

        if args.task == "unlearn":
            print("train_set:", len(train_loader.dataset))
            print("val_set:", len(val_loader.dataset))
            print("test_set:", len(test_loader.dataset))
            print("forget_set:", len(forget_loader.dataset))
            print("retain_set:", len(retain_loader.dataset))
            return train_loader, val_loader, test_loader, retain_loader, forget_loader
        else:
            print("train_set:", len(train_loader.dataset))
            print("val_set:", len(val_loader.dataset))
            print("test_set:", len(test_loader.dataset))
            return train_loader, val_loader, test_loader
        
def cifar100_dataloaders(args):
    batch_size = args.batch_size
    data_dir = args.data
    seed = args.seed
    no_aug = args.no_aug

    if no_aug:
        train_transform = transforms.Compose([transforms.ToTensor(), ])
    else:
        train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                              transforms.RandomHorizontalFlip(),
                                              transforms.ToTensor(), ])
        print("Data augmentation = randomcrop(32,4) + randomhorizontalflip")

    test_transform = transforms.Compose([transforms.ToTensor(), ])

    print("Dataset information: CIFAR-100\t 45000 images for training \t 5000 images for validation\t")
    print("10000 images for testing\t no normalize applied in data_transform")

    train_set = CIFAR100(data_dir, train=True, transform=train_transform, download=True)
    test_set = CIFAR100(data_dir, train=False, transform=test_transform, download=True)

    train_set.targets = np.array(train_set.targets)
    test_set.targets = np.array(test_set.targets)

    rng = np.random.RandomState(seed)
    valid_set = copy.deepcopy(train_set)
    valid_idx = []
    for i in range(max(train_set.targets) + 1):
        class_idx = np.where(train_set.targets == i)[0]
        valid_idx.append(rng.choice(class_idx, int(0.1 * len(class_idx)), replace=False))
    valid_idx = np.hstack(valid_idx)
    train_set_copy = copy.deepcopy(train_set)

    valid_set.data = train_set_copy.data[valid_idx]
    valid_set.targets = train_set_copy.targets[valid_idx]

    train_idx = list(set(range(len(train_set))) - set(valid_idx))

    train_set.data = train_set_copy.data[train_idx]
    train_set.targets = train_set_copy.targets[train_idx]

    ### for dataloader
    loader_args = {"num_workers": 0, "pin_memory": True}

    def _init_fn(worker_id):
        np.random.seed(int(seed))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              worker_init_fn=_init_fn if seed is not None else None, **loader_args, )

    if args.task == "unlearn":
        rng = np.random.RandomState(int(seed))
        if (args.unlearn_scenario == "random"):
            num_samples_to_forget = int(args.forget_perc * len(train_set)) if args.forget_perc is not None else args.forget_nums

            # Generate forget set indices
            forget_train_indices = rng.choice(len(train_set), size=num_samples_to_forget, replace=False)
        else:
            forget_class = args.forget_class  # int

            train_labels = train_set.targets
            val_labels = valid_set.targets
            test_labels = test_set.targets

            forget_train_indices = [i for i, label in enumerate(train_labels) if label == forget_class]

            # Class forgetting requires removing the forget class from the validation and test sets
            retain_val_indices = [i for i, label in enumerate(val_labels) if label != forget_class]
            valid_set.data = valid_set.data[retain_val_indices]
            valid_set.targets = valid_set.targets[retain_val_indices]
            retain_test_indices = [i for i, label in enumerate(test_labels) if label != forget_class]
            test_set.data = test_set.data[retain_test_indices]
            test_set.targets = test_set.targets[retain_test_indices]

        retain_train_indices = list(set(range(len(train_set))) - set(forget_train_indices))
        forget_loader, retain_loader = divide_dataset(train_loader, args, forget_train_indices, retain_train_indices)

    val_loader = DataLoader(valid_set, batch_size=batch_size, shuffle=False,
                            worker_init_fn=_init_fn if seed is not None else None, **loader_args, )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             worker_init_fn=_init_fn if seed is not None else None, **loader_args, )

    if args.task == "unlearn":
        return train_loader, val_loader, test_loader, retain_loader, forget_loader
    else:
        return train_loader, val_loader, test_loader


def cifar10_dataloaders(args):
    batch_size = args.batch_size
    data_dir = args.data
    seed = args.seed
    no_aug = args.no_aug

    if no_aug:
        train_transform = transforms.Compose([transforms.ToTensor(), ])
    else:
        train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                              transforms.RandomHorizontalFlip(),
                                              transforms.ToTensor(), ])
        print("Data augmentation = randomcrop(32,4) + randomhorizontalflip")

    test_transform = transforms.Compose([transforms.ToTensor(), ])

    print("Dataset information: CIFAR-10\t 45000 images for training \t 5000 images for validation\t")
    print("10000 images for testing\t no normalize applied in data_transform")

    train_set = CIFAR10(data_dir, train=True, transform=train_transform, download=True)
    test_set = CIFAR10(data_dir, train=False, transform=test_transform, download=True)
    train_set.targets = np.array(train_set.targets)
    test_set.targets = np.array(test_set.targets)

    rng = np.random.RandomState(seed)
    valid_set = copy.deepcopy(train_set)
    valid_idx = []
    for i in range(max(train_set.targets) + 1):
        class_idx = np.where(train_set.targets == i)[0]
        valid_idx.append(rng.choice(class_idx, int(0.1 * len(class_idx)), replace=False))
    valid_idx = np.hstack(valid_idx)
    train_set_copy = copy.deepcopy(train_set)

    valid_set.data = train_set_copy.data[valid_idx]
    valid_set.targets = train_set_copy.targets[valid_idx]

    train_idx = list(set(range(len(train_set))) - set(valid_idx))

    train_set.data = train_set_copy.data[train_idx]
    train_set.targets = train_set_copy.targets[train_idx]

    ### for dataloader
    loader_args = {"num_workers": 0, "pin_memory": True}

    def _init_fn(worker_id):
        np.random.seed(int(seed))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              worker_init_fn=_init_fn if seed is not None else None, **loader_args, )

    if args.task == "unlearn":
        if (args.unlearn_scenario == "random"):
            num_samples_to_forget = int(args.forget_perc * len(train_set)) if args.forget_perc is not None else args.forget_nums
            # Generate forget set indices
            rng = np.random.RandomState(int(seed))
            forget_train_indices = rng.choice(len(train_set), size=num_samples_to_forget, replace=False)

        else:  # args.unlearn_scenario == "class"
            forget_class = args.forget_class  # int

            train_labels = train_set.targets
            val_labels = valid_set.targets
            test_labels = test_set.targets

            forget_train_indices = [i for i, label in enumerate(train_labels) if label == forget_class]

            # Class forgetting requires removing the forget class from the validation and test sets            #
            retain_val_indices = [i for i, label in enumerate(val_labels) if label != forget_class]
            retain_test_indices = [i for i, label in enumerate(test_labels) if label != forget_class]
            valid_set.data = valid_set.data[retain_val_indices]
            valid_set.targets = valid_set.targets[retain_val_indices]
            test_set.data = test_set.data[retain_test_indices]
            test_set.targets = test_set.targets[retain_test_indices]

        retain_train_indices = list(set(range(len(train_set))) - set(forget_train_indices))
        forget_loader, retain_loader = divide_dataset(train_loader, args, forget_train_indices, retain_train_indices)

    val_loader = DataLoader(valid_set, batch_size=batch_size, shuffle=False,
                            worker_init_fn=_init_fn if seed is not None else None, **loader_args, )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             worker_init_fn=_init_fn if seed is not None else None, **loader_args, )

    if args.task == "unlearn":
        return train_loader, val_loader, test_loader, retain_loader, forget_loader
    else:  # args.task == train
        return train_loader, val_loader, test_loader


def cifar20_dataloaders(args):
    batch_size = args.batch_size
    data_dir = args.data
    seed = args.seed
    no_aug = args.no_aug

    if no_aug:
        train_transform = transforms.Compose([transforms.ToTensor(), ])
    else:
        train_transform = transforms.Compose([transforms.RandomCrop(32, padding=4),
                                              transforms.RandomHorizontalFlip(),
                                              transforms.ToTensor(), ])
        print("Data augmentation = randomcrop(32,4) + randomhorizontalflip")

    test_transform = transforms.Compose([transforms.ToTensor(), ])

    print("Dataset information: CIFAR-20\t 45000 images for training \t 5000 images for validation\t")
    print("10000 images for testing\t no normalize applied in data_transform")

    train_set = CIFAR100(data_dir, train=True, transform=train_transform, download=True)
    test_set = CIFAR100(data_dir, train=False, transform=test_transform, download=True)
    train_set.targets = np.array(train_set.targets)
    test_set.targets = np.array(test_set.targets)
    rng = np.random.RandomState(seed)
    valid_set = copy.deepcopy(train_set)
    valid_idx = []
    for i in range(max(train_set.targets) + 1):
        class_idx = np.where(train_set.targets == i)[0]
        valid_idx.append(rng.choice(class_idx, int(0.1 * len(class_idx)), replace=False))
    valid_idx = np.hstack(valid_idx)

    train_set_copy = copy.deepcopy(train_set)

    valid_set.data = train_set_copy.data[valid_idx]
    valid_set.targets = train_set_copy.targets[valid_idx]

    train_idx = list(set(range(len(train_set))) - set(valid_idx))

    train_set.data = train_set_copy.data[train_idx]
    train_set.targets = train_set_copy.targets[train_idx]

    train_set1 = copy.deepcopy(train_set)
    test_set1 = copy.deepcopy(test_set)
    valid_set1 = copy.deepcopy(valid_set)

    train_set = SubtoSuper(train_set)
    test_set = SubtoSuper(test_set)
    valid_set = SubtoSuper(valid_set)

    ### for dataloader
    loader_args = {"num_workers": 0, "pin_memory": True}

    def _init_fn(worker_id):
        np.random.seed(int(seed))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              worker_init_fn=_init_fn if seed is not None else None, **loader_args, )

    if args.task == "unlearn":
        rng = np.random.RandomState(int(seed))
        if (args.unlearn_scenario == "random"):
            num_samples_to_forget = int(args.forget_perc * len(train_set)) if args.forget_perc is not None else args.forget_nums
            # Generate indices of samples to forget
            forget_train_indices = rng.choice(len(train_set), size=int(num_samples_to_forget), replace=False)
        else:
            if (args.unlearn_scenario == "class"):
                forget_class = []  # Create a list for randomly forgetting classes
                forget_nums_class = args.forget_nums_class if args.forget_nums_class is not None else args.require_times
                if (args.forget_class == None):  # If forget_class is None, it means randomly forget multiple classes
                    forget_class = rng.choice([i for i in range(20)], size=forget_nums_class, replace=False)
                else:  # Otherwise forget a single class
                    forget_class.append(args.forget_class)
                train_labels = train_set.targets  # For class forgetting, we forget superclasses
                val_labels = valid_set.targets
                test_labels = test_set.targets

            elif (args.unlearn_scenario == "subclass"):
                coarse_map = {
                    0: [4, 30, 55, 72, 95],
                    1: [1, 32, 67, 73, 91],
                    2: [54, 62, 70, 82, 92],
                    3: [9, 10, 16, 28, 61],
                    4: [0, 51, 53, 57, 83],
                    5: [22, 39, 40, 86, 87],
                    6: [5, 20, 25, 84, 94],
                    7: [6, 7, 14, 18, 24],
                    8: [3, 42, 43, 88, 97],
                    9: [12, 17, 37, 68, 76],
                    10: [23, 33, 49, 60, 71],
                    11: [15, 19, 21, 31, 38],
                    12: [34, 63, 64, 66, 75],
                    13: [26, 45, 77, 79, 99],
                    14: [2, 11, 35, 46, 98],
                    15: [27, 29, 44, 78, 93],
                    16: [36, 50, 65, 74, 80],
                    17: [47, 52, 56, 59, 96],
                    18: [8, 13, 48, 58, 90],
                    19: [41, 69, 81, 85, 89],
                }
                super_class = args.super_class
                forget_nums_class = args.forget_nums_class if args.forget_nums_class is not None else args.require_times
                forget_class = []
                if (args.forget_class != None):
                    forget_class.append(args.forget_class)
                elif (super_class >= 0):  # Forget subclasses of the same superclass
                    forget_class = rng.choice(coarse_map[super_class], size=forget_nums_class, replace=False)
                elif (super_class == -1):  # Forget subclasses of different superclasses
                    sup_class = rng.choice(np.arange(0, 20), size=forget_nums_class, replace=False)
                    for i, cls in enumerate(sup_class):
                        l = rng.choice(coarse_map[cls])
                        forget_class.append(l)
                else:  # Forget 100 subclasses
                    forget_class = rng.choice(np.arange(0, 100), size=forget_nums_class, replace=False)

                train_labels = train_set1.targets
                val_labels = valid_set1.targets
                test_labels = test_set1.targets

            forget_train_indices = [i for i, label in enumerate(train_labels) if label in forget_class]
            print(forget_class)

            # For class forgetting, we need to remove forgetful classes from the validation and test sets
            retain_val_indices = [i for i, label in enumerate(val_labels) if label not in forget_class]
            valid_set.data = valid_set.data[retain_val_indices]
            valid_set.targets = valid_set.targets[retain_val_indices]
            retain_test_indices = [i for i, label in enumerate(test_labels) if label not in forget_class]
            test_set.data = test_set.data[retain_test_indices]
            test_set.targets = test_set.targets[retain_test_indices]

        retain_train_indices = list(set(range(len(train_set))) - set(forget_train_indices))
        if args.forget_task == "Times_batch" and args.unlearn_scenario in ("class", "subclass"):
            # Retain excludes all requests, while this update uses only the newest class.
            forget_train_indices = np.flatnonzero(train_labels == forget_class[-1])
        forget_loader, retain_loader = divide_dataset(train_loader, args, forget_train_indices, retain_train_indices)

    val_loader = DataLoader(valid_set, batch_size=batch_size, shuffle=False,
                            worker_init_fn=_init_fn if seed is not None else None, **loader_args, )
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             worker_init_fn=_init_fn if seed is not None else None, **loader_args, )

    if args.task == "unlearn":
        return train_loader, val_loader, test_loader, retain_loader, forget_loader
    else:  # args.task == "train"
        return train_loader, val_loader, test_loader


def SubtoSuper(dataset):
    coarse_map = {
        0: [4, 30, 55, 72, 95],
        1: [1, 32, 67, 73, 91],
        2: [54, 62, 70, 82, 92],
        3: [9, 10, 16, 28, 61],
        4: [0, 51, 53, 57, 83],
        5: [22, 39, 40, 86, 87],
        6: [5, 20, 25, 84, 94],
        7: [6, 7, 14, 18, 24],
        8: [3, 42, 43, 88, 97],
        9: [12, 17, 37, 68, 76],
        10: [23, 33, 49, 60, 71],
        11: [15, 19, 21, 31, 38],
        12: [34, 63, 64, 66, 75],
        13: [26, 45, 77, 79, 99],
        14: [2, 11, 35, 46, 98],
        15: [27, 29, 44, 78, 93],
        16: [36, 50, 65, 74, 80],
        17: [47, 52, 56, 59, 96],
        18: [8, 13, 48, 58, 90],
        19: [41, 69, 81, 85, 89],
    }

    new_targets = []
    for label in dataset.targets:
        found = False
        for j in range(20):
            if label in coarse_map[j]:
                new_targets.append(j)
                found = True
                break
        if not found:
            new_targets.append(-1)

    dataset.targets = np.array(new_targets)

    return dataset


if __name__ == "__main__":
    train_loader, val_loader, test_loader = cifar10_dataloaders()
    for i, (img, label) in enumerate(train_loader):
        print(torch.unique(label).shape)
