import torch
from utils import get_x_y_from_data_dict
from torch.autograd import grad
from tqdm import tqdm


def get_require_grad_params(model: torch.nn.Module, named=False):
    if named:
        return [
            (name, param)
            for name, param in model.named_parameters()
            if param.requires_grad
        ]
    else:
        return [param for param in model.parameters() if param.requires_grad]


def sam_grad(model, loss, args):
    names = []
    params = []

    # if args.surgical:
    #     surgical_choices = args.choice
    #     for name, param in get_require_grad_params(model, named=True):
    #         if any(surgical_choice in name for surgical_choice in surgical_choices):
    #             params.append(param)
    #             names.append(name)

    # else:
    #     for param in get_require_grad_params(model, named=False):
    #         params.append(param)
    for param in get_require_grad_params(model, named=False):
            params.append(param)

    sample_grad = grad(loss, params)
    sample_grad = [x.view(-1) for x in sample_grad]

    return torch.cat(sample_grad)


def apply_perturb(model, v, args, model_path=None):
    curr = 0

    # if args.surgical:
    #     surgical_choices = args.choice
    #     for name, param in get_require_grad_params(model, named=True):
    #         if any(surgical_choice in name for surgical_choice in surgical_choices):
    #             length = param.view(-1).shape[0]
    #             param.view(-1).data += v[curr : curr + length].data
    #             curr += length

    # elif model_path:
    #     for name, param in get_require_grad_params(model, named=True):
    #         length = param.view(-1).shape[0]
    #         param.view(-1).data += v[curr : curr + length].data * model_path[name].view(-1)
    #         curr += length

    if model_path:
        for name, param in get_require_grad_params(model, named=True):
            length = param.view(-1).shape[0]
            param.view(-1).data += v[curr : curr + length].data * model_path[name].view(-1)
            curr += length
    else:
        for param in get_require_grad_params(model, named=False):
            length = param.view(-1).shape[0]
            param.view(-1).data += v[curr : curr + length].data
            curr += length


def woodfisher(model, train_dl, device, criterion, v, args, model_path=None):
    model.eval()
    k_vec = torch.clone(v)
    N = 1000
    o_vec = None
    for idx, (data, label) in enumerate(tqdm(train_dl)):
        model.zero_grad()
        data = data.to(device)
        label = label.to(device)
        output = model(data)

        loss = criterion(output, label)
        sample_grad = sam_grad(model, loss, args)
        with torch.no_grad():
            if o_vec is None:
                o_vec = torch.clone(sample_grad)
            else:
                tmp = torch.dot(o_vec, sample_grad)
                k_vec -= (torch.dot(k_vec, sample_grad) / (N + tmp)) * o_vec
                o_vec -= (tmp / (N + tmp)) * o_vec
        if idx > N:
            return k_vec
    return k_vec


def woodfisher_im(model, train_dl, device, criterion, v, args, model_path=None):
    model.eval()
    k_vec = torch.clone(v)
    N = 300000
    o_vec = None
    device = (
        torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    )
    for idx, data in enumerate(tqdm(train_dl)):
        model.zero_grad()
        data, label = get_x_y_from_data_dict(data, device)
        output = model(data)

        loss = criterion(output, label)
        sample_grad = sam_grad(model, loss, args)
        with torch.no_grad():
            if o_vec is None:
                o_vec = torch.clone(sample_grad)
            else:
                tmp = torch.dot(o_vec, sample_grad)
                k_vec -= (torch.dot(k_vec, sample_grad) / (N + tmp)) * o_vec
                o_vec -= (tmp / (N + tmp)) * o_vec
        if idx > N:
            return k_vec
    return k_vec


# def Wfisher(data_loaders, model, criterion, args, model_path=None):
def Wfisher(data_loaders, model, full_trained_teacher, unlearning_teacher, criterion, args, model_path=None):
    retain_loader = data_loaders["retain"]
    forget_loader = data_loaders["forget"]
    retain_grad_loader = torch.utils.data.DataLoader(
        retain_loader.dataset, batch_size=args.batch_size, shuffle=False
    )
    retain_loader = torch.utils.data.DataLoader(
        retain_loader.dataset, batch_size=1, shuffle=False
    )
    forget_loader = torch.utils.data.DataLoader(
        forget_loader.dataset, batch_size=args.batch_size, shuffle=False
    )
    device = f"cuda:{int(args.gpu)}" if torch.cuda.is_available() else "cpu"
    params = []

    # if args.surgical:
    #     surgical_choices = args.choice
    #     for name, param in get_require_grad_params(model, named=True):
    #         if any(surgical_choice in name for surgical_choice in surgical_choices):
    #             params.append(param.view(-1))
    # else:
    #     for param in get_require_grad_params(model, named=False):
    #         params.append(param.view(-1))
    for param in get_require_grad_params(model, named=False):
        params.append(param.view(-1))

    forget_grad = torch.zeros_like(torch.cat(params)).to(device)
    retain_grad = torch.zeros_like(torch.cat(params)).to(device)
    # print(forget_grad)

    total = 0
    model.eval()
    if args.imagenet_arch:
        for i, data in enumerate(tqdm(forget_loader)):
            model.zero_grad()
            data, label = get_x_y_from_data_dict(data, device)
            real_num = data.shape[0]
            data = data.to(device)
            label = label.to(device)
            output = model(data)

            loss = criterion(output, label)
            f_grad = sam_grad(model, loss, args) * real_num
            forget_grad += f_grad
            total += real_num
        total_2 = 0
        for i, data in enumerate(tqdm(forget_loader)):
            model.zero_grad()
            data, label = get_x_y_from_data_dict(data, device)
            real_num = data.shape[0]
            data = data.to(device)
            label = label.to(device)
            output = model(data)

            loss = criterion(output, label)
            r_grad = sam_grad(model, loss, args) * real_num
            retain_grad += r_grad
            total_2 += real_num
    else:
        for i, (data, label) in enumerate(tqdm(forget_loader)):
            model.zero_grad()
            real_num = data.shape[0]
            data = data.to(device)
            label = label.to(device)
            output = model(data)

            loss = criterion(output, label)
            f_grad = sam_grad(model, loss, args) * real_num
            forget_grad += f_grad
            total += real_num

        total_2 = 0
        for i, (data, label) in enumerate(tqdm(retain_grad_loader)):
            model.zero_grad()
            real_num = data.shape[0]
            data = data.to(device)
            label = label.to(device)
            output = model(data)

            loss = criterion(output, label)
            r_grad = sam_grad(model, loss, args) * real_num
            retain_grad += r_grad
            total_2 += real_num

    retain_grad *= total / ((total + total_2) * total_2)
    forget_grad /= total + total_2

    if args.imagenet_arch:
        perturb = woodfisher_im(
            model,
            retain_loader,
            device=device,
            criterion=criterion,
            v=forget_grad - retain_grad,
            args=args,
            model_path=model_path,
        )
    else:
        perturb = woodfisher(
            model,
            retain_loader,
            device=device,
            criterion=criterion,
            v=forget_grad - retain_grad,
            args=args,
            model_path=model_path,
        )
    apply_perturb(model, args.alpha * perturb, args, model_path=model_path)

    return model
