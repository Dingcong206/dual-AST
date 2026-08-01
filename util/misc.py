import os
import json
import math
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim


# ==========================================================
# Learning-rate utilities
# ==========================================================
def _get_scheduled_base_lr(args, epoch):
    """
    计算当前epoch的基础学习率。

    每个参数组的实际学习率为：
        base_lr * lr_scale
    """
    lr = args.learning_rate

    if args.cosine:
        eta_min = lr * (args.lr_decay_rate ** 3)
        lr = eta_min + (lr - eta_min) * (
            1 + math.cos(math.pi * epoch / args.epochs)
        ) / 2
    else:
        steps = np.sum(
            epoch > np.asarray(args.lr_decay_epochs)
        )
        if steps > 0:
            lr = lr * (
                args.lr_decay_rate ** steps
            )

    return lr


def _apply_group_learning_rates(
    optimizer,
    base_lr,
):
    """
    为不同参数组应用学习率倍率。

    普通模型没有lr_scale时，默认倍率为1。
    """
    for param_group in optimizer.param_groups:
        lr_scale = param_group.get(
            "lr_scale",
            1.0,
        )
        param_group["lr"] = base_lr * lr_scale


def adjust_learning_rate(
    args,
    optimizer,
    epoch,
):
    base_lr = _get_scheduled_base_lr(
        args,
        epoch,
    )

    _apply_group_learning_rates(
        optimizer,
        base_lr,
    )


def adjust_lr_wd(
    args,
    optimizer,
    epoch,
):
    base_lr = _get_scheduled_base_lr(
        args,
        epoch,
    )

    wd = args.weight_decay

    if getattr(args, "wd_scheduler", False):
        wd_min = args.weight_decay_end
        wd = wd_min + (wd - wd_min) * (
            1
            + math.cos(
                math.pi * epoch / args.epochs
            )
        ) / 2

    for index, param_group in enumerate(
        optimizer.param_groups
    ):
        lr_scale = param_group.get(
            "lr_scale",
            1.0,
        )

        param_group["lr"] = (
            base_lr * lr_scale
        )

        if index == 0:
            param_group["weight_decay"] = wd


def warmup_learning_rate(
    args,
    epoch,
    batch_id,
    total_batches,
    optimizer,
):
    if args.warm and epoch <= args.warm_epochs:
        progress = (
            batch_id
            + (epoch - 1) * total_batches
        ) / (
            args.warm_epochs * total_batches
        )

        base_lr = (
            args.warmup_from
            + progress
            * (
                args.warmup_to
                - args.warmup_from
            )
        )

        _apply_group_learning_rates(
            optimizer,
            base_lr,
        )


# ==========================================================
# Optimizer
# ==========================================================
def set_optimizer(
    args,
    optim_params=None,
    model=None,
):
    if model is not None:
        optim_params = model.parameters()

    optimizer_name = args.optimizer.lower()

    if optimizer_name == "sgd":
        optimizer = optim.SGD(
            optim_params,
            lr=args.learning_rate,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

    elif optimizer_name == "adam":
        optimizer = optim.Adam(
            optim_params,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

    elif optimizer_name == "adamw":
        optimizer = optim.AdamW(
            optim_params,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

    else:
        raise ValueError(
            "Unsupported optimizer: "
            f"{args.optimizer}. "
            "Available: sgd, adam, adamw"
        )

    return optimizer


# ==========================================================
# Moving average
# ==========================================================
class MA:
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_average(
        self,
        old,
        new,
    ):
        if old is None:
            return new

        return (
            old * self.beta
            + (1 - self.beta) * new
        )


def update_moving_average(
    ma_beta,
    current_model,
    ma_ckpt,
):
    ma_updater = MA(ma_beta)
    new_state_dict = {}

    for (
        key_current,
        current_params,
    ), (
        key_ma,
        ma_params,
    ) in zip(
        current_model.state_dict().items(),
        ma_ckpt.items(),
    ):
        assert key_current == key_ma

        old_weight = ma_params.data
        updated_weight = current_params.data

        new_state_dict[key_current] = (
            ma_updater.update_average(
                old_weight,
                updated_weight,
            )
        )

    current_model.load_state_dict(
        new_state_dict
    )

    return current_model


# ==========================================================
# Evaluation utilities
# ==========================================================
class AverageMeter:
    """Computes and stores average and current values."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(
        self,
        val,
        n=1,
    ):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(
    output,
    target,
    topk=(1,),
):
    """
    Computes accuracy over the top-k predictions.
    """
    with torch.no_grad():
        n_cls = output.shape[1]

        valid_topk = [
            k
            for k in topk
            if k <= n_cls
        ]

        maxk = max(valid_topk)
        batch_size = target.size(0)

        _, prediction = output.topk(
            maxk,
            1,
            True,
            True,
        )

        prediction = prediction.t()

        correct = prediction.eq(
            target.view(1, -1).expand_as(
                prediction
            )
        )

        results = []

        for k in topk:
            if k in valid_topk:
                correct_k = (
                    correct[:k]
                    .reshape(-1)
                    .float()
                    .sum(
                        0,
                        keepdim=True,
                    )
                )

                results.append(
                    correct_k.mul_(
                        100.0 / batch_size
                    )
                )
            else:
                results.append(
                    torch.tensor([0.0])
                )

        return results, batch_size


def save_model(
    model,
    optimizer,
    args,
    epoch,
    save_file,
    classifier,
):
    print("==> Saving...")

    state = {
        "args": args,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "classifier": classifier.state_dict(),
    }

    torch.save(
        state,
        save_file,
    )

    del state


def update_json(
    exp_name,
    acc,
    path="./save/results.json",
):
    acc = [
        round(value, 2)
        for value in acc
    ]

    if not os.path.exists(path):
        with open(path, "w") as file:
            json.dump({}, file)

    with open(
        path,
        "r",
        encoding="UTF-8",
    ) as file:
        result_dict = json.load(file)
        result_dict[exp_name] = acc

    with open(path, "w") as file:
        json.dump(
            result_dict,
            file,
        )

    print(
        "best Score: {} (sp, se, sc)".format(
            acc
        )
    )

    print(
        "results updated to %s" % path
    )
