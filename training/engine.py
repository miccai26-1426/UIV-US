from collections import defaultdict

import numpy as np
import torch

from training.strategy import set_stage, step_lr, unwrap_model
from utils.evaluation import get_eval
from utils.generate_prompts import get_click_prompt
from utils.task_registry import get_primary_task, get_target_tensor_name, get_task_spec


def active_loader_cycles(loaders):
    ordered = [(task_name, loader) for task_name, loader in loaders.items() if loader is not None and len(loader) > 0]
    cycles = [(task_name, repeat_loader(loader)) for task_name, loader in ordered]
    return ordered, cycles


def repeat_loader(loader):
    """Repeat a loader without itertools.cycle caching every batch in RAM."""
    while True:
        yield from loader


def forward_and_loss(
    datapack,
    model,
    criterion,
    opt,
    phase: str,
):
    imgs = datapack["image"].to(dtype=torch.float32, device=opt.device)
    masks = datapack["mask"].to(dtype=torch.float32, device=opt.device)
    low_masks = datapack["low_mask"].to(dtype=torch.float32, device=opt.device)
    labels = datapack["label"].to(dtype=torch.float32, device=opt.device)
    task_name = get_primary_task(datapack["task"])
    task_spec = get_task_spec(task_name)
    if phase == "segmentation" and not task_spec.is_segmentation:
        raise ValueError(f"Classification task {task_name!r} reached the segmentation phase")
    if phase == "classification" and not task_spec.is_classification:
        raise ValueError(f"Segmentation task {task_name!r} reached the classification phase")
    dataset_names = datapack.get("dataset", [])
    use_roi = torch.tensor([name in ["BUS-BRA", "TN3K"] for name in dataset_names], device=opt.device, dtype=torch.bool)
    prompts = {
        "modality_prompt": datapack["modality_prompt"].to(device=opt.device),
        "mode_prompt": datapack["mode_prompt"].to(device=opt.device),
        "type_prompt": datapack["type_prompt"].to(device=opt.device),
        "position_prompt": datapack["position_prompt"].to(device=opt.device),
        "task_prompt": datapack["task_prompt"].to(device=opt.device),
    }
    model_kwargs = {
        "pt": get_click_prompt(datapack, opt),
        "prompts": prompts,
        "use_roi": use_roi,
    }
    if task_spec.is_video:
        time_steps = imgs.shape[1] if imgs.ndim == 5 else imgs.shape[0]
        model_kwargs["mask_valid"] = torch.ones((imgs.shape[0], time_steps), dtype=torch.bool, device=opt.device)
        model_kwargs["gt_masks"] = masks

    pred = model(imgs, **model_kwargs)
    pred["task"] = [task_name] * imgs.shape[0]
    pred["cls_target"] = labels
    pred["enable_prototype_loss"] = unwrap_model(model).enable_prototype_loss
    # Each stage optimizes its primary task loss while the other branch is frozen.
    pred["enable_auxiliary_losses"] = False
    pred["training_phase"] = phase

    target_name = get_target_tensor_name(task_name)
    target_tensor = low_masks if target_name == "low_mask" else masks
    loss = criterion(pred, target_tensor)
    return loss, pred, task_name


def train_round_robin(
    loaders,
    model,
    criterion,
    optimizer,
    args,
    opt,
    iter_num,
    max_iterations,
    phase,
):
    model.train()
    set_stage(model, phase)
    ordered_loaders, cycles = active_loader_cycles(loaders)
    if not cycles:
        return 0.0, iter_num, {}

    task_losses = defaultdict(list)
    steps_per_epoch = max(len(loader) for _, loader in ordered_loaders)

    for step_index in range(steps_per_epoch):
        for task_name, cycle in cycles:
            total_loss, _, _ = forward_and_loss(next(cycle), model, criterion, opt, phase=phase)
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            iter_num = step_lr(args, optimizer, iter_num, max_iterations)
            task_losses[task_name].append(float(total_loss.item()))

    mean_loss = float(np.mean([loss for losses in task_losses.values() for loss in losses])) if task_losses else 0.0
    per_task_mean = {task_name: float(np.mean(losses)) for task_name, losses in task_losses.items()}
    return mean_loss, iter_num, per_task_mean
def evaluate_loader_bundle(loaders, model, criterion, opt, args, stage_name: str, domain_name: str):
    records = []
    for task_name, loader in loaders.items():
        if loader is None or len(loader) == 0:
            continue
        summary = get_eval(loader, model, criterion=criterion, opt=opt, args=args)
        summary["stage"] = stage_name
        summary["domain"] = domain_name
        summary["task"] = task_name
        records.append(summary)
    return records
