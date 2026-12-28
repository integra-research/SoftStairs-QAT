"""Frozen DSQ image protocol from 5bae60f, independent of PR #12."""

import argparse
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from softstairs_qat import QuantizationConfig


ROOT = Path(__file__).resolve().parents[2]


DEIT_MODEL = "deit_small_patch16_224.fb_in1k"
DEIT_WEIGHTS = "deit_small_patch16_224-cd65a155.pth"
DEIT_SHA256 = "cd65a15597004d0ce19d7a9daef969903972db5b398e3a5febcd3c4df1d8f59f"


def make_deit(data_root, pretrained):
    import timm

    model = timm.create_model(DEIT_MODEL, pretrained=False)
    if pretrained:
        path = data_root / DEIT_WEIGHTS
        if hashlib.sha256(path.read_bytes()).hexdigest() != DEIT_SHA256:
            raise ValueError(f"Invalid DeiT checkpoint: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
    model.reset_classifier(101)
    return model


def make_model(pretrained):
    weights = models.Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.inception_v3(weights=weights, aux_logits=True, init_weights=False)
    model.fc = nn.Linear(model.fc.in_features, 100)
    model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, 100)
    return model


def make_loaders(args):
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    food = getattr(args, "deit_food101", False)
    size = 224 if food else 299
    train_transform = transforms.Compose([
        transforms.Resize((size, size)), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    eval_transform = models.Inception_V3_Weights.IMAGENET1K_V1.transforms(
        crop_size=size, resize_size=size,
    )
    if args.regularized:
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=7),
            transforms.ToTensor(), normalize,
        ])
    if args.smoke:
        training, validation, test = [
            datasets.FakeData(
                size=2, image_size=(3, 32, 32), num_classes=101 if food else 100,
                transform=transform, random_offset=offset,
            )
            for offset, transform in enumerate((train_transform, eval_transform, eval_transform))
        ]
        val_indices = []
    else:
        dataset = datasets.Food101 if food else datasets.CIFAR100
        source = dataset(args.data_root, download=args.download, transform=train_transform)
        targets = torch.tensor(source._labels if food else source.targets)
        generator = torch.Generator().manual_seed(args.split_seed)
        train_indices, val_indices = [], []
        for label in range(len(source.classes)):
            indices = (targets == label).nonzero(as_tuple=True)[0]
            indices = indices[torch.randperm(len(indices), generator=generator)].tolist()
            val_indices.extend(indices[:50])
            train_indices.extend(indices[50:])
        validation_source = dataset(args.data_root, transform=eval_transform)
        training = Subset(source, train_indices)
        validation = Subset(validation_source, val_indices)
        test_split = {"split": "test"} if food else {"train": False}
        test = dataset(args.data_root, transform=eval_transform, **test_split)
    batch_size = 2 if args.smoke else args.batch_size
    train_eval = None
    if args.sgd:
        if args.smoke:
            sample = datasets.FakeData(size=2, image_size=(3, 32, 32),
                                       num_classes=101 if food else 100, transform=eval_transform)
        else:
            rng = random.Random(args.split_seed)
            sample = Subset(validation_source, rng.sample(train_indices, min(5050, len(train_indices))))
        train_eval = DataLoader(sample, batch_size=batch_size, num_workers=args.workers,
                                generator=torch.Generator().manual_seed(args.split_seed))
    return (
        DataLoader(training, batch_size=batch_size, shuffle=True, drop_last=True,
                   num_workers=args.workers, generator=torch.Generator().manual_seed(args.seed)),
        DataLoader(validation, batch_size=batch_size, num_workers=args.workers),
        DataLoader(test, batch_size=batch_size, num_workers=args.workers),
        val_indices, train_eval,
    )


@torch.no_grad()
def evaluate(model, loader, device, log_batch=None):
    correct, count, loss = 0, 0, 0.0
    for batch, (images, labels) in enumerate(loader, 1):
        labels = labels.to(device)
        logits = model(images.to(device))
        batch_correct = (logits.argmax(dim=1) == labels).sum().item()
        batch_loss = F.cross_entropy(logits, labels, reduction="sum").item()
        correct += batch_correct
        loss += batch_loss
        count += len(labels)
        if log_batch is not None:
            log_batch(batch, batch_loss / len(labels), 100 * batch_correct / len(labels))
    return 100 * correct / count, loss / count


def evaluate_quantization(model, quantizer, loader, device, batch_logger):
    model.eval()
    if getattr(quantizer, "weight_fake_quant_only", False):
        quantizer.observe(False)
        accuracy, loss = evaluate(model, loader, device, batch_logger("fake_quant"))
        return {"accuracy_fake_quant": accuracy, "loss_fake_quant": loss}
    quantizer.activate_hooks()
    accuracy_ss, loss_ss = evaluate(model, loader, device, batch_logger('ss'))
    quantizer.fake_quantize()
    accuracy_fake_quant, loss_fake_quant = evaluate(model, loader, device, batch_logger('fake_quant'))
    return {
        "accuracy_ss": accuracy_ss,
        "accuracy_fake_quant": accuracy_fake_quant,
        "loss_ss": loss_ss,
        "loss_fake_quant": loss_fake_quant,
    }


def append_metric(path, record):
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(record) + "\n")


def evaluation_logger(path, split, epoch, step):
    def for_mode(mode):
        def log_batch(batch, loss, accuracy):
            append_metric(path, dict(split=split, mode=mode, epoch=epoch, step=step,
                                     batch=batch, loss=loss, accuracy=accuracy))
        return log_batch
    return for_mode


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def run(quantizer_class, entrypoint, label):
    parser = argparse.ArgumentParser(description=f"Image classification experiment: {label}")
    parser.add_argument("--deit-food101", action="store_true",
                        help="Use DeiT-S/16 and Food-101 with ImageNet weights in data-root")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--download", action="store_true", help="Download the selected dataset if missing")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--normalized-asymmetric", action="store_true",
                        help="Use normalized backward and asymmetric naive quantization")
    parser.add_argument("--sgd", action="store_true",
                        help="Use SGD without momentum or weight decay and log train-set evaluation")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--bits", type=int, choices=(2, 4), nargs="+", default=(2, 4),
        help="Run both bit widths by default or select a subset",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--t-start", type=float, default=0.5)
    parser.add_argument("--t-end", type=float, default=0.05)
    parser.add_argument("--t-tau", type=float, default=8.0)
    parser.add_argument("--smoke", action="store_true", help="One epoch on synthetic data without pretrained weights")
    parser.add_argument("--regularized", action="store_true",
                        help="Food-101 regularization and best validation FQ checkpoint")
    args = parser.parse_args()
    args.mode = getattr(args, "mode", "softstairs")
    if args.normalized_asymmetric:
        if args.mode != "softstairs":
            parser.error("--normalized-asymmetric requires SoftStairs")
        label = "normalized-asymmetric-" + label
    if args.sgd:
        label = "sgd-" + label
    if args.regularized:
        if not args.deit_food101 or args.mode != "softstairs" or entrypoint.parent.name not in ("BL", "EXP-DSQ"):
            parser.error("--regularized requires Food-101 SoftStairs or DSQ")
        label = "reg1-" + label
    args.theta_l1 = 0.0
    if not (0 < args.t_end <= args.t_start <= 0.5 and args.t_tau > 0):
        parser.error("require 0 < t-end <= t-start <= 0.5 and t-tau > 0")
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("require epochs >= 1 and batch-size >= 2")
    for bits in dict.fromkeys(args.bits):
        run_one(quantizer_class, entrypoint, label, args, bits)


def mean_absolute_theta(parameters, count):
    return sum(theta.abs().sum() for theta in parameters) / count



def regularized_lr(step, batches, epochs, peak):
    if step <= batches:
        return peak * (0.1 + 0.9 * step / batches)
    progress = (step - batches) / ((epochs - 1) * batches)
    return peak * (0.01 + 0.495 * (1 + math.cos(math.pi * progress)))


_Q_STATE = ("_t", "_f", "current_step", "_scales", "_zero_points", "_running_min", "_running_max")


def save_best(artifact, model, quantizer, epoch, accuracy):
    pending = artifact / "best.tmp"
    torch.save(dict(epoch=epoch, validation_fq=accuracy, model=model.state_dict(),
                    quantizer={k: getattr(quantizer, k) for k in _Q_STATE}), pending)
    pending.replace(artifact / "best.pt")


def restore_best(artifact, model, quantizer, device):
    state = torch.load(artifact / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    for key in _Q_STATE:
        setattr(quantizer, key, state["quantizer"][key])
    return state["epoch"]


def run_one(quantizer_class, entrypoint, label, args, bits):
    food = getattr(args, "deit_food101", False)
    if food:
        label = f"deit-s16-food101-{label}"
    regularization = f"-l1-{args.theta_l1:g}" if args.theta_l1 else ""
    run_id = f"{label}{regularization}-b{bits}-seed{args.seed}-{uuid4().hex[:8]}"
    if args.smoke:
        run_id = "smoke-" + run_id
    artifact = entrypoint.resolve().parent / "artifacts" / run_id
    artifact.mkdir(parents=True)
    metadata = dict(vars(args), bits=bits, data_root=str(args.data_root.resolve()), status="running",
                    hypothesis="EXP-DSQ", run_id=run_id, variant=label,
                    data="FakeData" if args.smoke else "CIFAR-100 torchvision standard splits",
                    pretrained=None if args.smoke else "IMAGENET1K_V1",
                    epochs=1 if args.smoke else args.epochs,
                    batch_size=2 if args.smoke else args.batch_size,
                    torch=str(torch.__version__), cuda=torch.version.cuda,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    if food:
        metadata.update(model=DEIT_MODEL, data="FakeData" if args.smoke else "Food-101",
                        pretrained=None if args.smoke else DEIT_WEIGHTS,
                        hypothesis=entrypoint.parent.name if entrypoint.parent.name.startswith("EXP-") else None)
    if args.regularized:
        metadata.update(protocol="reg1", weight_decay=0.05, label_smoothing=0.1,
                        lr_schedule="linear warmup 1 epoch then cosine to 1% of peak",
                        augmentation="RRC(224,0.6-1) flip RandAugment(2,7)",
                        selection="max validation accuracy_fake_quant, earliest tie")
    metadata["sources"] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__).resolve(), entrypoint.resolve())
    }
    source = "softstairs_qat/core/quantizer.py"
    metadata["sources"][source] = hashlib.sha256((ROOT / source).read_bytes()).hexdigest()
    write_json(artifact / "run.json", metadata)
    try:
        if args.smoke:
            torch.set_num_threads(2)
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        start = time.monotonic()
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            metadata["gpu"] = torch.cuda.get_device_name(device)
        metadata.update(precision="fp32", steps=0, optimizer="AdamW")
        metadata.setdefault("selection", "last epoch")
        if not food:
            metadata["model"] = "inception_v3"
        train, val, test, val_indices, train_eval = make_loaders(args)
        write_json(artifact / "split.json", {"validation_indices": val_indices})
        if food:
            model = make_deit(args.data_root, pretrained=not args.smoke).to(device)
        else:
            model = make_model(pretrained=not args.smoke).to(device)
        excluded = {name for name, module in model.named_modules()
                    if not isinstance(module, (nn.Conv2d, nn.Linear))}
        config = QuantizationConfig(
            type="naive", n_bits=bits, t_scheduler_strategy="exp",
            symmetric=not args.normalized_asymmetric, normalized=args.normalized_asymmetric,
            async_t_factor=1.0,
            per_row=True, code_warp=False, moving_average=True,
            t_start=args.t_start, t_end=args.t_end, t_tau=args.t_tau,
            n_steps=metadata["epochs"] * len(train),
        )
        metadata["quantizer"] = vars(config)
        write_json(artifact / "run.json", metadata)
        quantizer = quantizer_class(model, config, excluded_modules=excluded)
        if args.sgd:
            optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0, weight_decay=0)
            metadata.update(optimizer="sgd", momentum=0, weight_decay=0,
                            train_eval_size=len(train_eval.dataset))
            write_json(artifact / "run.json", metadata)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                          weight_decay=0.05 if args.regularized else 0.01)
        best_accuracy = -math.inf
        if hasattr(quantizer, "theta_statistics"):
            metadata["temperature_granularity"] = "per_weight"
            write_json(artifact / "run.json", metadata)

        theta_parameters = tuple(model.temperature_theta.values()) if hasattr(model, "temperature_theta") else ()
        theta_count = sum(theta.numel() for theta in theta_parameters)
        batch_log = artifact / "batch_metrics.jsonl"
        for epoch in range(1, metadata["epochs"] + 1):
            quantizer.activate_hooks()
            model.train()
            loss_sum, count, correct = 0.0, 0, 0
            task_loss_sum = theta_l1_sum = 0.0
            for batch, (images, labels) in enumerate(train, 1):
                labels = labels.to(device)
                if args.regularized:
                    step = (epoch - 1) * len(train) + batch
                    lr = regularized_lr(step, len(train), metadata["epochs"], args.lr)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                output = model(images.to(device))
                logits = output if food else output.logits
                task_loss = F.cross_entropy(logits, labels, label_smoothing=0.1 if args.regularized else 0.0)
                if not food:
                    task_loss = task_loss + 0.4 * F.cross_entropy(output.aux_logits, labels)
                loss = task_loss
                if theta_count:
                    with torch.set_grad_enabled(args.theta_l1 > 0):
                        theta_l1_loss = mean_absolute_theta(theta_parameters, theta_count)
                    if args.theta_l1:
                        loss = task_loss + args.theta_l1 * theta_l1_loss
                loss.backward()
                if args.smoke and hasattr(model, "temperature_theta"):
                    gradients = [theta.grad for theta in model.temperature_theta.values() if theta.grad is not None]
                    assert gradients and all(grad.isfinite().all() for grad in gradients)
                    assert any(grad.abs().max() > 0 for grad in gradients)
                optimizer.step()
                quantizer.step()
                batch_loss = loss.detach().item()
                if not math.isfinite(batch_loss):
                    raise FloatingPointError(batch_loss)
                batch_correct = (logits.detach().argmax(dim=1) == labels).sum().item()
                batch_accuracy = 100 * batch_correct / len(labels)
                correct += batch_correct
                loss_components = {"lr": lr} if args.regularized else {}
                if theta_count:
                    raw_l1 = theta_l1_loss.detach().item()
                    task = task_loss.detach().item()
                    task_loss_sum += task * len(labels)
                    theta_l1_sum += raw_l1 * len(labels)
                    loss_components = dict(task_loss=task, theta_l1_loss=raw_l1,
                                           theta_l1_penalty=args.theta_l1 * raw_l1)
                append_metric(batch_log, dict(
                    split="train", mode="fake_quant" if args.mode == "torch-qat" else "ss",
                    epoch=epoch, step=quantizer.current_step,
                    batch=batch, loss=batch_loss, accuracy=batch_accuracy, **loss_components,
                    **({"scheduled_temperature": quantizer.get_current_t()} if args.mode == "softstairs" else {}),
                ))
                loss_sum += batch_loss * len(labels)
                count += len(labels)
            train_metrics = {}
            if train_eval is not None:
                training_eval = evaluate_quantization(
                    model, quantizer, train_eval, device,
                    evaluation_logger(batch_log, "train_eval", epoch, quantizer.current_step),
                )
                train_metrics = {f"train_eval_{key}": value for key, value in training_eval.items()}
            validation = evaluate_quantization(
                model, quantizer, val, device,
                evaluation_logger(batch_log, "validation", epoch, quantizer.current_step),
            )
            record = {
                **train_metrics,
                "epoch": epoch, "train_loss": loss_sum / count,
                "train_accuracy": 100 * correct / count,
                "validation_accuracy": validation["accuracy_fake_quant"],
                "accuracy_fake_quant": validation["accuracy_fake_quant"],
                "validation_loss_fake_quant": validation["loss_fake_quant"],
            }
            if args.mode == "softstairs":
                record.update({
                    "accuracy_ss": validation["accuracy_ss"],
                    "validation_loss_ss": validation["loss_ss"],
                    **quantizer.estimate_quantization_errors(),
                    "scheduled_temperature": quantizer.get_current_t(),
                    "effective_temperature": float(torch.as_tensor(quantizer.t).detach()),
                })
            if theta_count:
                record.update(train_task_loss=task_loss_sum / count,
                              train_theta_l1_loss=theta_l1_sum / count,
                              train_theta_l1_penalty=args.theta_l1 * theta_l1_sum / count)
                distribution = quantizer.theta_statistics(epoch)
                record["effective_temperature"] = distribution["effective_temperature_mean"]
                append_metric(artifact / "theta_metrics.jsonl", distribution)
            if args.regularized:
                record["lr"] = lr
                if record["accuracy_fake_quant"] > best_accuracy:
                    best_accuracy = record["accuracy_fake_quant"]
                    save_best(artifact, model, quantizer, epoch, best_accuracy)
                    metadata.update(best_epoch=epoch, best_val_fq=best_accuracy)
                    write_json(artifact / "run.json", metadata)
            if food and (bits == 4 or args.regularized) and args.mode == "softstairs" and entrypoint.parent.name in ("BL", "EXP-DSQ"):
                from weight_stats import weight_snapshot
                append_metric(artifact / "weight_stats.jsonl", weight_snapshot(quantizer, epoch))
            if not all(math.isfinite(v) for v in record.values()):
                raise FloatingPointError(record)
            metadata.update(steps=quantizer.current_step, seconds=time.monotonic() - start,
                            optimizer_state_bytes=sum(v.numel() * v.element_size()
                                                      for state in optimizer.state.values()
                                                      for v in state.values() if torch.is_tensor(v)))
            if device.type == "cuda":
                metadata["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
            write_json(artifact / "run.json", metadata)
            append_metric(artifact / "metrics.jsonl", record)
            print(record, flush=True)

        if args.regularized:
            epoch = restore_best(artifact, model, quantizer, device)
        test_metrics = evaluate_quantization(
            model, quantizer, test, device,
            evaluation_logger(batch_log, "test", epoch, quantizer.current_step),
        )
        write_json(artifact / "test.json", {
            **({"selected_epoch": epoch} if args.regularized else {}),
            "top1_accuracy_percent": test_metrics["accuracy_fake_quant"],
            **({"accuracy_ss": test_metrics["accuracy_ss"]} if args.mode == "softstairs" else {}),
            "accuracy_fake_quant": test_metrics["accuracy_fake_quant"],
        })
        metadata.update(status="completed", seconds=time.monotonic() - start)
        if device.type == "cuda":
            metadata["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    except BaseException as error:
        metadata["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        metadata["error"] = repr(error)
        raise
    finally:
        write_json(artifact / "run.json", metadata)
