"""Shared CIFAR-100 protocol for the two baselines and EXP-LSQ."""

import argparse
import hashlib
import json
import math
import random
import subprocess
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


def make_model(pretrained):
    weights = models.Inception_V3_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.inception_v3(weights=weights, aux_logits=True, init_weights=False)
    model.fc = nn.Linear(model.fc.in_features, 100)
    model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, 100)
    return model


def make_loaders(args):
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_transform = transforms.Compose([
        transforms.Resize((299, 299)), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    eval_transform = models.Inception_V3_Weights.IMAGENET1K_V1.transforms(
        crop_size=299, resize_size=299,
    )
    if args.smoke:
        training, validation, test = [
            datasets.FakeData(
                size=2, image_size=(3, 32, 32), num_classes=100,
                transform=transform, random_offset=offset,
            )
            for offset, transform in enumerate((train_transform, eval_transform, eval_transform))
        ]
        val_indices = []
    else:
        source = datasets.CIFAR100(args.data_root, download=args.download, transform=train_transform)
        targets = torch.tensor(source.targets)
        generator = torch.Generator().manual_seed(args.split_seed)
        train_indices, val_indices = [], []
        for label in range(100):
            indices = (targets == label).nonzero(as_tuple=True)[0]
            indices = indices[torch.randperm(len(indices), generator=generator)].tolist()
            val_indices.extend(indices[:50])
            train_indices.extend(indices[50:])
        validation_source = datasets.CIFAR100(args.data_root, transform=eval_transform)
        training = Subset(source, train_indices)
        validation = Subset(validation_source, val_indices)
        test = datasets.CIFAR100(args.data_root, train=False, transform=eval_transform)
    batch_size = 2 if args.smoke else args.batch_size
    return (
        DataLoader(training, batch_size=batch_size, shuffle=True, drop_last=True,
                   num_workers=args.workers, generator=torch.Generator().manual_seed(args.seed)),
        DataLoader(validation, batch_size=batch_size, num_workers=args.workers),
        DataLoader(test, batch_size=batch_size, num_workers=args.workers),
        val_indices,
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


def run(quantizer_class, entrypoint, label, *, supports_theta_l1=False, baseline=False):
    parser = argparse.ArgumentParser(description=f"CIFAR-100 Inception V3 experiment: {label}")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--download", action="store_true", help="Download CIFAR-100 if missing")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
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
    if baseline:
        parser.add_argument("--mode", choices=("softstairs", "torch-qat"), default="softstairs")
    if supports_theta_l1:
        parser.add_argument("--theta-l1", type=float, default=0.0, help="Weight of mean absolute theta")
    args = parser.parse_args()
    args.mode = getattr(args, "mode", "softstairs")
    if args.mode == "torch-qat":
        label = "torch-qat"
    args.theta_l1 = getattr(args, "theta_l1", 0.0)
    if not math.isfinite(args.theta_l1) or args.theta_l1 < 0:
        parser.error("--theta-l1 must be finite and nonnegative")
    if not (0 < args.t_end <= args.t_start <= 0.5 and args.t_tau > 0):
        parser.error("require 0 < t-end <= t-start <= 0.5 and t-tau > 0")
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("require epochs >= 1 and batch-size >= 2")
    for bits in dict.fromkeys(args.bits):
        run_one(quantizer_class, entrypoint, label, args, bits)


def mean_absolute_theta(parameters, count):
    return sum(theta.abs().sum() for theta in parameters) / count



def run_one(quantizer_class, entrypoint, label, args, bits):
    regularization = f"-l1-{args.theta_l1:g}" if args.theta_l1 else ""
    run_id = f"{label}{regularization}-b{bits}-seed{args.seed}-{uuid4().hex[:8]}"
    artifact = entrypoint.resolve().parent / "artifacts" / run_id
    artifact.mkdir(parents=True)
    metadata = dict(vars(args), bits=bits, data_root=str(args.data_root.resolve()), status="running",
                    hypothesis="EXP-LSQ" if entrypoint.parent.name == "EXP-LSQ" else None, run_id=run_id, variant=label,
                    data="FakeData" if args.smoke else "CIFAR-100 torchvision standard splits",
                    pretrained=None if args.smoke else "IMAGENET1K_V1",
                    epochs=1 if args.smoke else args.epochs,
                    batch_size=2 if args.smoke else args.batch_size,
                    torch=str(torch.__version__), cuda=torch.version.cuda,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    metadata["sources"] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__).resolve(), entrypoint.resolve())
    }
    source = "experiments/BL/torch_qat.py" if args.mode == "torch-qat" else "softstairs_qat/core/quantizer.py"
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
        device = torch.device(args.device)
        train, val, test, val_indices = make_loaders(args)
        write_json(artifact / "split.json", {"validation_indices": val_indices})
        model = make_model(pretrained=not args.smoke).to(device)
        if args.mode == "torch-qat":
            from experiments.BL.torch_qat import TorchWeightQAT

            quantizer = TorchWeightQAT(model, bits)
            metadata["quantizer"] = dict(type="torch_weight_fake_quant", n_bits=bits,
                                         per_channel=True, quant_min=quantizer.qmin,
                                         quant_max=quantizer.qmax)
            write_json(artifact / "run.json", metadata)
        else:
            excluded = {name for name, module in model.named_modules()
                        if not isinstance(module, (nn.Conv2d, nn.Linear))}
            config = QuantizationConfig(
                type="naive", n_bits=bits, symmetric=True, t_scheduler_strategy="exp",
                per_row=True, code_warp=False, moving_average=True,
                t_start=args.t_start, t_end=args.t_end, t_tau=args.t_tau,
                n_steps=metadata["epochs"] * len(train),
            )
            metadata["quantizer"] = vars(config)
            write_json(artifact / "run.json", metadata)
            quantizer = quantizer_class(model, config, excluded_modules=excluded)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        if hasattr(quantizer, "theta_statistics"):
            metadata["temperature_granularity"] = "per_weight"
            write_json(artifact / "run.json", metadata)

        theta_parameters = tuple(model.temperature_theta.values()) if hasattr(model, "temperature_theta") else ()
        theta_count = sum(theta.numel() for theta in theta_parameters)
        batch_log = artifact / "batch_metrics.jsonl"
        for epoch in range(1, metadata["epochs"] + 1):
            if args.mode == "torch-qat":
                quantizer.observe(True)
            else:
                quantizer.activate_hooks()
            model.train()
            loss_sum, count, correct = 0.0, 0, 0
            task_loss_sum = theta_l1_sum = 0.0
            for batch, (images, labels) in enumerate(train, 1):
                labels = labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                output = model(images.to(device))
                task_loss = F.cross_entropy(output.logits, labels) + 0.4 * F.cross_entropy(output.aux_logits, labels)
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
                batch_correct = (output.logits.detach().argmax(dim=1) == labels).sum().item()
                batch_accuracy = 100 * batch_correct / len(labels)
                correct += batch_correct
                loss_components = {}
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
            validation = evaluate_quantization(
                model, quantizer, val, device,
                evaluation_logger(batch_log, "validation", epoch, quantizer.current_step),
            )
            record = {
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
            append_metric(artifact / "metrics.jsonl", record)
            print(record, flush=True)

        test_metrics = evaluate_quantization(
            model, quantizer, test, device,
            evaluation_logger(batch_log, "test", epoch, quantizer.current_step),
        )
        write_json(artifact / "test.json", {
            "top1_accuracy_percent": test_metrics["accuracy_fake_quant"],
            **({"accuracy_ss": test_metrics["accuracy_ss"]} if args.mode == "softstairs" else {}),
            "accuracy_fake_quant": test_metrics["accuracy_fake_quant"],
        })
        metadata["status"] = "completed"
    except BaseException as error:
        metadata["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        metadata["error"] = repr(error)
        raise
    finally:
        write_json(artifact / "run.json", metadata)
