"""Обучение модели и замер скорости обучения.

Полное обучение: python train.py --device mps --data memory --epochs 12 --out models/q1_resnet18
Замер скорости:  python train.py --device mps --data onthefly --steps 150 --warmup 25 --bench-out run.json
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import config
import generate
import models

BASE_LR = 1e-3
BASE_BATCH = 64


# ---------- устройство и память ----------

def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def rss_peak_mb():
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / 2**20 if sys.platform == "darwin" else peak / 2**10, 1)


class MemoryTracker:
    """Пик памяти устройства: на MPS опрос после шагов, на CUDA счётчики torch."""

    def __init__(self, device):
        self.device = device
        self.peak_allocated = 0
        self.peak_driver = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def poll(self):
        if self.device.type == "mps":
            self.peak_allocated = max(self.peak_allocated, torch.mps.current_allocated_memory())
            self.peak_driver = max(self.peak_driver, torch.mps.driver_allocated_memory())

    def result(self):
        if self.device.type == "cuda":
            return {"device_mem_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                    "device_mem_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1)}
        if self.device.type == "mps":
            return {"device_mem_peak_mb": round(self.peak_allocated / 2**20, 1),
                    "device_mem_reserved_mb": round(self.peak_driver / 2**20, 1)}
        return {"device_mem_peak_mb": None, "device_mem_reserved_mb": None}


class EnergyMeter:
    """Энергия видеокарты NVIDIA по счётчику NVML (только CUDA), в джоулях."""

    def __init__(self, device):
        self.handle = None
        if device.type == "cuda":
            try:
                import pynvml
                pynvml.nvmlInit()
                self.nvml = pynvml
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(device.index or 0)
            except Exception:
                self.handle = None

    def read(self):
        if self.handle is None:
            return None
        try:
            return self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000.0
        except Exception:
            return None


def append_timeline(path, stand, kind, label, start, end, images):
    """Строка журнала времени замеров: по нему power_parse.py считает энергию."""
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["stand", "kind", "label", "start", "end", "images"])
        writer.writerow([stand, kind, label, "%.3f" % start, "%.3f" % end, images])


# ---------- данные ----------

def normalize(x):
    return (x - config.PIXEL_MEAN) / config.PIXEL_STD


class PageDataset(Dataset):
    """Страницы генерируются на лету из тех же seed, что и сохранённые выборки.

    Перевод во float, аугментация и нормализация выполняются здесь же, на CPU.
    """

    def __init__(self, split="train", per_class=None, augment=True):
        self.split = split
        self.size = generate.split_size(split, per_class)
        self.augment = augment

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        img, label, _, _ = generate.sample(self.split, index)
        x = img.astype(np.float32) / 255.0
        if self.augment:
            dy, dx = np.random.randint(-4, 5, 2)
            x = np.roll(x, (dy, dx), (0, 1)) + np.float32(np.random.uniform(-0.05, 0.05))
        return torch.from_numpy(normalize(x))[None], label


def rescale_images(x, scale):
    """Уменьшение изображений uint8 со сглаживанием (для проверки пониженного разрешения)."""
    from PIL import Image
    h, w = round(config.IMG_H * scale), round(config.IMG_W * scale)
    out = np.empty((len(x), h, w), np.uint8)
    for i in range(len(x)):
        out[i] = np.asarray(Image.fromarray(np.asarray(x[i])).resize((w, h), Image.LANCZOS))
    return out


def load_split(split, data_dir=config.DATA_DIR, limit=None, scale=1.0):
    x = np.load(os.path.join(data_dir, "%s_x.npy" % split), mmap_mode="r")
    y = np.load(os.path.join(data_dir, "%s_y.npy" % split))
    if limit:
        x, y = x[:limit], y[:limit]
    x = rescale_images(x, scale) if scale != 1.0 else np.array(x)
    return torch.from_numpy(x), torch.from_numpy(np.array(y))


def prepare_on_device(x_u8, device, augment):
    """uint8 [B, H, W] -> нормализованный float [B, 1, H, W] на устройстве."""
    x = x_u8.to(device, non_blocking=True).unsqueeze(1).float().div_(255.0)
    if augment:
        shift = torch.randint(-4, 5, (2,)).tolist()
        x = torch.roll(x, shifts=shift, dims=(2, 3))
        x = x + (torch.rand(x.shape[0], 1, 1, 1, device=device) - 0.5) * 0.1
    return normalize(x)


def onthefly_batches(args, device):
    dataset = PageDataset("train", args.per_class, augment=True)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, drop_last=True,
                        num_workers=args.workers, persistent_workers=args.workers > 0,
                        pin_memory=device.type == "cuda", prefetch_factor=4 if args.workers > 0 else None)
    non_blocking = device.type == "cuda"
    while True:
        for x, y in loader:
            yield x.to(device, non_blocking=non_blocking), y.to(device, non_blocking=non_blocking)


def memory_batches(args, device, x_train, y_train):
    """Пакеты из набора в памяти: перевод во float и аугментация на устройстве."""
    if args.data_on_device:
        x_train, y_train = x_train.to(device), y_train.to(device)
    n = len(x_train)
    if n < args.batch:
        raise ValueError("в обучающей выборке %d изображений, меньше пакета %d" % (n, args.batch))
    gen = torch.Generator().manual_seed(args.seed)
    pin = device.type == "cuda" and not args.data_on_device
    while True:
        perm = torch.randperm(n, generator=gen)
        if args.data_on_device:
            perm = perm.to(device)
        for i in range(0, n - args.batch + 1, args.batch):
            idx = perm[i:i + args.batch]
            xb, yb = x_train[idx], y_train[idx]
            if pin:
                xb, yb = xb.pin_memory(), yb.pin_memory()
            yield prepare_on_device(xb, device, True), yb.to(device, non_blocking=True)


def batches_per_epoch(args):
    return generate.split_size("train", args.per_class) // args.batch


# ---------- обучение ----------

def make_lr_lambda(total_steps, warmup_share=0.05):
    warmup = max(1, int(total_steps * warmup_share))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return factor


def build_training(args, device, total_steps):
    torch.manual_seed(args.seed)
    model = models.build_model(args.model).to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    lr = BASE_LR * math.sqrt(args.batch / BASE_BATCH)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, make_lr_lambda(total_steps))
    amp_dtype = {"off": None, "fp16": torch.float16, "bf16": torch.bfloat16}[args.amp]
    scaler = None
    scaler_note = "нет"
    if args.amp == "fp16":
        try:
            scaler = torch.amp.GradScaler(device.type)
            scaler_note = "GradScaler(%s)" % device.type
        except Exception as e:
            scaler_note = "без масштабирования: %s" % str(e)[:150]
    step_model = torch.compile(model) if args.compile else model
    if device.type == "cuda" and args.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True
    return model, step_model, optimizer, scheduler, amp_dtype, scaler, scaler_note, lr


class Trainer:
    def __init__(self, args, device, total_steps):
        (self.model, self.step_model, self.optimizer, self.scheduler, self.amp_dtype,
         self.scaler, self.scaler_note, self.lr) = build_training(args, device, total_steps)
        self.args = args
        self.device = device
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.skipped = torch.zeros((), dtype=torch.int64, device=device)
        self.nonfinite = torch.zeros((), dtype=torch.int64, device=device)
        self.loss_sum = torch.zeros((), dtype=torch.float32, device=device)
        self.loss_count = 0

    def step(self, x, y):
        args = self.args
        if args.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        self.optimizer.zero_grad(set_to_none=not args.sync_every_step)
        if self.amp_dtype is not None:
            with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype):
                loss = self.loss_fn(self.step_model(x), y)
        else:
            loss = self.loss_fn(self.step_model(x), y)
        if self.scaler is not None:
            prev = getattr(self.scaler, "_scale", None)
            prev = prev.clone() if prev is not None else None
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if prev is not None:
                self.skipped += (self.scaler._scale < prev).to(torch.int64)
        else:
            loss.backward()
            self.optimizer.step()
        self.scheduler.step()
        loss = loss.detach().float()
        self.nonfinite += (~torch.isfinite(loss)).to(torch.int64)
        if args.sync_every_step:
            value = loss.item()
            self.loss_sum += value
        else:
            self.loss_sum += loss
        self.loss_count += 1

    def pop_loss(self):
        value = (self.loss_sum / max(1, self.loss_count)).item()
        self.loss_sum.zero_()
        self.loss_count = 0
        return value

    def counters(self):
        scale = None
        if self.scaler is not None and getattr(self.scaler, "_scale", None) is not None:
            scale = float(self.scaler.get_scale())
        return {"skipped_steps": int(self.skipped.item()), "nonfinite_loss": int(self.nonfinite.item()),
                "grad_scale": scale}


def make_batches(args, device):
    if args.data == "onthefly":
        return onthefly_batches(args, device)
    x_train, y_train = load_split("train", args.data_dir, generate.split_size("train", args.per_class),
                                  args.input_scale)
    return memory_batches(args, device, x_train, y_train)


# ---------- оценка ----------

@torch.no_grad()
def predict(model, x_u8, device, batch=256, channels_last=False):
    model.eval()
    logits = []
    for i in range(0, len(x_u8), batch):
        x = prepare_on_device(x_u8[i:i + batch], device, False)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        logits.append(model(x).float().cpu())
    model.train()
    return torch.cat(logits).numpy()


def classification_metrics(y_true, y_pred, num_classes=config.NUM_CLASSES):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
    precision = cm.diagonal() / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {"accuracy": float((y_true == y_pred).mean()), "macro_f1": float(f1.mean()),
            "recall": {config.CLASSES[i]: float(recall[i]) for i in range(num_classes)},
            "confusion": cm.tolist()}


# ---------- замер скорости ----------

def run_bench(args):
    device = pick_device(args.device)
    if device.type == "cpu" and args.threads:
        torch.set_num_threads(args.threads)
    total = args.warmup + args.steps
    trainer = Trainer(args, device, total)
    memory = MemoryTracker(device)
    batches = make_batches(args, device)
    windows = []
    for _ in range(args.warmup):
        x, y = next(batches)
        trainer.step(x, y)
        memory.poll()
    sync(device)
    per_window = args.steps // args.windows
    energy = EnergyMeter(device)
    energy_start = energy.read()
    measure_start = time.time()
    for w in range(args.windows):
        data_time = 0.0
        sync(device)
        t0 = time.perf_counter()
        for _ in range(per_window):
            t_data = time.perf_counter()
            x, y = next(batches)
            data_time += time.perf_counter() - t_data
            trainer.step(x, y)
            memory.poll()
        sync(device)
        elapsed = time.perf_counter() - t0
        windows.append({"seconds": elapsed, "images": per_window * args.batch,
                        "images_per_sec": per_window * args.batch / elapsed,
                        "ms_per_step": 1000 * elapsed / per_window, "data_wait_share": data_time / elapsed})
    measure_end = time.time()
    energy_end = energy.read()
    result = {
        "status": "ok", "device": device.type, "model": args.model, "data": args.data,
        "workers": args.workers, "batch": args.batch, "amp": args.amp, "channels_last": args.channels_last,
        "compile": args.compile, "sync_every_step": args.sync_every_step, "data_on_device": args.data_on_device,
        "cudnn_benchmark": args.cudnn_benchmark, "lr": trainer.lr, "scaler": trainer.scaler_note,
        "warmup": args.warmup, "steps": per_window * args.windows, "windows": windows,
        "images_per_sec": float(np.median([w["images_per_sec"] for w in windows])),
        "ms_per_step": float(np.median([w["ms_per_step"] for w in windows])),
        "data_wait_share": float(np.median([w["data_wait_share"] for w in windows])),
        "window_start": measure_start, "window_end": measure_end, "last_loss": trainer.pop_loss(),
        "rss_peak_mb": rss_peak_mb(),
    }
    result.update(memory.result())
    result.update(trainer.counters())
    if energy_start is not None and energy_end is not None:
        images = per_window * args.windows * args.batch
        result["gpu_energy_j"] = round(energy_end - energy_start, 2)
        result["j_per_1000_images"] = round((energy_end - energy_start) / images * 1000, 3)
    return result


# ---------- полное обучение ----------

def fit(args):
    device = pick_device(args.device)
    os.makedirs(args.out, exist_ok=True)
    steps_per_epoch = batches_per_epoch(args)
    total = steps_per_epoch * args.epochs
    trainer = Trainer(args, device, total)
    memory = MemoryTracker(device)
    batches = make_batches(args, device)
    x_val, y_val = load_split("val", args.data_dir, scale=args.input_scale)
    x_test, y_test = load_split("test", args.data_dir, scale=args.input_scale)
    log_path = os.path.join(args.out, "train_log.csv")
    loss_path = os.path.join(args.out, "loss_log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_accuracy", "val_macro_f1", "epoch_sec",
                                "images_per_sec", "data_wait_share", "lr", "skipped_steps", "nonfinite_loss",
                                "grad_scale", "time_end"])
    with open(loss_path, "w", newline="") as f:
        csv.writer(f).writerow(["step", "loss"])
    step = 0
    train_start = time.time()
    for epoch in range(1, args.epochs + 1):
        sync(device)
        t0 = time.perf_counter()
        data_time = 0.0
        epoch_loss = []
        for _ in range(steps_per_epoch):
            t_data = time.perf_counter()
            x, y = next(batches)
            data_time += time.perf_counter() - t_data
            trainer.step(x, y)
            step += 1
            if step % 50 == 0:
                value = trainer.pop_loss()
                epoch_loss.append(value)
                memory.poll()
                with open(loss_path, "a", newline="") as f:
                    csv.writer(f).writerow([step, round(value, 5)])
        sync(device)
        elapsed = time.perf_counter() - t0
        if trainer.loss_count:
            epoch_loss.append(trainer.pop_loss())
        val_pred = predict(trainer.model, x_val, device, batch=args.eval_batch,
                           channels_last=args.channels_last).argmax(1)
        val = classification_metrics(y_val.numpy(), val_pred)
        counters = trainer.counters()
        row = [epoch, round(float(np.mean(epoch_loss)), 5), round(val["accuracy"], 5), round(val["macro_f1"], 5),
               round(elapsed, 2), round(steps_per_epoch * args.batch / elapsed, 1), round(data_time / elapsed, 4),
               trainer.scheduler.get_last_lr()[0], counters["skipped_steps"], counters["nonfinite_loss"],
               counters["grad_scale"], round(time.time(), 2)]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print("эпоха %d: потери %.4f, точность на проверке %.4f, %.1f с, %.0f изобр./с"
              % (epoch, row[1], row[2], elapsed, row[5]), flush=True)
    train_seconds = time.time() - train_start
    logits = predict(trainer.model, x_test, device, batch=args.eval_batch, channels_last=args.channels_last)
    test = classification_metrics(y_test.numpy(), logits.argmax(1))
    np.save(os.path.join(args.out, "test_logits.npy"), logits.astype(np.float32))
    checkpoint = {"model": args.model, "state_dict": {k: v.detach().cpu() for k, v in trainer.model.state_dict().items()},
                  "args": vars(args),
                  "img_size": (round(config.IMG_H * args.input_scale), round(config.IMG_W * args.input_scale)),
                  "pixel_mean": config.PIXEL_MEAN, "pixel_std": config.PIXEL_STD}
    torch.save(checkpoint, os.path.join(args.out, "model.pt"))
    summary = {"model": args.model, "device": device.type, "epochs": args.epochs, "batch": args.batch,
               "input_scale": args.input_scale, "data_on_device": args.data_on_device,
               "amp": args.amp, "channels_last": args.channels_last, "compile": args.compile, "lr": trainer.lr,
               "seed": args.seed, "scaler": trainer.scaler_note, "train_seconds": round(train_seconds, 1),
               "test": test, "rss_peak_mb": rss_peak_mb(), "params": models.count_parameters(trainer.model)}
    summary.update(memory.result())
    summary.update(trainer.counters())
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("тест: точность %.4f, macro-F1 %.4f, обучение %.0f с" % (test["accuracy"], test["macro_f1"], train_seconds))
    return summary


def build_parser():
    p = argparse.ArgumentParser(description="Обучение классификатора дефектов печати")
    p.add_argument("--device", default=None, help="cpu, mps или cuda (по умолчанию лучший доступный)")
    p.add_argument("--data", choices=["onthefly", "memory"], default="memory")
    p.add_argument("--data-dir", default=config.DATA_DIR)
    p.add_argument("--data-on-device", action="store_true", help="весь набор uint8 сразу на устройстве")
    p.add_argument("--per-class", type=int, default=None, help="размер обучающей выборки на класс")
    p.add_argument("--workers", type=int, default=0, help="процессы загрузки (режим onthefly)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--eval-batch", type=int, default=256, help="пакет при проверке на val и test")
    p.add_argument("--amp", choices=["off", "fp16", "bf16"], default="off")
    p.add_argument("--channels-last", action="store_true")
    p.add_argument("--cudnn-benchmark", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--sync-every-step", action="store_true", help="loss.item() и синхронизация на каждом шаге")
    p.add_argument("--model", choices=models.MODEL_NAMES, default="resnet18")
    p.add_argument("--input-scale", type=float, default=1.0, help="доля рабочего разрешения (режим memory)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--steps", type=int, default=None, help="число замеряемых шагов (режим замера)")
    p.add_argument("--warmup", type=int, default=25)
    p.add_argument("--windows", type=int, default=3)
    p.add_argument("--threads", type=int, default=None, help="потоки CPU")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=os.path.join(config.MODELS_DIR, "resnet18"))
    p.add_argument("--bench-out", default=None, help="JSON с результатом замера скорости")
    return p


def main():
    args = build_parser().parse_args()
    if args.steps:
        try:
            result = run_bench(args)
        except Exception as e:
            result = {"status": "error", "error": ("%s: %s" % (type(e).__name__, e))[:800]}
        text = json.dumps(result, ensure_ascii=False, indent=2)
        if args.bench_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.bench_out)), exist_ok=True)
            with open(args.bench_out, "w", encoding="utf-8") as f:
                f.write(text)
        print(text)
    elif args.epochs:
        fit(args)
    else:
        print("укажите --epochs (обучение) или --steps (замер скорости)")


if __name__ == "__main__":
    main()
