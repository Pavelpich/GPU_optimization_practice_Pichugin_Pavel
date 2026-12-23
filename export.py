"""Экспорт обученной модели: ONNX FP32, ONNX INT8 (статическая квантизация QDQ), Core ML (только Mac).

Пример: python export.py --checkpoint models/mac/Q2_resnet18_s0/model.pt --out exports/mac/resnet18 --stand mac
"""
import argparse
import csv
import os
import sys
import time
import warnings

import numpy as np
import torch

import config
import models
from train import load_split, normalize


def dir_size_mb(path):
    if os.path.isfile(path):
        return round(os.path.getsize(path) / 2**20, 2)
    total = 0
    for root, _, files in os.walk(path):
        total += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return round(total / 2**20, 2)


def as_input(x_u8):
    x = torch.from_numpy(np.asarray(x_u8)).float().unsqueeze(1) / 255.0
    return normalize(x)


def export_onnx(model, path, h, w, batch=None):
    """batch=None - переменный размер пакета; иначе фиксированный."""
    example = torch.randn(batch or 2, 1, h, w)
    try:
        dynamic = None if batch else {"x": {0: torch.export.Dim("batch", min=1, max=1024)}}
        torch.onnx.export(model, (example,), path, input_names=["image"], output_names=["logits"],
                          opset_version=18, dynamo=True, dynamic_shapes=dynamic, external_data=False)
        return "torch.export, opset 18"
    except Exception as e:
        print("новый экспортёр не сработал (%s), используется dynamo=False" % str(e)[:200])
        axes = None if batch else {"image": {0: "batch"}, "logits": {0: "batch"}}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(model, (example,), path, input_names=["image"], output_names=["logits"],
                              opset_version=17, dynamo=False, dynamic_axes=axes)
        return "TorchScript (dynamo=False), opset 17"


def check_onnx(model, path, x_u8):
    import onnxruntime as ort
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    x = as_input(x_u8)
    with torch.no_grad():
        ref = model(x).numpy()
    out = session.run(None, {"image": x.numpy()})[0]
    return float(np.abs(out - ref).max()), float((out.argmax(1) == ref.argmax(1)).mean())


class ValReader:
    """Калибровочные данные для статической квантизации: изображения проверочной выборки."""

    def __init__(self, x_u8, batch=16):
        self.batches = [as_input(x_u8[i:i + batch]).numpy() for i in range(0, len(x_u8), batch)]
        self.pos = 0

    def get_next(self):
        if self.pos >= len(self.batches):
            return None
        self.pos += 1
        return {"image": self.batches[self.pos - 1]}

    def rewind(self):
        self.pos = 0


def quantize_int8(fp32_path, int8_path, x_calib):
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(ValReader, CalibrationDataReader):
        pass

    pre_path = fp32_path.replace(".onnx", "_pre.onnx")
    quant_pre_process(fp32_path, pre_path)
    quantize_static(pre_path, int8_path, Reader(x_calib), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    os.remove(pre_path)


def export_coreml(model, out_dir, name, h, w):
    """Core ML (ML Program): FP16 и вариант с весами INT8. Пакеты 1 и 64 через EnumeratedShapes."""
    import coremltools as ct
    from coremltools.optimize.coreml import OpLinearQuantizerConfig, OptimizationConfig, linear_quantize_weights

    rows = []
    example = torch.randn(1, 1, h, w)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(model, example)
    shape = ct.EnumeratedShapes(shapes=[[1, 1, h, w], [64, 1, h, w]], default=[1, 1, h, w])
    start = time.time()
    mlmodel = ct.convert(traced, inputs=[ct.TensorType(name="image", shape=shape)],
                         outputs=[ct.TensorType(name="logits")], convert_to="mlprogram",
                         compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS14)
    fp16_path = os.path.join(out_dir, "%s_fp16.mlpackage" % name)
    mlmodel.save(fp16_path)
    rows.append(("coreml_fp16", fp16_path, "%.1f с" % (time.time() - start)))
    start = time.time()
    config_w8 = OptimizationConfig(global_config=OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"))
    ml_w8 = linear_quantize_weights(mlmodel, config=config_w8)
    w8_path = os.path.join(out_dir, "%s_w8.mlpackage" % name)
    ml_w8.save(w8_path)
    rows.append(("coreml_w8", w8_path, "%.1f с" % (time.time() - start)))
    return rows


def main():
    p = argparse.ArgumentParser(description="Экспорт модели в ONNX и Core ML")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stand", default="mac")
    p.add_argument("--calib", type=int, default=400, help="изображений проверочной выборки для калибровки INT8")
    p.add_argument("--coreml", action="store_true", help="конвертировать в Core ML (только macOS)")
    p.add_argument("--data-dir", default=config.DATA_DIR)
    p.add_argument("--results", default=config.RESULTS_DIR)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, checkpoint = models.load_model(args.checkpoint)
    h, w = checkpoint["img_size"]
    name = checkpoint["model"]
    x_val, _ = load_split("val", args.data_dir)
    rng = np.random.default_rng(0)
    calib = x_val.numpy()[np.sort(rng.choice(len(x_val), size=min(args.calib, len(x_val)), replace=False))]
    rows = []

    pt_path = os.path.join(args.out, "%s_fp32.pt" % name)
    torch.save({"model": name, "state_dict": model.state_dict()}, pt_path)
    rows.append(("torch_fp32", pt_path, "", "ok", ""))
    half_path = os.path.join(args.out, "%s_fp16.pt" % name)
    torch.save({"model": name, "state_dict": {k: v.half() if v.is_floating_point() else v
                                              for k, v in model.state_dict().items()}}, half_path)
    rows.append(("torch_fp16", half_path, "", "ok", ""))

    onnx_path = os.path.join(args.out, "%s_fp32.onnx" % name)
    method = export_onnx(model, onnx_path, h, w)
    diff, agree = check_onnx(model, onnx_path, x_val.numpy()[:32])
    rows.append(("onnx_fp32", onnx_path, method, "ok", "макс. расхождение с PyTorch %.2e, совпадение классов %.3f" % (diff, agree)))
    for batch in (1, 64):
        path = os.path.join(args.out, "%s_fp32_b%d.onnx" % (name, batch))
        export_onnx(model, path, h, w, batch)
        rows.append(("onnx_fp32_b%d" % batch, path, method, "ok", "фиксированный пакет"))

    int8_path = os.path.join(args.out, "%s_int8.onnx" % name)
    try:
        start = time.time()
        quantize_int8(onnx_path, int8_path, calib)
        rows.append(("onnx_int8", int8_path, "QDQ, по каналам, MinMax, калибровка %d изобр." % len(calib), "ok",
                     "%.1f с" % (time.time() - start)))
    except Exception as e:
        rows.append(("onnx_int8", int8_path, "", "error", ("%s: %s" % (type(e).__name__, e))[:400]))

    if args.coreml:
        try:
            for fmt, path, note in export_coreml(model, args.out, name, h, w):
                rows.append((fmt, path, "coremltools, ML Program", "ok", note))
        except Exception as e:
            rows.append(("coreml", "", "", "error", ("%s: %s" % (type(e).__name__, e))[:400]))

    report = os.path.join(args.results, "export_%s.csv" % args.stand)
    new = not os.path.exists(report)
    with open(report, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new:
            writer.writerow(["stand", "model", "format", "file", "size_mb", "method", "status", "note"])
        for fmt, path, method, status, note in rows:
            size = dir_size_mb(path) if status == "ok" and os.path.exists(path) else ""
            writer.writerow([args.stand, name, fmt, os.path.relpath(path) if path else "", size, method, status, note])
            print("%-14s %8s МБ  %s %s" % (fmt, size, status, note))


if __name__ == "__main__":
    main()
