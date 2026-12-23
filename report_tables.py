"""Таблицы для README и сводные числа для отчёта. Всё берётся только из CSV и JSON в папке results.

Пример: python report_tables.py --stands mac,container,colab
Результат: results/summary_tables.md и results/key_numbers.json
"""
import argparse
import csv
import json
import os
import re

import config
from make_figures import MODEL_LABELS, STEP_LABELS, VARIANT_LABELS

STAND_NAMES = {"mac": "A, MacBook Air M4 (MPS)", "container": "B, Linux-контейнер (CPU, 2 потока)",
               "colab": "C, Google Colab (CUDA)"}


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(value, digits=1, percent=False):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "–"
    if percent:
        v *= 100
    text = ("%." + str(digits) + "f") % v
    if "." in text:
        whole, frac = text.split(".")
    else:
        whole, frac = text, ""
    sign = "−" if whole.startswith("-") else ""
    whole = whole.lstrip("-")
    groups = []
    while len(whole) > 3:
        groups.insert(0, whole[-3:])
        whole = whole[:-3]
    groups.insert(0, whole)
    whole = " ".join(groups) if len(groups) > 1 and len("".join(groups)) > 4 else "".join(groups)
    return sign + whole + ("," + frac if frac else "")


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def env_section(results, stands):
    rows = []
    for s in stands:
        path = os.path.join(results, "env_%s.json" % s)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            env = json.load(f)
        hw, pk, tr = env.get("hardware", {}), env.get("packages", {}), env.get("torch", {})
        if s == "mac":
            device = "%s, GPU %s ядер" % (hw.get("chip", ""), hw.get("gpu_cores", "?"))
            cpu = "%s ядер (%s производительных, %s эффективных)" % (hw.get("cpu_cores"), hw.get("cpu_performance_cores"),
                                                                      hw.get("cpu_efficiency_cores"))
        elif s == "colab":
            device = "%s, %s ГБ" % (tr.get("cuda_device", ""), tr.get("cuda_memory_gb", ""))
            cpu = "%s, %s ядра" % (hw.get("cpu", ""), hw.get("cpu_cores"))
        else:
            device = "нет видеокарты"
            cpu = "%s, %s ядра" % (hw.get("cpu", ""), hw.get("cpu_cores"))
        versions = "Python %s, torch %s, onnxruntime %s" % (pk.get("python"), pk.get("torch"), pk.get("onnxruntime"))
        if pk.get("coremltools"):
            versions += ", coremltools %s" % pk["coremltools"]
        os_name = hw.get("os", env.get("platform", ""))
        m = re.search(r"ProductVersion:\s*([\d.]+)", os_name)
        if m:
            os_name = "macOS " + m.group(1)
        rows.append([STAND_NAMES.get(s, s), device, cpu, "%s ГБ" % num(hw.get("memory_gb"), 0), os_name, versions])
    return table(["Стенд", "Устройство", "CPU", "ОЗУ", "ОС", "Версии"], rows)


def ladder_section(results, stand):
    summary = read_csv(os.path.join(results, "train_ladder_%s.csv" % stand))
    runs = read_csv(os.path.join(results, "train_ladder_runs_%s.csv" % stand))
    freq = {(r["pass"], r["step"], r["variant"]): r for r in read_csv(os.path.join(results, "ladder_freq_%s.csv" % stand))}
    by_pass = {(r["pass"], r["step"], r["variant"]): r for r in runs if r["status"] == "ok"}
    rows = []
    for r in summary:
        key = (r["step"], r["variant"])
        label = STEP_LABELS.get(key, "%s %s" % key)
        if r["status"] != "ok":
            rows.append([label, "не работает", "–", "–", "–", "–", "–", r["error"][:80].replace("|", "/")])
            continue
        a, b = by_pass.get(("A",) + key, {}), by_pass.get(("B",) + key, {})
        per_ghz = [float(freq[(p,) + key]["ips_per_ghz"]) for p in ("A", "B")
                   if (p,) + key in freq and freq[(p,) + key]["ips_per_ghz"]]
        ghz = num(sum(per_ghz) / len(per_ghz), 0) if per_ghz and r["step"] != "T0" else "–"
        if r["sync_every_step"] == "True" or r["device"] == "cpu":
            wait = num(r["data_wait_share"], 0, True) + " %"
        else:
            wait = "н/д¹"
        rows.append([label, num(a.get("images_per_sec"), 1), num(b.get("images_per_sec"), 1),
                     num(r["images_per_sec"], 1), ghz, wait,
                     num(r["device_mem_peak_mb"], 0), num(r["device_mem_reserved_mb"], 0)])
    text = table(["Ступень", "Проход A, изобр./с", "Проход B, изобр./с", "Медиана окон A и B", "На 1 ГГц частоты GPU",
                  "Ожидание данных", "Память тензоров, МБ", "Память драйвера GPU, МБ"], rows)
    return text + ("\n\n¹ Без синхронизации на каждом шаге процессор ждёт видеокарту внутри передачи пакета на "
                   "устройство, поэтому эта доля не показывает ожидание данных. Память: максимум после шагов, "
                   "на MPS по `current_allocated_memory()` (тензоры) и `driver_allocated_memory()` (весь пул драйвера).")


def quality_section(results, stand):
    rows = []
    for r in read_csv(os.path.join(results, "quality_%s.csv" % stand)):
        if r["status"] != "ok":
            rows.append([r["run"], MODEL_LABELS.get(r["model"], r["model"]), r["seed"], "–", "–", "–", "–", "ошибка"])
            continue
        settings = "пакет %s, %s%s%s%s" % (r["batch"], "FP32" if r["amp"] == "off" else "AMP " + r["amp"].upper(),
                                            ", channels_last" if r["channels_last"] == "True" else "",
                                            ", compile" if r["compile"] == "True" else "",
                                            ", разрешение ×%s" % num(r["input_scale"], 2) if float(r["input_scale"]) != 1 else "")
        recalls = {c: float(r["recall_%s" % c]) for c in config.CLASSES}
        worst = min(recalls, key=recalls.get)
        rows.append([r["run"], MODEL_LABELS.get(r["model"], r["model"]), r["seed"], settings,
                     num(r["accuracy"], 1, True) + " %", num(r["macro_f1"], 3),
                     "%s, %s %%" % (config.CLASS_NAMES[worst], num(recalls[worst], 1, True)), num(r["train_seconds"], 0)])
    return table(["Запуск", "Модель", "Seed", "Настройки", "Точность", "Macro-F1", "Худший класс (полнота)",
                  "Обучение, с"], rows)


def infer_section(results, stand, model):
    rows = []
    for r in read_csv(os.path.join(results, "infer_%s.csv" % stand)):
        if r["model"] != model or r.get("pass", "A") != "A":
            continue
        label = VARIANT_LABELS.get(r["variant"], r["variant"])
        if r["status"] != "ok":
            rows.append([label, "–", "–", "–", "–", "–", "–", "–", "не работает"])
            continue
        rows.append([label, num(r["latency_p50_ms"], 2), num(r["latency_p95_ms"], 2), num(r["throughput_b64"], 0),
                     num(r["accuracy"], 2, True) + " %", num(r["agreement_fp32"], 2, True) + " %",
                     num(r["model_size_mb"], 1), num(r["rss_peak_mb"], 0), "ok"])
    return table(["Вариант", "p50, мс", "p95, мс", "Пакет 64, изобр./с", "Точность", "Совпадение с FP32",
                  "Размер, МБ", "Пик памяти процесса, МБ", "Статус"], rows)


def stability_section(results, stand):
    rows = []
    for r in read_csv(os.path.join(results, "stability_%s.csv" % stand)):
        if r["test"] in ("long_train", "long_infer") and r["metric"].startswith("minute_"):
            continue
        rows.append([r["test"], r["config"], r["metric"], r["value"], r["unit"], r["note"]])
    return table(["Проверка", "Конфигурация", "Показатель", "Значение", "Ед.", "Примечание"], rows)


def energy_section(results, stand):
    rows = []
    for r in read_csv(os.path.join(results, "energy_%s.csv" % stand)):
        if r["status"] != "ok":
            continue
        rows.append([r["kind"], r["label"], num(r["combined_w"], 1), num(r["gpu_w"], 1), num(r["cpu_w"], 1),
                     num(r["j_per_1000_images"], 1)])
    return table(["Вид", "Замер", "Мощность всего, Вт", "GPU, Вт", "CPU, Вт", "Дж на 1 000 изобр."], rows)


def key_numbers(results, stands):
    out = {}
    for s in stands:
        ladder = {(r["step"], r["variant"]): r for r in read_csv(os.path.join(results, "train_ladder_%s.csv" % s))}
        if ladder:
            ok = [r for r in ladder.values() if r["status"] == "ok" and r["model"] == "resnet18" and r["step"] != "T0"]
            best = max(ok, key=lambda r: float(r["images_per_sec"])) if ok else None
            t1 = ladder.get(("T1", "gpu_naive"))
            t0 = ladder.get(("T0", "cpu"))
            out[s + "_train"] = {
                "t0_ips": t0 and t0["images_per_sec"], "t1_ips": t1 and t1["images_per_sec"],
                "t1_data_wait": t1 and t1["data_wait_share"],
                "best": best and {"step": best["step"], "variant": best["variant"], "ips": best["images_per_sec"],
                                  "speedup_vs_t1": best["speedup_vs_t1"], "speedup_vs_t0": best["speedup_vs_t0"],
                                  "data_wait": best["data_wait_share"]},
                "failed": [k[0] + " " + k[1] for k, r in ladder.items() if r["status"] != "ok"],
            }
        quality = read_csv(os.path.join(results, "quality_%s.csv" % s))
        if quality:
            out[s + "_quality"] = {"%s_%s_s%s" % (r["run"], r["model"], r["seed"]): {
                "accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "train_seconds": r["train_seconds"]}
                for r in quality if r["status"] == "ok"}
        infer = read_csv(os.path.join(results, "infer_%s.csv" % s))
        if infer:
            out[s + "_infer"] = {"%s_%s" % (r["model"], r["variant"]): {
                "p50_ms": r["latency_p50_ms"], "p95_ms": r["latency_p95_ms"], "b64_ips": r["throughput_b64"],
                "accuracy": r["accuracy"], "agreement": r["agreement_fp32"], "size_mb": r["model_size_mb"],
                "rss_mb": r["rss_peak_mb"], "status": r["status"]}
                for r in infer if r.get("pass", "A") == "A"}
    return out


def main():
    p = argparse.ArgumentParser(description="Таблицы для README из CSV")
    p.add_argument("--stands", default="mac,container,colab")
    p.add_argument("--results", default=config.RESULTS_DIR)
    args = p.parse_args()
    stands = [s for s in args.stands.split(",") if any(f.endswith("_%s.csv" % s) or f == "env_%s.json" % s
                                                        for f in os.listdir(args.results))]
    parts = ["## Стенды", env_section(args.results, stands)]
    for s in stands:
        name = STAND_NAMES.get(s, s)
        if read_csv(os.path.join(args.results, "train_ladder_%s.csv" % s)):
            parts += ["## Лестница обучения, стенд %s" % name, ladder_section(args.results, s)]
        if read_csv(os.path.join(args.results, "quality_%s.csv" % s)):
            parts += ["## Качество, стенд %s" % name, quality_section(args.results, s)]
        infer = read_csv(os.path.join(args.results, "infer_%s.csv" % s))
        for model in sorted({r["model"] for r in infer}):
            parts += ["## Распознавание, %s, стенд %s" % (MODEL_LABELS.get(model, model), name),
                      infer_section(args.results, s, model)]
        if read_csv(os.path.join(args.results, "stability_%s.csv" % s)):
            parts += ["## Стабильность, стенд %s" % name, stability_section(args.results, s)]
        if read_csv(os.path.join(args.results, "energy_%s.csv" % s)):
            parts += ["## Энергия, стенд %s" % name, energy_section(args.results, s)]
    with open(os.path.join(args.results, "summary_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(parts) + "\n")
    with open(os.path.join(args.results, "key_numbers.json"), "w", encoding="utf-8") as f:
        json.dump(key_numbers(args.results, stands), f, ensure_ascii=False, indent=2)
    print("таблицы: results/summary_tables.md, числа: results/key_numbers.json")


if __name__ == "__main__":
    main()
