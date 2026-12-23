## Стенды

| Стенд | Устройство | CPU | ОЗУ | ОС | Версии |
|---|---|---|---|---|---|
| A, MacBook Air M4 (MPS) | Apple M4, GPU 10 ядер | 10 ядер (4 производительных, 6 эффективных) | 16 ГБ | macOS 15.7.1 | Python 3.13.0, torch 2.15.0, onnxruntime 1.32.0, coremltools 9.0 |
| B, Linux-контейнер (CPU, 2 потока) | нет видеокарты | Intel(R) Xeon(R) Processor @ 2.10GHz, 2 ядра | 8 ГБ | Linux-6.18.44-fc-v2771-x86_64-with-glibc2.39 | Python 3.12.3, torch 2.15.0, onnxruntime 1.32.0, coremltools 9.0 |

## Лестница обучения, стенд A, MacBook Air M4 (MPS)

| Ступень | Проход A, изобр./с | Проход B, изобр./с | Медиана окон A и B | На 1 ГГц частоты GPU | Ожидание данных | Память тензоров, МБ | Память драйвера GPU, МБ |
|---|---|---|---|---|---|---|---|
| T0 CPU, данные на лету | 23,7 | 20,2 | 21,8 | – | 14 % | – | – |
| T1 GPU без оптимизаций | 75,3 | 51,1 | 65,7 | 53 | 46 % | 184 | 2856 |
| T2, 2 процесса загрузки | 131,1 | 95,2 | 121,0 | 95 | 2 % | 184 | 2344 |
| T2, 4 процесса загрузки | 122,1 | 112,2 | 121,2 | 92 | 1 % | 184 | 2856 |
| T2, 8 процессов загрузки | 122,6 | 92,1 | 108,2 | 95 | 1 % | 184 | 2856 |
| T3 набор в памяти, подготовка на GPU | 127,4 | 90,1 | 112,7 | 97 | 0 % | 185 | 2344 |
| T3 весь набор на GPU | 118,8 | 91,3 | 115,6 | 95 | 0 % | 1244 | 3400 |
| T4 без синхронизации на шаге | 112,8 | 101,9 | 107,4 | 92 | н/д¹ | 184 | 2344 |
| T5 смешанная точность BF16 | 119,6 | 103,3 | 111,7 | 85 | 1 % | 184 | 3368 |
| T5 смешанная точность FP16 | 93,2 | 103,4 | 98,8 | 87 | 3 % | 184 | 3368 |
| T6 channels_last | 79,8 | 67,9 | 75,4 | 71 | 0 % | 184 | 2549 |
| T7 пакет 128 | 80,0 | 93,3 | 86,6 | 93 | 1 % | 198 | 5108 |
| T7 пакет 256 | 60,6 | 66,4 | 65,5 | 92 | 3 % | 224 | 8996 |
| T8 torch.compile | 114,6 | 86,9 | 96,0 | 99 | 0 % | 185 | 3417 |
| T9 EfficientNet-B0 | 53,7 | 53,2 | 53,4 | 53 | 1 % | 75 | 7678 |
| T9 MobileNetV3-Small | 196,3 | 191,8 | 194,0 | 138 | 39 % | 36 | 2284 |

¹ Без синхронизации на каждом шаге процессор ждёт видеокарту внутри передачи пакета на устройство, поэтому эта доля не показывает ожидание данных. Память: максимум после шагов, на MPS по `current_allocated_memory()` (тензоры) и `driver_allocated_memory()` (весь пул драйвера).

## Качество, стенд A, MacBook Air M4 (MPS)

| Запуск | Модель | Seed | Настройки | Точность | Macro-F1 | Худший класс (полнота) | Обучение, с |
|---|---|---|---|---|---|---|---|
| Q1 | ResNet-18 | 0 | пакет 64, FP32 | 96,4 % | 0,964 | Бледная печать, 90,2 % | 1840 |
| Q2 | ResNet-18 | 0 | пакет 64, FP32 | 96,4 % | 0,964 | Бледная печать, 90,2 % | 1963 |
| Q1 | ResNet-18 | 1 | пакет 64, FP32 | 96,4 % | 0,965 | Бледная печать, 92,0 % | 1895 |
| Q2 | ResNet-18 | 1 | пакет 64, FP32 | 96,4 % | 0,965 | Бледная печать, 92,0 % | 1697 |
| Q3 | MobileNetV3-Small | 0 | пакет 64, FP32 | 93,3 % | 0,935 | Повторяющийся дефект, 79,5 % | 523 |
| Q4 | EfficientNet-B0 | 0 | – | – | – | – | ошибка |
| Q5 | ResNet-18 | 0 | пакет 64, FP32, разрешение ×0,75 | 95,6 % | 0,958 | Бледная печать, 90,3 % | 1028 |
| Q6 | ResNet-18 | 0 | пакет 64, AMP BF16 | 96,3 % | 0,964 | Бледная печать, 90,3 % | 1473 |

## Распознавание, MobileNetV3-Small, стенд A, MacBook Air M4 (MPS)

| Вариант | p50, мс | p95, мс | Пакет 64, изобр./с | Точность | Совпадение с FP32 | Размер, МБ | Пик памяти процесса, МБ | Статус |
|---|---|---|---|---|---|---|---|---|
| PyTorch, CPU, FP32 | 33,42 | 39,37 | 52 | 93,33 % | 100,00 % | 5,9 | 1134 | ok |
| PyTorch, MPS, FP32 | 4,35 | 11,12 | 1239 | 93,33 % | 100,00 % | 5,9 | 718 | ok |
| PyTorch, MPS, FP16 | 4,00 | 15,76 | 1882 | 93,33 % | 100,00 % | 3,0 | 748 | ok |
| ONNX Runtime, CPU, FP32 | 2,40 | 2,70 | 578 | 93,33 % | 100,00 % | 6,1 | 970 | ok |
| ONNX Runtime, CPU, INT8 | 2,00 | 2,26 | 1006 | 92,62 % | 97,79 % | 1,7 | 819 | ok |
| Core ML, FP16, ALL | 0,31 | 0,41 | 7144 | 93,31 % | 99,95 % | 3,0 | 721 | ok |

## Распознавание, ResNet-18, стенд A, MacBook Air M4 (MPS)

| Вариант | p50, мс | p95, мс | Пакет 64, изобр./с | Точность | Совпадение с FP32 | Размер, МБ | Пик памяти процесса, МБ | Статус |
|---|---|---|---|---|---|---|---|---|
| PyTorch, CPU, FP32 | 19,34 | 25,70 | 44 | 96,43 % | 100,00 % | 42,7 | 1667 | ok |
| PyTorch, MPS, FP32 | 3,99 | 7,80 | 336 | 96,43 % | 100,00 % | 42,7 | 788 | ok |
| PyTorch, MPS, FP16 | 3,95 | 7,38 | 478 | 96,45 % | 99,98 % | 21,4 | 792 | ok |
| PyTorch, MPS, FP16 + channels_last | 5,42 | 9,71 | 512 | 96,45 % | 99,98 % | 21,4 | 790 | ok |
| PyTorch, MPS, torch.compile | 6,85 | 10,21 | 516 | 96,43 % | 100,00 % | 42,7 | 879 | ok |
| ONNX Runtime, CPU, FP32 | 11,61 | 14,67 | 70 | 96,43 % | 100,00 % | 42,7 | 1085 | ok |
| ONNX Runtime, CPU, INT8 | 3,84 | 4,84 | 238 | 96,45 % | 99,93 % | 10,8 | 842 | ok |
| ONNX Runtime, CoreML EP | 2,40 | 4,60 | 519 | 96,43 % | 100,00 % | 42,7 | 798 | ok |
| Core ML, FP16, CPU и GPU | 2,36 | 4,29 | 620 | 96,45 % | 99,98 % | 21,3 | 788 | ok |
| Core ML, FP16, ALL | 0,80 | 1,17 | 2116 | 96,45 % | 99,98 % | 21,3 | 790 | ok |
| Core ML, веса INT8, ALL | 0,64 | 0,82 | 2118 | 96,48 % | 99,86 % | 10,7 | 786 | ok |

## Стабильность, стенд A, MacBook Air M4 (MPS)

| Проверка | Конфигурация | Показатель | Значение | Ед. | Примечание |
|---|---|---|---|---|---|
| variance | T0 cpu | cv_windows | 0.0876 |  | коэффициент вариации по окнам обоих проходов |
| variance | T0 cpu | cv_runs | 0.0777 |  | между проходами A и B |
| variance | T1 gpu_naive | cv_windows | 0.1776 |  | коэффициент вариации по окнам обоих проходов |
| variance | T1 gpu_naive | cv_runs | 0.1914 |  | между проходами A и B |
| variance | T2 workers=2 | cv_windows | 0.1598 |  | коэффициент вариации по окнам обоих проходов |
| variance | T2 workers=2 | cv_runs | 0.1585 |  | между проходами A и B |
| variance | T9 efficientnet_b0 | cv_windows | 0.0753 |  | коэффициент вариации по окнам обоих проходов |
| variance | T9 efficientnet_b0 | cv_runs | 0.0042 |  | между проходами A и B |
| variance | T9 mobilenet_v3_small | cv_windows | 0.0945 |  | коэффициент вариации по окнам обоих проходов |
| variance | T9 mobilenet_v3_small | cv_runs | 0.0117 |  | между проходами A и B |
| drift | T1 gpu_naive | end_vs_start | 0.754 | доля | повторный замер в конце относительно прохода A |
| drift | T2 workers=2 | end_vs_start | 0.748 | доля | повторный замер в конце относительно прохода A |
| generator | один seed дважды | same_hash | 20 из 20 |  |  |
| generator | эталон контейнера | same_hash | 150 из 150 |  | хеши первых образцов совпали с контейнером |
| amp | Q6, amp=bf16, batch=64 | skipped_steps | 0 | шагов | пропущено GradScaler |
| amp | Q6, amp=bf16, batch=64 | nonfinite_loss | 0 | шагов | NaN или inf в потерях |
| amp | Q6, amp=bf16, batch=64 | loss_curve_mean_abs_diff | 0.0079 |  | средняя разница с кривой Q1 FP32 по доле обучения |
| amp | Q6, amp=bf16, batch=64 | final_loss | 0.3515 |  | Q1 FP32: 0.3527 |
| amp | Q6, amp=bf16, batch=64 | accuracy_vs_q1 | -0.0005 |  | разность точности с Q1, seed 0 |
| long_infer | resnet18, mps, FP16, пакет 64 | last_vs_first | 0.55 | доля | скорость в последнюю минуту относительно первой |
| long_train | batch=64, amp=off, channels_last=False | last_vs_first | 0.7 | доля | скорость в последнюю минуту относительно первой |
| memory | batch=64, amp=off, channels_last=False | device_mem_growth_2000 | 0.0 | МБ | с 100 по 600 пакет |
| memory | batch=64, amp=off, channels_last=False | rss_growth_2000 | -9.4 | МБ | с 100 по 600 пакет |
| memory | batch=64, amp=off, channels_last=False | batches_total | 600 | пакетов |  |
| max_batch | amp=off | max_batch_ok |  | изобр. | ошибка на пакете 64: RuntimeError: invalid low watermark ratio 1.4; PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0 |

## Энергия, стенд A, MacBook Air M4 (MPS)

| Вид | Замер | Мощность всего, Вт | GPU, Вт | CPU, Вт | Дж на 1 000 изобр. |
|---|---|---|---|---|---|
| train | A_T0_cpu | 10,7 | 0,2 | 10,5 | 462,0 |
| train | A_T1_gpu_naive | 11,6 | 8,1 | 3,5 | 154,1 |
| train | A_T2_workers2 | 17,5 | 13,3 | 4,2 | 134,0 |
| train | A_T2_workers4 | 16,5 | 12,7 | 3,8 | 134,6 |
| train | A_T2_workers8 | 15,7 | 12,1 | 3,6 | 129,6 |
| train | A_T3_memory | 14,9 | 13,2 | 1,7 | 118,3 |
| train | A_T3_memory_on_device | 15,3 | 12,7 | 2,6 | 126,8 |
| train | A_T4_no_sync | 12,5 | 9,3 | 3,1 | 122,2 |
| train | A_T5_amp_fp16 | 9,8 | 7,5 | 2,3 | 102,1 |
| train | A_T5_amp_bf16 | 16,1 | 12,0 | 4,1 | 138,5 |
| train | A_T6_channels_last | 9,3 | 7,4 | 2,0 | 116,7 |
| train | A_T7_batch128 | 6,8 | 5,2 | 1,7 | 81,1 |
| train | A_T7_batch256 | 5,9 | 3,5 | 2,4 | 95,5 |
| train | A_T8_compile | 12,6 | 8,5 | 4,1 | 117,9 |
| train | A_T9_mobilenet_v3_small | 10,8 | 5,7 | 5,1 | 55,2 |
| train | A_T9_efficientnet_b0 | 6,4 | 5,0 | 1,3 | 114,5 |
| train | B_T9_efficientnet_b0 | 7,1 | 5,5 | 1,6 | 126,7 |
| train | B_T9_mobilenet_v3_small | 10,2 | 5,4 | 4,8 | 54,5 |
| train | B_T8_compile | 9,1 | 5,2 | 3,9 | 104,4 |
| train | B_T7_batch256 | 6,3 | 4,0 | 2,4 | 93,4 |
| train | B_T7_batch128 | 9,4 | 7,0 | 2,4 | 107,4 |
| train | B_T6_channels_last | 7,4 | 5,8 | 1,6 | 107,2 |
| train | B_T5_amp_bf16 | 10,9 | 8,4 | 2,5 | 110,4 |
| train | B_T5_amp_fp16 | 8,9 | 7,2 | 1,8 | 86,9 |
| train | B_T4_no_sync | 8,7 | 7,0 | 1,7 | 85,5 |
| train | B_T3_memory_on_device | 8,3 | 5,9 | 2,3 | 90,8 |
| train | B_T3_memory | 7,5 | 5,2 | 2,3 | 87,0 |
| train | B_T2_workers8 | 7,0 | 5,6 | 1,3 | 74,9 |
| train | B_T2_workers4 | 12,3 | 9,7 | 2,6 | 110,4 |
| train | B_T2_workers2 | 8,3 | 6,7 | 1,6 | 86,2 |
| train | B_T1_gpu_naive | 6,7 | 3,6 | 3,1 | 127,5 |
| train | B_T0_cpu | 8,3 | 0,3 | 8,0 | 411,2 |
| train | drift_T1_gpu_naive | 7,4 | 4,0 | 3,4 | 126,0 |
| train | drift_T2_workers2 | 8,1 | 6,5 | 1,7 | 84,2 |
| quality | Q1_resnet18_s0 | 5,2 | 3,0 | 2,2 | 91,6 |
| quality | Q2_resnet18_s0 | 5,1 | 2,8 | 2,4 | 97,2 |
| quality | Q1_resnet18_s1 | 5,5 | 3,0 | 2,5 | 99,9 |
| quality | Q2_resnet18_s1 | 6,2 | 3,4 | 2,8 | 101,7 |
| quality | Q3_mobilenet_v3_small_s0 | 6,0 | 3,2 | 2,7 | 30,3 |
| quality | Q5_resnet18_s0 | 6,0 | 3,2 | 2,8 | 60,4 |
| quality | Q6_resnet18_s0 | 6,5 | 3,5 | 3,0 | 92,1 |
| infer | resnet18_torch_cpu_fp32 | 6,4 | 0,3 | 6,1 | 147,7 |
| infer | resnet18_torch_mps_fp32 | 7,5 | 4,4 | 3,2 | 22,7 |
| infer | resnet18_torch_mps_fp16 | 9,7 | 6,4 | 3,3 | 20,8 |
| infer | resnet18_torch_mps_fp16_cl | 10,9 | 7,6 | 3,3 | 21,6 |
| infer | resnet18_torch_mps_compile | 10,9 | 7,7 | 3,2 | 21,2 |
| infer | resnet18_ort_cpu_fp32 | 10,9 | 0,3 | 10,6 | 156,6 |
| infer | resnet18_ort_cpu_int8 | 9,4 | 0,3 | 9,1 | 39,2 |
| infer | resnet18_ort_coreml_ep | 9,1 | 5,7 | 3,4 | 17,6 |
| infer | resnet18_coreml_fp16_cpu_gpu | 10,4 | 6,9 | 3,5 | 16,8 |
| infer | resnet18_coreml_fp16_all | 7,8 | 0,2 | 4,0 | 3,7 |
| infer | resnet18_coreml_w8_all | 7,8 | 0,2 | 4,1 | 3,7 |
| infer | mobilenet_v3_small_torch_cpu_fp32 | 11,1 | 0,0 | 11,0 | 214,4 |
| infer | mobilenet_v3_small_torch_mps_fp32 | 7,2 | 3,9 | 3,2 | 5,8 |
| infer | mobilenet_v3_small_torch_mps_fp16 | 9,4 | 5,5 | 3,9 | 4,9 |
| infer | mobilenet_v3_small_ort_cpu_fp32 | 11,7 | 0,3 | 11,4 | 20,2 |
| infer | mobilenet_v3_small_ort_cpu_int8 | 12,7 | 0,2 | 12,5 | 12,9 |
| infer | mobilenet_v3_small_coreml_fp16_all | 8,1 | 0,3 | 6,4 | 1,2 |
| infer | resnet18_coreml_fp16_all_rev | 7,9 | 0,2 | 4,1 | 3,7 |
| infer | resnet18_ort_cpu_int8_rev | 13,7 | 0,2 | 13,5 | 48,5 |
| infer | resnet18_torch_mps_fp16_rev | 13,7 | 10,2 | 3,5 | 24,1 |
| infer | resnet18_torch_mps_fp32_rev | 12,1 | 8,7 | 3,4 | 27,8 |
| infer | resnet18_torch_cpu_fp32_rev | 11,5 | 0,1 | 11,4 | 232,4 |
| stability | long_infer | 7,5 | 4,4 | 3,0 | 21,3 |
| stability | long_train | 7,0 | 4,1 | 2,9 | 98,1 |
| idle | паузы между замерами | 5,1 | 1,8 | 3,3 | – |

## Распознавание, MobileNetV3-Small, стенд B, Linux-контейнер (CPU, 2 потока)

| Вариант | p50, мс | p95, мс | Пакет 64, изобр./с | Точность | Совпадение с FP32 | Размер, МБ | Пик памяти процесса, МБ | Статус |
|---|---|---|---|---|---|---|---|---|
| PyTorch, CPU, FP32 | 6,12 | 7,07 | 395 | 93,33 % | 100,00 % | 5,9 | 1099 | ok |
| ONNX Runtime, CPU, FP32 | 5,50 | 32,00 | 665 | 93,33 % | 100,00 % | 6,1 | 1218 | ok |
| ONNX Runtime, CPU, INT8 | 5,65 | 32,49 | 490 | 92,62 % | 97,79 % | 1,7 | 1161 | ok |

## Распознавание, ResNet-18, стенд B, Linux-контейнер (CPU, 2 потока)

| Вариант | p50, мс | p95, мс | Пакет 64, изобр./с | Точность | Совпадение с FP32 | Размер, МБ | Пик памяти процесса, МБ | Статус |
|---|---|---|---|---|---|---|---|---|
| PyTorch, CPU, FP32 | 33,33 | 37,35 | 36 | 96,43 % | 100,00 % | 42,7 | 1478 | ok |
| ONNX Runtime, CPU, FP32 | 18,62 | 22,00 | 67 | 96,43 % | 100,00 % | 42,7 | 1511 | ok |
| ONNX Runtime, CPU, INT8 | 8,51 | 36,70 | 220 | 96,45 % | 99,93 % | 10,8 | 1170 | ok |
