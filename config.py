IMG_H = 272
IMG_W = 192
DRAW_SCALE = 2
PAGE_H_MM = 297.0
PAGE_W_MM = 210.0

DRUM_STEP_MM = 94.0
FUSER_STEP_MM = 63.0

CLASSES = ["normal", "faded", "background", "vertical_line", "repeating", "ghosting", "smear"]
NUM_CLASSES = len(CLASSES)

CLASS_NAMES = {
    "normal": "Норма",
    "faded": "Бледная печать",
    "background": "Серый фон",
    "vertical_line": "Вертикальная полоса",
    "repeating": "Повторяющийся дефект",
    "ghosting": "«Призрак»",
    "smear": "Смазывание",
}

RECOMMENDATIONS = {
    "normal": ("Дефектов печати не найдено, проверить другие причины", "решает инженер"),
    "faded": ("Тонер-картридж чёрный (ресурс 6 000 стр.)", "да"),
    "background": ("Фотобарабан (ресурс 20 000 стр.)", "да"),
    "vertical_line": ("Фотобарабан (ресурс 20 000 стр.)", "да"),
    "repeating": ("Фотобарабан (ресурс 20 000 стр.)", "да"),
    "ghosting": ("Комплект обслуживания печати (ресурс 50 000 стр.)", "нет, нужен выезд инженера"),
    "smear": ("Комплект обслуживания печати (ресурс 50 000 стр.)", "нет, нужен выезд инженера"),
}

SPLIT_SIZES = {"train": 3000, "val": 300, "test": 600}
SPLIT_SEED = {"train": 0, "val": 1_000_000, "test": 2_000_000, "samples": 3_000_000}
DATA_DIR = "data"
RESULTS_DIR = "results"
MODELS_DIR = "models"

PIXEL_MEAN = 0.780
PIXEL_STD = 0.222

STRENGTH_MIN = 0.25
STRENGTH_MAX = 1.0
