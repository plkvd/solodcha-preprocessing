# -*- coding: utf-8 -*-
"""Блок 4: таблица «до/после» по критериям 2.4 и сводный рисунок."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import rasterio

from common import (FIG_DIR, OUTPUT_DIR, STEPS_DIR, TABLE_DIR, PipelineError,
                    read_raster, run_script)

HOLES_MAX = 0.05        # доля «дыр» не более 5 %
NOISE_DROP_MIN = 30.0   # снижение доли шума не менее 30 %
PRESERVED_MIN = 0.90    # сохранено не менее 90 % строений
AREAS = {"sheet": "весь лист", "farm": "ферма", "blocks": "кварталы", "contours": "горизонтали"}


def verdict(ok, *values):
    if any(math.isnan(v) for v in values):
        return "не определено"
    return "да" if ok else "нет"


def rows_for(area, m):
    """Строки таблицы для одного участка."""
    out = []

    def add(name, before, after, target, reached, scale=1.0):
        out.append({"участок": AREAS[area], "критерий": name,
                    "до": round(before * scale, 3), "после": round(after * scale, 3),
                    "целевой порог": target, "достигнут?": reached})

    if "contrast_ref" in m:
        b, a = m["contrast_ref"]
        add("контрастность C по эталону (гл. 2)", b, a, "рост", verdict(a > b, a, b))
    else:
        out.append({"участок": AREAS[area], "критерий": "контрастность C по эталону (гл. 2)",
                    "целевой порог": "рост", "достигнут?": "нет эталона"})
    b, a = m["contrast_glcm"]
    add("контрастность GLCM", b, a, "рост", verdict(a > b, a, b))
    for key, title in (("holes_contour", "дыры внутри контуров, % (гл. 2)"),
                       ("holes_close", "дыры по закрытию 15x15, %")):
        b, a = m[key]
        add(title, b, a, "<= 5 %", verdict(a <= HOLES_MAX, a), 100)
    b, a = m["noise_ratio"]
    drop = (b - a) / b * 100 if b > 0 else float("nan")
    add(f"доля шума <10 px, % (снижение {drop:.1f} %)", b, a, "снижение >= 30 %",
        verdict(drop >= NOISE_DROP_MIN, drop), 100)
    b, a = m["objects"]
    add("число объектов", b, a, "-", "справочно")
    if "preserved" in m:
        b, a = m["preserved"]
        add("сохранено эталонных строений, %", b, a, ">= 90 %",
            verdict(a >= PRESERVED_MIN, a), 100)
    return out


def main(log):
    path = os.path.join(TABLE_DIR, "metrics_steps.json")
    need = [path, os.path.join(STEPS_DIR, "3_3_filtered.tif"),
            os.path.join(STEPS_DIR, "3_4_mask_otsu.tif"),
            os.path.join(OUTPUT_DIR, "solodcha_preprocessed.tif")]
    if not all(os.path.isfile(p) for p in need):
        raise PipelineError("Нет результатов конвейера. Сначала запустите src/01_pipeline.py")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    table = pd.DataFrame([r for area, m in data.items() for r in rows_for(area, m)])
    table.to_csv(os.path.join(TABLE_DIR, "table_3_1_final.csv"), index=False,
                 sep=";", decimal=",", encoding="utf-8-sig")  # открывается в русском Excel
    log.info("\n%s", table.to_string(index=False, na_rep="-"))

    raw = read_raster(log)[0]
    images = [raw[..., 0] if raw.shape[2] == 1 else raw]
    for p in need[1:]:
        with rasterio.open(p) as src:
            images.append(src.read(1))
    titles = ["Исходный растр", "После медианного фильтра", "Маска Оцу", "Чистая маска"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 12.6))
    for ax, image, title in zip(axes.ravel(), images, titles):
        step = max(1, max(image.shape) // 2000)
        ax.imshow(image[::step, ::step], cmap="gray", interpolation="antialiased")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "3_8_final_summary.png"), dpi=200)
    plt.close(fig)

    for label, status in (("Достигнуты", "да"), ("НЕ достигнуты", "нет")):
        part = table[table["достигнут?"] == status]
        log.info("%s (%d):", label, len(part))
        for _, r in part.iterrows():
            log.info("  [%s] %s", r["участок"], r["критерий"])


if __name__ == "__main__":
    run_script("02_final_report", main)
