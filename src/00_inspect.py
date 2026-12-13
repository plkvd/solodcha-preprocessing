# -*- coding: utf-8 -*-
"""Блок 1: проверка исходного растра."""
import os

import numpy as np

from common import (BASE_DIR, FIG_DIR, INPUT_PATH, read_raster, run_script, save_png)

FIGURE_MAX_SIDE = 2500  # размер PNG для вставки в Главу 3


def main(log):
    img, info = read_raster(log)
    lines = [
        f"Файл: {os.path.relpath(INPUT_PATH, BASE_DIR)}",
        f"Размер (ширина x высота): {info['width']} x {info['height']}",
        f"Число каналов: {info['count']}",
        f"CRS: {info['crs'] or 'отсутствует'}",
        f"Тип данных: {info['dtype']}",
    ]
    if info["crs"] is not None:
        lines.append(f"Трансформация: {tuple(info['transform'])[:6]}")
    for i in range(img.shape[2]):
        lines.append(f"Канал {i + 1}: min={img[..., i].min()}, max={img[..., i].max()}")
    for line in lines:
        log.info(line)
    with open(os.path.join(BASE_DIR, "results", "inspect_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # Для просмотра значения растягиваются в 0-255 (иначе 1-битный лист будет черным)
    lo, hi = float(img.min()), float(img.max())
    view = ((img.astype(np.float32) - lo) * (255.0 / max(hi - lo, 1))).astype(np.uint8)
    save_png(os.path.join(FIG_DIR, "3_1_input.png"), view, FIGURE_MAX_SIDE)


if __name__ == "__main__":
    run_script("00_inspect", main)
