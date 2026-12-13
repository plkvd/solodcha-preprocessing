# -*- coding: utf-8 -*-
"""Блок 2: конвейер предобработки (шаги 2.3.1-2.3.4). Векторизация выполняется в QGIS."""
import json
import os

import cv2
import numpy as np
import rasterio

import metrics
from common import (FIG_DIR, OUTPUT_DIR, REFERENCE_PATH, STEPS_DIR, TABLE_DIR, PipelineError,
                    read_raster, run_script, save_png, write_geotiff)

# --- Параметры ---
MEDIAN_KSIZE = 5             # окно медианного фильтра (нечетное)
MORPH_SIZE = 3               # структурный элемент 3x3
MORPH_ITER = 1               # итераций эрозии и дилатации
FIGURE_MAX_SIDE = 2500       # размер PNG полного листа

# Маска рамки: внутренние углы рамки в пикселях (ЛВ, ПВ, ПН, ЛН).
# Действует только для скана 5697x5924. MASK_FRAME = False отключает.
MASK_FRAME = True
FRAME_SHEET_SIZE = (5697, 5924)
FRAME_CORNERS = [(179, 249), (5425, 257), (5435, 5678), (181, 5678)]
FRAME_INSET = 4              # отступ внутрь, чтобы не захватить линию рамки

# Контрольные фрагменты (раздел 2.1): x, y левого верхнего угла, размер 1000 px
FRAGMENT_SIZE = 1000
FRAGMENTS = {"farm": (2900, 3700), "blocks": (4300, 4550), "contours": (700, 1000)}


def to_uint8(img, valid):
    """Шаг 2.3.1: NORM_MINMAX в 0-255 по значимым пикселям (8 и 16 бит)."""
    src = img.astype(np.float32)
    values = src[valid]
    if values.size == 0 or values.min() == values.max():
        raise PipelineError("Растр однотонный: нормализация невозможна.")
    lo, hi = float(values.min()), float(values.max())
    out = cv2.normalize(np.clip(src, lo, hi), None, 0, 255, cv2.NORM_MINMAX)
    return np.rint(out).astype(np.uint8).reshape(img.shape)


def frame_mask(shape, log):
    """True внутри рамки карты."""
    h, w = shape
    if not MASK_FRAME or (w, h) != FRAME_SHEET_SIZE:
        log.warning("Маска рамки не применяется (отключена или другой размер растра).")
        return np.ones(shape, bool)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.array(FRAME_CORNERS, np.int32)], 255)
    k = 2 * FRAME_INSET + 1
    return cv2.erode(mask, np.ones((k, k), np.uint8)) > 0


def to_gray(img):
    return img[..., 0].copy() if img.shape[2] == 1 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def as3(img):
    """3 канала для GeoTIFF цветных шагов (серый повторяется трижды)."""
    return np.repeat(img, 3, axis=2) if img.shape[2] == 1 else img


def otsu(gray, valid, log, label):
    """Шаг 2.3.3: порог Оцу по пикселям внутри рамки. Темные объекты -> 255."""
    t, _ = cv2.threshold(gray[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)
    mask[~valid] = 0
    log.info("Порог Оцу (%s): %.1f; пиксели <= порога считаются объектами", label, t)
    return mask


def load_reference(shape, log):
    """Эталонная маска строений (необязательна): ненулевые пиксели = строения."""
    if not os.path.isfile(REFERENCE_PATH):
        log.info("Эталонная маска не найдена: метрики по эталону пропущены.")
        return None
    with rasterio.open(REFERENCE_PATH) as src:
        ref = src.read(1)
        nodata = src.nodata
    if ref.shape != shape:
        raise PipelineError("reference_mask.tif должен совпадать по размеру с solodcha.tif.")
    if nodata is not None:
        ref = np.where(ref == nodata, 0, ref)
    return (ref > 0).astype(np.uint8) * 255


def area_metrics(raw, filt, otsu_mask, clean, base, ref):
    """Метрики для листа или фрагмента."""
    res = {
        "contrast_glcm": [metrics.contrast(raw), metrics.contrast(filt)],
        "holes_close": [metrics.homogeneity(base), metrics.homogeneity(clean)],
        "holes_contour": [metrics.holes_by_contours(base, ref), metrics.holes_by_contours(clean, ref)],
        "noise_ratio": [metrics.noise_ratio(base), metrics.noise_ratio(clean)],
        "objects": [metrics.object_count(base), metrics.object_count(clean)],
        "noise_after_otsu": metrics.noise_ratio(otsu_mask),
    }
    if ref is not None and ref.any():
        res["contrast_ref"] = [metrics.contrast_reference(raw, ref), metrics.contrast_reference(filt, ref)]
        res["preserved"] = [metrics.buildings_preserved(base, ref), metrics.buildings_preserved(clean, ref)]
    return res


def main(log):
    img, info = read_raster(log)
    valid = frame_mask(img.shape[:2], log)

    # 2.3.1 Нормализация; поля за рамкой заливаются белым
    norm = to_uint8(img, valid)
    norm[~valid] = 255
    log.info("2.3.1: нормализация NORM_MINMAX 0-255, исходный тип %s", info["dtype"])
    save_png(os.path.join(FIG_DIR, "3_2_normalized.png"), norm, FIGURE_MAX_SIDE)
    write_geotiff(os.path.join(STEPS_DIR, "3_2_normalized.tif"), as3(norm), info)

    # 2.3.2 Медианный фильтр
    filt = cv2.medianBlur(norm, MEDIAN_KSIZE).reshape(norm.shape)
    log.info("2.3.2: медианный фильтр %dx%d", MEDIAN_KSIZE, MEDIAN_KSIZE)
    save_png(os.path.join(FIG_DIR, "3_3_filtered.png"), filt, FIGURE_MAX_SIDE)
    write_geotiff(os.path.join(STEPS_DIR, "3_3_filtered.tif"), as3(filt), info)

    # 2.3.3 Бинаризация Оцу с инверсией (объекты = 255)
    gray_norm, gray_filt = to_gray(norm), to_gray(filt)
    mask = otsu(gray_filt, valid, log, "после фильтра")
    save_png(os.path.join(FIG_DIR, "3_4_mask_otsu.png"), mask, FIGURE_MAX_SIDE)
    write_geotiff(os.path.join(STEPS_DIR, "3_4_mask_otsu.tif"), mask, info)

    # 2.3.4 Морфология: эрозия, затем дилатация (открытие)
    kernel = np.ones((MORPH_SIZE, MORPH_SIZE), np.uint8)
    clean = cv2.dilate(cv2.erode(mask, kernel, iterations=MORPH_ITER), kernel, iterations=MORPH_ITER)
    clean[~valid] = 0
    log.info("2.3.4: эрозия и дилатация %dx%d, итераций %d", MORPH_SIZE, MORPH_SIZE, MORPH_ITER)
    save_png(os.path.join(FIG_DIR, "3_5_mask_clean.png"), clean, FIGURE_MAX_SIDE)
    write_geotiff(os.path.join(OUTPUT_DIR, "solodcha_preprocessed.tif"), clean, info, nodata=0)

    # Базовый вариант (раздел 2.4): без фильтра и морфологии, рамка та же.
    # 8-битный растр берется сырым; 1-битный и 16-битный приходится привести к uint8.
    raw8 = info["dtype"] == "uint8" and img.max() > 1
    base = otsu(to_gray(img) if raw8 else gray_norm, valid, log, "базовый вариант")
    write_geotiff(os.path.join(OUTPUT_DIR, "solodcha_baseline.tif"), base, info, nodata=0)

    # Метрики
    ref = load_reference(valid.shape, log)
    log.info("Расчет метрик...")
    # На всем листе эталонные метрики не считаются: эталон есть только на фрагментах
    result = {"sheet": area_metrics(gray_norm, gray_filt, mask, clean, base, None)}
    for name, (x, y) in FRAGMENTS.items():
        if x + FRAGMENT_SIZE > valid.shape[1] or y + FRAGMENT_SIZE > valid.shape[0]:
            log.warning("Фрагмент %s выходит за растр, пропущен.", name)
            continue
        s = (slice(y, y + FRAGMENT_SIZE), slice(x, x + FRAGMENT_SIZE))
        result[name] = area_metrics(gray_norm[s], gray_filt[s], mask[s], clean[s], base[s],
                                    None if ref is None else ref[s])
        # Панель фрагмента: нормализованный | фильтр | Оцу | итог
        gap = np.full((FRAGMENT_SIZE, 20), 128, np.uint8)
        panel = np.hstack([gray_norm[s], gap, gray_filt[s], gap, mask[s], gap, clean[s]])
        save_png(os.path.join(FIG_DIR, f"3_6_fragment_{name}.png"), panel)
    with open(os.path.join(TABLE_DIR, "metrics_steps.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    log.info("Главный результат: data/output/solodcha_preprocessed.tif")


if __name__ == "__main__":
    run_script("01_pipeline", main)
