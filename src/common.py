# -*- coding: utf-8 -*-
"""Общие функции: пути, лог, чтение растра, геопривязка, запись GeoTIFF."""
import csv
import io
import logging
import os
import sys
import time
import warnings

import cv2
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import Affine

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_PATH = os.path.join(BASE_DIR, "data", "input", "solodcha.tif")
POINTS_PATH = os.path.join(BASE_DIR, "data", "input", "solodcha.points")
REFERENCE_PATH = os.path.join(BASE_DIR, "data", "input", "reference_mask.tif")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "output")
STEPS_DIR = os.path.join(BASE_DIR, "results", "output")
FIG_DIR = os.path.join(BASE_DIR, "results", "figures")
TABLE_DIR = os.path.join(BASE_DIR, "results", "tables")
LOG_DIR = os.path.join(BASE_DIR, "results", "logs")

# Метрическая СК для точек геопривязки, если в файле .points она не указана.
# EPSG:32638 - UTM, зона 38N (долготы 42-48 в.д., Волгоградская область).
DEFAULT_POINTS_CRS = "EPSG:32638"


# Об отсутствии привязки скрипты сообщают в логе сами
warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)


class PipelineError(Exception):
    """Ошибка с понятным для пользователя сообщением."""


def ensure_dirs():
    for d in (OUTPUT_DIR, STEPS_DIR, FIG_DIR, TABLE_DIR, LOG_DIR):
        os.makedirs(d, exist_ok=True)


def run_script(name, func):
    """Запуск скрипта: лог в консоль и файл, замер времени, обработка ошибок."""
    for stream in (sys.stdout, sys.stderr):  # кириллица в консоли Windows
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    ensure_dirs()
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.StreamHandler(sys.stdout),
                    logging.FileHandler(os.path.join(LOG_DIR, name + ".log"), "w", "utf-8")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    start = time.time()
    log.info("Запуск %s", name)
    try:
        func(log)
    except PipelineError as e:
        log.error("%s", e)
        sys.exit(1)
    except (OSError, ValueError, rasterio.errors.RasterioError) as e:
        log.error("Не удалось обработать файл: %s", e)
        sys.exit(1)
    log.info("Готово за %.1f с", time.time() - start)


def read_points(path, log):
    """Аффинная привязка по файлу точек QGIS Georeferencer (МНК), без пересчета пикселей."""
    with open(path, encoding="cp1251") as f:
        lines = f.read().splitlines()
    crs = CRS.from_string(DEFAULT_POINTS_CRS)
    for line in lines:
        if line.startswith("#CRS:"):
            crs = CRS.from_user_input(line[5:].strip())
    src, dst = [], []
    for row in csv.DictReader(io.StringIO("\n".join(l for l in lines if not l.startswith("#")))):
        if str(row.get("enable", "1")).strip() == "0":
            continue
        x = row.get("sourceX", row.get("pixelX"))
        y = row.get("sourceY", row.get("pixelY"))
        if x is None or y is None:
            raise PipelineError("В .points нет столбцов sourceX/sourceY (или pixelX/pixelY).")
        src.append((float(x), -float(y), 1.0))  # в QGIS ось Y пикселей отрицательная
        dst.append((float(row["mapX"]), float(row["mapY"])))
    if len(src) < 3:
        raise PipelineError("Для привязки нужно не менее 3 точек (лучше 6-8).")
    src, dst = np.array(src), np.array(dst)
    if np.linalg.matrix_rank(src) < 3:
        raise PipelineError("Точки привязки лежат на одной прямой.")
    coef = np.linalg.lstsq(src, dst, rcond=None)[0]
    rmse = float(np.sqrt(np.mean(np.sum((src @ coef - dst) ** 2, axis=1))))
    log.info("Привязка по %d точкам, СКО = %.2f ед. СК (%s)", len(src), rmse, crs.to_string()[:60])
    (a, d), (b, e), (c, f) = coef
    return crs, Affine(a, b, c, d, e, f)


def read_raster(log, path=INPUT_PATH):
    """Шаг 2.3.1: чтение до 3 каналов. Возвращает массив (H, W, C) и метаданные."""
    if not os.path.isfile(path):
        raise PipelineError(f"Файл не найден: {os.path.relpath(path, BASE_DIR)}. "
                            "Скопируйте растр в data/input/ под именем solodcha.tif.")
    with rasterio.open(path) as src:
        bands = src.read(list(range(1, min(src.count, 3) + 1)))
        info = {"width": src.width, "height": src.height, "count": src.count,
                "dtype": src.dtypes[0], "crs": src.crs, "transform": src.transform,
                "nodata": src.nodata}
        # Палитровый растр: индексы заменяются цветами палитры
        if src.count == 1 and src.colorinterp[0].name == "palette":
            try:
                cmap = src.colormap(1)
                lut = np.zeros((max(cmap) + 1, 3), np.uint8)
                for k, v in cmap.items():
                    lut[k] = v[:3]
                rgb = lut[bands[0]]
                if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2]):
                    rgb = rgb[..., :1]
                bands = np.moveaxis(rgb, 2, 0)
            except ValueError:
                pass  # палитры нет
    if info["crs"] is None and os.path.isfile(POINTS_PATH):
        info["crs"], info["transform"] = read_points(POINTS_PATH, log)
    if info["crs"] is None:
        log.warning("В растре НЕТ системы координат: результаты будут без геопривязки "
                    "(см. README, раздел «Геопривязка»).")
    return np.moveaxis(bands, 0, 2), info


def write_geotiff(path, data, info, nodata=None):
    """Запись uint8 GeoTIFF с CRS и трансформацией исходного растра."""
    bands = data[np.newaxis] if data.ndim == 2 else np.transpose(data, (2, 0, 1))
    profile = {"driver": "GTiff", "dtype": "uint8", "count": bands.shape[0],
               "width": bands.shape[2], "height": bands.shape[1], "compress": "lzw",
               "crs": info["crs"], "nodata": nodata}
    if info["crs"] is not None:
        profile["transform"] = info["transform"]
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(bands)


def save_png(path, img, max_side=None):
    """PNG (RGB или серый). imencode нужен для путей с кириллицей в Windows."""
    if max_side and max(img.shape[:2]) > max_side:
        k = max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    if img.ndim == 3:
        img = img[..., 0] if img.shape[2] == 1 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise PipelineError(f"Не удалось сохранить {path}")
    buf.tofile(path)
