# -*- coding: utf-8 -*-
"""Метрики качества предобработки (раздел 2.4). Объекты в масках = 255."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

SMALL_AREA_PX = 10   # артефакт: связная область меньше 10 px
CLOSE_KERNEL = 15    # ядро закрытия для оценки «дыр»
CONNECTIVITY = 4     # как при векторизации в разделе 2.2
COVER_SHARE = 0.5    # строение сохранено, если покрыто не менее чем наполовину


def contrast(gray):
    """Контрастность GLCM (шаг 1 px, среднее по 4 направлениям).

    Отражает перепады между соседними пикселями, поэтому после удаления шума
    обычно СНИЖАЕТСЯ. Для критерия «должна расти» см. contrast_reference.
    """
    glcm = graycomatrix(gray, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=256, symmetric=True, normed=True)
    return float(graycoprops(glcm, "contrast").mean())


def contrast_reference(gray, reference):
    """Формула из главы 2: C = sqrt(wo*wb) * |mu_o - mu_b| по эталонной маске."""
    obj = reference > 0
    wo = obj.mean()
    if wo == 0 or wo == 1:
        return float("nan")
    return float(np.sqrt(wo * (1 - wo)) * abs(gray[obj].mean() - gray[~obj].mean()))


def homogeneity(mask):
    """Доля «дыр»: пиксели, заполняемые закрытием 15x15, / площадь объектов.

    Закрытие заполняет и промежутки между соседними объектами, поэтому
    значение завышено. Это доля (0.05 = 5 %), она может быть больше 1.
    """
    area = np.count_nonzero(mask == 255)
    if area == 0:
        return float("nan")
    kernel = np.ones((CLOSE_KERNEL, CLOSE_KERNEL), np.uint8)
    filled = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return float(np.count_nonzero((filled == 255) & (mask == 0)) / area)


def holes_by_contours(mask, reference=None):
    """Формула из главы 2: доля фона внутри внешних контуров объектов.

    С эталоном учитываются только пиксели эталонных строений (дворы исключены).
    Без эталона значение включает и дворы, замкнутые линиями карты.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    inside = filled == 255
    if reference is not None:
        inside &= reference > 0
    total = np.count_nonzero(inside)
    return float(np.count_nonzero(inside & (mask == 0)) / total) if total else float("nan")


def noise_ratio(mask):
    """Доля шума: площадь компонент меньше 10 px / площадь всех объектов."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=CONNECTIVITY)
    if n <= 1:
        return 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]  # метка 0 - фон
    return float(areas[areas < SMALL_AREA_PX].sum() / areas.sum())


def object_count(mask):
    """Число связных объектов."""
    return int(cv2.connectedComponents(mask, connectivity=CONNECTIVITY)[0] - 1)


def buildings_preserved(mask, reference):
    """Доля эталонных строений, покрытых маской не менее чем наполовину."""
    n, labels = cv2.connectedComponents((reference > 0).astype(np.uint8), connectivity=CONNECTIVITY)
    if n <= 1:
        return float("nan")
    total = np.bincount(labels.ravel(), minlength=n)[1:]
    hit = np.bincount(labels[mask > 0], minlength=n)[1:]
    return float(np.mean(hit / total >= COVER_SHARE))
