# -*- coding: utf-8 -*-
"""Сшивка панорам и наложение текстуры на плоскую опору."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать изображение: ' + str(path))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError('Ошибка кодирования: ' + str(path))
    encoded.tofile(path)


def normalize_points(points):
    """Нормализация Хартли: центроид 0, среднее расстояние sqrt(2)."""
    # центроид, масштаб, матрица T, преобразованные точки
    points = np.asarray(points, np.float64).reshape(-1, 2)
    centre = points.mean(axis=0)                                       # центроид → в начало координат
    mean_dist = np.linalg.norm(points - centre, axis=1).mean()
    if not np.isfinite(mean_dist) or mean_dist < 1e-12:                # все точки совпали — нормировать нельзя
        raise ValueError('Вырожденный набор точек для нормализации')
    scale = np.sqrt(2) / mean_dist                                     # среднее расстояние до центра станет √2
    T = np.float64([[scale, 0, -scale * centre[0]],
                    [0, scale, -scale * centre[1]],
                    [0, 0, 1]])
    return project(points, T), T


def dlt(src, dst):
    """Нормализованный DLT; H отображает src в dst, H[2,2]=1."""
    # A, SVD, денормализация; проверить ранг
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError('Для гомографии нужно не меньше 4 пар точек')
    a, T_src = normalize_points(src)                                   # нормализация Хартли: числа порядка 1, система устойчива
    b, T_dst = normalize_points(dst)
    A = []
    for (x, y), (u, v) in zip(a, b):                                   # по 2 уравнения на пару
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, S, Vt = np.linalg.svd(np.array(A), full_matrices=len(src) == 4)
    if S[7] < 1e-10 * S[0]:                                            # ранг < 8: точки на одной прямой, решение не единственно
        raise ValueError('Вырожденная конфигурация точек (ранг < 8)')
    H = np.linalg.inv(T_dst) @ Vt[-1].reshape(3, 3) @ T_src           # денормализация
    if abs(H[2, 2]) < 1e-15:
        raise ValueError('H[2,2] = 0: нормировать нельзя')
    return H / H[2, 2]


def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    """Свой цикл RANSAC, свой DLT, маска инлаеров в исходном порядке."""
    # выборка 4, ошибка репроекции, лучшая маска, уточнение
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    n = len(src)
    if n < 4 or len(dst) != n:
        raise ValueError('Для RANSAC нужно не меньше 4 пар точек')
    rng = np.random.default_rng(seed)                                  # воспроизводимая случайность
    best = None
    for _ in range(iterations):
        sample = rng.choice(n, 4, replace=False)                       # минимальная выборка: 4 пары
        try:
            H = dlt(src[sample], dst[sample])
        except ValueError:                                             # вырожденная четвёрка — пропустить
            continue
        mask = np.linalg.norm(project(src, H) - dst, axis=1) < threshold   # кто согласен с гипотезой
        if best is None or mask.sum() > best.sum():
            best = mask
    if best is None or best.sum() < 4:
        raise ValueError('RANSAC не нашёл согласованной гомографии')
    H = dlt(src[best], dst[best])                                      # уточнение по всем инлаерам
    mask = np.linalg.norm(project(src, H) - dst, axis=1) < threshold
    if mask.sum() < 4:
        raise ValueError('После уточнения осталось меньше 4 инлаеров')
    return H, mask


def match_points(image1, image2, detector='sift', ratio=0.75):
    """SIFT/ORB и ratio test; вернуть две согласованные Nx2 матрицы."""
    # детектор, подходящая норма, knnMatch и ratio test
    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY) if image1.ndim == 3 else image1
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY) if image2.ndim == 3 else image2
    if detector == 'sift':
        finder, norm = cv2.SIFT_create(), cv2.NORM_L2                  # SIFT: 128 чисел, расстояние L2
    elif detector == 'orb':
        finder, norm = cv2.ORB_create(2000), cv2.NORM_HAMMING          # ORB: 256 бит, расстояние Хэмминга
    else:
        raise ValueError('Детектор: sift или orb')
    kp1, des1 = finder.detectAndCompute(gray1, None)
    kp2, des2 = finder.detectAndCompute(gray2, None)
    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:   # нет признаков — честный отказ
        raise ValueError('Недостаточно ключевых точек')
    good = [pair[0] for pair in cv2.BFMatcher(norm).knnMatch(des1, des2, k=2)
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]   # ratio test Лоу
    if len(good) < 4:
        raise ValueError('После ratio test меньше 4 соответствий')
    p = np.float64([kp1[m.queryIdx].pt for m in good])
    q = np.float64([kp2[m.trainIdx].pt for m in good])
    return p, q


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def feather_blend(images, transforms):
    """H_i: кадр i → система первого кадра; чёрный цвет не означает пустоту."""
    # общий холст, сдвиг, маски покрытия и взвешенная сумма
    corners = np.vstack([project(image_corners(im), H) for im, H in zip(images, transforms)])
    if not np.isfinite(corners).all():
        raise ValueError('Кадр уходит в бесконечность: гомография вырождена')
    x0, y0 = np.floor(corners.min(axis=0) + 1e-6)                     # границы общего холста
    x1, y1 = np.ceil(corners.max(axis=0) - 1e-6)
    width, height = int(x1 - x0) + 1, int(y1 - y0) + 1
    if width * height > 60_000_000:
        raise ValueError('Холст слишком большой: проверьте гомографии')
    shift = np.float64([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]])          # общий сдвиг, чтобы всё попало в положительные координаты
    total = np.zeros((height, width, 3), np.float64)
    weights = np.zeros((height, width), np.float64)
    for im, H in zip(images, transforms):
        h, w = im.shape[:2]
        inside = np.pad(np.ones((h, w), np.uint8), 1)                  # маска покрытия кадра (не по цвету пикселей!)
        feather = cv2.distanceTransform(inside, cv2.DIST_L2, 3)[1:-1, 1:-1]   # вес = расстояние до края кадра
        M = shift @ H
        warped = cv2.warpPerspective(im.astype(np.float64), M, (width, height), flags=cv2.INTER_LINEAR)
        weight = cv2.warpPerspective(feather.astype(np.float64), M, (width, height), flags=cv2.INTER_LINEAR)
        total += warped * weight[..., None]
        weights += weight
    covered = weights > 1e-9
    panorama = np.zeros_like(total)
    panorama[covered] = total[covered] / weights[covered][:, None]     # взвешенное среднее: шов размывается плавно
    return np.clip(np.round(panorama), 0, 255).astype(np.uint8), shift


def smooth_homography(previous, current, corners, alpha=0.4):
    """EMA проекций углов: alpha=1 означает текущий кадр без сглаживания."""
    # сгладить углы, затем восстановить H своим DLT
    if previous is None:                                               # первый кадр или после потери цели
        return np.asarray(current, np.float64) / current[2, 2]
    corners = np.asarray(corners, np.float64)
    smoothed = alpha * project(corners, current) + (1 - alpha) * project(corners, previous)   # EMA положений углов
    return dlt(corners, smoothed)                                      # гомография по сглаженным углам


def overlay(frame, texture, H, opacity=0.8):
    """H переводит углы texture в координаты кадра."""
    # варп текстуры и отдельной маски, альфа-композитинг
    h, w = frame.shape[:2]
    warped = cv2.warpPerspective(texture.astype(np.float64), H, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones(texture.shape[:2], np.float64), H, (w, h), flags=cv2.INTER_LINEAR)
    a = (opacity * mask)[..., None]                                    # маска отдельно: чёрная текстура — тоже текстура
    out = frame.astype(np.float64) * (1 - a) + warped * a
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def cylindrical(image, focal):
    """Проекция кадра на цилиндр радиуса focal (px): поворот камеры вокруг вертикали становится сдвигом.

    Обратный варп: для каждого пикселя цилиндра (θ, h) находим, откуда он в плоском кадре.
    """
    h, w = image.shape[:2]
    cx, cy = (w - 1) / 2, (h - 1) / 2
    v, u = np.indices((h, w), dtype=np.float32)
    theta, height = (u - cx) / focal, (v - cy) / focal
    map_x = (focal * np.tan(theta) + cx).astype(np.float32)
    map_y = (focal * height / np.cos(theta) + cy).astype(np.float32)
    warped = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # Обрезаем пустые поля: покрытие кадра в feather_blend — прямоугольник кадра, а не цвет пикселей.
    half_w = int(np.floor(focal * np.arctan(cx / focal)))              # столбцы, у которых источник внутри кадра
    theta_max = half_w / focal
    margin = int(np.ceil(cy * (1 - np.cos(theta_max)))) + 1           # строки, которые у краёв уходят за кадр
    x0, x1 = max(0, int(round(cx)) - half_w + 1), min(w, int(round(cx)) + half_w)
    return warped[margin:h - margin, x0:x1]


def stitch(images, detector='sift', ratio=0.75, seed=0, cylinder_f=None):
    if cylinder_f:
        images = [cylindrical(im, cylinder_f) for im in images]
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(images)):
        a, b = match_points(images[i], images[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed)
        transforms.append(transforms[-1] @ H)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inlier_ratio=float(mask.mean()),
                            reprojection_px=float(error)))
    # Опорный кадр — средний: искажение перспективы делится между краями поровну.
    # С первым кадром в роли опоры при широком обзоре крайние кадры растягиваются до бесконечности.
    middle = np.linalg.inv(transforms[len(images) // 2])
    transforms = [middle @ H for H in transforms]
    panorama, _ = feather_blend(images, transforms)
    return panorama, reports


def ar_homography(reference, frame, detector='sift'):
    a, b = match_points(reference, frame, detector)
    H, mask = ransac_homography(a, b, iterations=150)
    corners = project(image_corners(reference), H)
    if not np.isfinite(corners).all() or mask.sum() < 8 or mask.mean() < 0.25:
        raise ValueError('Недостаточно согласованных соответствий AR')
    contour = corners.astype(np.float32)
    area_ratio = cv2.contourArea(contour) / (frame.shape[0] * frame.shape[1])
    if not cv2.isContourConvex(contour) or not 0.002 < area_ratio < 2:
        raise ValueError('Некорректная проекция опоры AR')
    return H


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4, display=False):
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError('Не удалось открыть видео/камеру')
    writer, previous, count, tracked = None, None, 0, 0
    tex = cv2.resize(texture, (reference.shape[1], reference.shape[0]))
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            try:
                H = ar_homography(reference, frame, detector)
                previous = smooth_homography(previous, H, image_corners(reference), alpha)
                # Текстура масштабируется в размер опорного изображения.
                frame = overlay(frame, tex, previous)
                tracked += 1
            except ValueError:
                previous = None  # При потере цели старую H не рисуем.
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 15
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError('Не удалось открыть выходное видео')
                writer.write(frame)
            if display:
                cv2.imshow('AR: Esc = выход', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    if not count:
        raise ValueError('Видео не содержит кадров')
    return dict(frames=count, tracked=tracked, fps=count / elapsed)


def main():
    parser = argparse.ArgumentParser(description='HW3: панорама и AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--cylinder-f', type=float, default=None,
                   help='фокус в пикселях: сначала проецировать кадры на цилиндр (широкий обзор)')
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON: src, dst (точные пары)')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--display', action='store_true')
    args = parser.parse_args()
    if args.command == 'panorama':
        image, report = stitch([read_image(p) for p in args.images], args.detector, seed=args.seed,
                               cylinder_f=args.cylinder_f)
        write_image(args.output, image)
        result = dict(shape=list(image.shape), pairs=report)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, alpha=args.alpha, display=args.display)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
