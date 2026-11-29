"""Дрожание AR: RMS смещения проекций углов опоры между соседними кадрами (только для отчёта)."""
import json
import sys

import cv2
import numpy as np

import panorama as P

reference = P.read_image('data/reference.png')
corners = P.image_corners(reference)
start, length = int(sys.argv[1]), int(sys.argv[2])                    # фрагмент ролика: первый кадр и длина
for alpha in (1.0, 0.4):
    cap = cv2.VideoCapture('data/input_720.mp4')
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    previous, track = None, []
    for _ in range(length):
        ok, frame = cap.read()
        if not ok:
            break
        try:
            H = P.ar_homography(reference, frame)
            previous = P.smooth_homography(previous, H, corners, alpha)
            track.append(P.project(corners, previous))
        except ValueError:
            previous = None
            track.append(None)
    cap.release()
    steps = [np.linalg.norm(q - p, axis=1) for p, q in zip(track, track[1:]) if p is not None and q is not None]
    rms = float(np.sqrt(np.mean(np.concatenate(steps) ** 2))) if steps else None
    print(json.dumps(dict(alpha=alpha, start=start, frames=len(track), found=sum(t is not None for t in track),
                          corner_step_rms_px=rms)))

