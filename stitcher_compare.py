"""Сравнение со встроенным cv2.Stitcher (только для отчёта; собственный стичер — panorama.py)."""
import glob
import json
import time

import cv2

cv2.ocl.setUseOpenCL(False)        # на этой машине OpenCL-ветка Stitcher падает с CL_OUT_OF_RESOURCES
for name, pattern in (('panorama', 'data/pano_*.jpg'), ('parallax', 'data/parallax_*.jpg')):
    images = [cv2.imread(f) for f in sorted(glob.glob(pattern))]
    start = time.perf_counter()
    status, pano = cv2.Stitcher_create(cv2.Stitcher_PANORAMA).stitch(images)
    seconds = time.perf_counter() - start
    if status == cv2.Stitcher_OK:
        cv2.imwrite('out/%s_cv_stitcher.jpg' % name, pano)
    print(json.dumps(dict(stitcher=name, status=int(status), shape=list(pano.shape) if status == 0 else None,
                          seconds=round(seconds, 2))))
