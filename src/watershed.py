"""Find distance maxima, suppress nearby peaks and split using markers."""
import cv2 as cv
import numpy as np
from .segmentation import disk


def split(img, masks):
    fg = np.maximum.reduce(masks)
    peaks = []
    distance = np.zeros_like(fg, np.float32)
    for mask in masks:
        # Padding prevents infinite distances on solid foreground.
        dt = cv.distanceTransform(np.pad(mask, 1), cv.DIST_L2, 5)[1:-1, 1:-1]
        dt = cv.GaussianBlur(dt, (0, 0), 4)
        distance = np.maximum(distance, dt)
        ys, xs = np.where((dt >= cv.dilate(dt, disk(35))) & (dt > 15))
        peaks.extend((float(dt[y,x]), int(x), int(y)) for x,y in zip(xs,ys))
    seeds = []
    markers = np.zeros_like(fg, np.int32)
    markers[cv.dilate(fg, disk(15)) == 0] = 1
    for r, x, y in sorted(peaks, reverse=True):
        if any(np.hypot(x-a, y-b) < max(40, 1.25*c) for c,a,b in seeds):
            continue
        seeds.append((r,x,y))
        cv.circle(markers, (x,y), max(3, round(.28*r)), len(seeds)+1, -1)
    if seeds:
        surface = cv.GaussianBlur(img, (7,7), 2)
        cv.watershed(surface, markers)
    return seeds, markers, distance, fg
