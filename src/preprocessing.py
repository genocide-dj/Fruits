"""Normalize scale and build colour and edge maps."""
import cv2 as cv
import numpy as np


def prepare(photo):
    if photo is None or photo.ndim != 3 or photo.shape[2] != 3 or not photo.size:
        raise ValueError("Expected a nonempty BGR image")
    h, w = photo.shape[:2]
    scale = 640 / max(h, w)
    if min(h, w) * scale < 20:
        raise ValueError("Crop to a less extreme aspect ratio")
    img = cv.resize(photo, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    smooth = cv.GaussianBlur(img, (7, 7), 1.5)
    hsv = cv.cvtColor(smooth, cv.COLOR_BGR2HSV)
    lab = cv.cvtColor(smooth, cv.COLOR_BGR2LAB)
    light = cv.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
    return img, hsv, light, scale
