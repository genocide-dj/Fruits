"""Split warm and green skin pixels and cut at strong image edges."""
import cv2 as cv
import numpy as np


def disk(n):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (n, n))


def masks(hsv, light):
    h, s, v = cv.split(hsv)
    white = np.mean((s < 45) & (v > 195)) > .17
    # A large area of pale warm background can merge with orange fruit.
    warm = np.mean((h < 24) & (s > 68) & (s < 160)) > .30
    valid = (v > (65 if white else 78)) & (s > (48 if white else (200 if warm else 97)))
    edges = cv.Canny(cv.GaussianBlur(light,(0,0),2), *( (130, 240) if warm else (75, 145) ))
    barriers = cv.dilate(edges, disk(5))
    result = []
    for band in [(h <= 24) | (h >= 168), (h >= 25) & (h <= 60)]:
        mask = np.uint8(valid & band) * 255
        mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, disk(39 if warm else 23))
        mask[barriers > 0] = 0
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, disk(19))
        result.append(mask)
    return result
