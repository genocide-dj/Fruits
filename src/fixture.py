"""Synthetic test fixture only. The detector has no access to these positions."""
import cv2 as cv
import numpy as np

RED = (40, 35, 190)
ORANGE = (20, 125, 245)
BLUE = (166, 93, 23)


def scene():
    image = np.full((640, 900, 3), BLUE, np.uint8)
    for i, (x, y, r) in enumerate([
        (150,115,75), (435,106,68), (720,120,78),
        (196,318,68), (330,318,68), (694,321,72),
        (151,519,65), (473,510,82), (736,518,69)
    ]):
        cv.circle(image, (x,y), r, RED if i%2 == 0 else ORANGE, -1)
        cv.circle(image, (x-r//3,y-r//3), r//7, (245,245,245), -1)
    return image