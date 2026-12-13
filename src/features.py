"""Measure watershed regions and classify visible skin."""
import cv2 as cv
import numpy as np


def describe(hsv, markers, seeds, scale):
    rows = []
    h,s,v = cv.split(hsv)
    warm = np.mean((h < 24) & (s > 68) & (s < 160)) > .30
    for index, (r,x,y) in enumerate(seeds, 2):
        region = np.uint8(markers == index)
        contours = cv.findContours(region, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[-2]
        if not contours:
            continue
        contour = max(contours, key=cv.contourArea)
        area = cv.contourArea(contour)
        perimeter = cv.arcLength(contour, True)
        solidity = area / max(1, cv.contourArea(cv.convexHull(contour)))
        circ = 4*np.pi*area / max(1, perimeter**2)
        if area < 900 or solidity < .60 or circ < .23:
            continue
        use = (region > 0) & (s > 55) & (v > 55)
        hue = h[use]
        if not hue.size:
            continue
        red = float(np.mean((hue < 8) | (hue >= 168)))
        green = float(np.mean((hue >= 25) & (hue < 70)))
        orange = float(np.mean((hue >= 8) & (hue < 25)))
        # Blend the interior seed and region centroid to reduce off-centre peaks.
        m = cv.moments(contour)
        x = .5 * (x + m["m10"]/area)
        y = .5 * (y + m["m01"]/area)
        label = 'Apple' if red+green > (.25 if warm else .35) else 'Orange' if orange > .53 else 'Review'
        rows.append(dict(id=len(rows)+1, label=label, cx=round(x/scale),
                         cy=round(y/scale), radius=round(r/scale),
                         red=round(red,3), green=round(green,3), orange=round(orange,3),
                         solidity=round(solidity,3), circularity=round(circ,3), marker=index))
    return rows
