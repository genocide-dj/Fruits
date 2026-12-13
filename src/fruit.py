"""Single photo, fixed blue surface, red apples and oranges. No learned weights."""
import math
import cv2 as cv
import numpy as np

# OpenCV standard 8-bit HSV hue ranges. Change only after inspecting the mask.
BLUE_MIN, BLUE_MAX = 88, 136
RED_END, RED_START, ORANGE_END = 7, 170, 22
MIN_COVERAGE, MIN_VOTE, MIN_LEAD = .40, .60, .20


def disk(radius):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2*radius+1,)*2)


def foreground(hsv):
    blue = cv.inRange(hsv, (BLUE_MIN, 42, 15), (BLUE_MAX, 255, 255))
    border = np.concatenate([blue[:3].ravel(), blue[-3:].ravel(),
                             blue[:, :3].ravel(), blue[:, -3:].ravel()])
    coverage = float(np.mean(border > 0))
    if coverage < .55:
        raise ValueError(f'Only {coverage:.0%} of the border looks blue. '
                         'Crop to the matte blue sheet and leave its edges visible.')
    mask = cv.morphologyEx(cv.bitwise_not(blue), cv.MORPH_OPEN, disk(2))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, disk(3))
    # Fill enclosed holes, e.g. small patches of glare or blue stickers.
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(mask, contours, -1, 255, cv.FILLED)
    return mask


def separate(component, crop):
    """Return one label map for this connected region and its seed centres."""
    padded = cv.copyMakeBorder(component, 1, 1, 1, 1, cv.BORDER_CONSTANT, value=0)
    distance = cv.distanceTransform(padded, cv.DIST_L2, 5)[1:-1, 1:-1]
    smooth = cv.GaussianBlur(distance, (5, 5), 1.2)
    radius = float(smooth.max())
    maxima = cv.dilate(smooth, disk(max(3, int(radius*.38))))
    peaks = ((smooth >= maxima-.05) & (smooth >= radius*.50)).astype('uint8')
    centres = cv.connectedComponentsWithStats(peaks)[3][1:]
    ranked = sorted([(round(x), round(y)) for x, y in centres],
                    key=lambda p: -smooth[p[1], p[0]])
    seeds = []
    for point in ranked:
        if all(math.dist(point, old) > 1.10*radius for old in seeds):
            seeds.append(point)
    if len(seeds) <= 1:
        return (component > 0).astype('int32'), seeds

    # Give every seed a unique marker. Watershed puts boundaries at image edges.
    markers = np.zeros(component.shape, np.int32)
    markers[component == 0] = 1
    for i, (x, y) in enumerate(seeds, 2):
        cv.circle(markers, (x, y), max(1, int(distance[y, x]*.42)), i, -1)
    cv.watershed(crop.copy(), markers)
    labels = np.where((markers > 1) & (component > 0), markers-1, 0).astype('int32')
    # Restore any foreground claimed by the background or watershed ridges.
    ys, xs = np.where((component > 0) & (labels == 0))
    best = np.full(len(xs), np.inf)
    for i, (x, y) in enumerate(seeds, 1):
        d = ((xs-x)**2 + (ys-y)**2) / max(1, distance[y,x]**2)
        better = d < best
        labels[ys[better], xs[better]] = i
        best[better] = d[better]
    return labels, seeds


def describe(hsv, region, clipped):
    contours, _ = cv.findContours(region, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv.contourArea)
    perimeter = cv.arcLength(contour, True)
    circularity = 4*math.pi*cv.contourArea(contour) / max(1, perimeter**2)
    inside = cv.erode(region, disk(2)) > 0
    h, s, v = cv.split(hsv)
    usable = inside & (s >= 55) & (v >= 40)
    n = np.count_nonzero(usable)
    coverage = n / max(1, np.count_nonzero(inside))
    red = np.count_nonzero(usable & ((h <= RED_END) | (h >= RED_START))) / max(1, n)
    orange = np.count_nonzero(usable & (h > RED_END) & (h <= ORANGE_END)) / max(1, n)
    reason = ''
    if clipped:
        reason = 'touches image edge'
    elif circularity < .45:
        reason = 'irregular outline'
    elif coverage < MIN_COVERAGE:
        reason = 'too few usable pixels'
    elif max(red, orange) < MIN_VOTE or abs(red-orange) < MIN_LEAD:
        reason = 'ambiguous colour'
    label = 'Review' if reason else ('Apple' if red > orange else 'Orange')
    return dict(label=label, red=round(red,3), orange=round(orange,3),
                coverage=round(coverage,3), circularity=round(circularity,3), reason=reason)


def detect(photo, limit=960):
    """Boxes use original pixels [x1,x2) by [y1,y2). Debug images use working pixels."""
    oh, ow = photo.shape[:2]
    scale = min(1., limit/max(oh, ow))
    image = cv.resize(photo, (max(1, round(ow*scale)), max(1, round(oh*scale))),
                      interpolation=cv.INTER_AREA)
    height, width = image.shape[:2]
    hsv = cv.cvtColor(cv.GaussianBlur(image, (5,5), 0), cv.COLOR_BGR2HSV)
    mask = foreground(hsv)
    count, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    min_area = max(80, .0015*width*height)
    output = []
    preview = np.zeros_like(image)
    palette = [(84,166,238), (187,115,70), (140,203,65), (184,98,219), (133,210,201)]
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if area < min_area:
            continue
        roi = np.s_[max(0,y-4):y+h+4, max(0,x-4):x+w+4]
        ox, oy = max(0,x-4), max(0,y-4)
        component = (labels[roi] == i).astype('uint8')*255
        parts, seeds = separate(component, image[roi])
        for number in range(1, int(parts.max())+1):
            region = (parts == number).astype('uint8')*255
            if cv.countNonZero(region) < min_area:
                continue
            a,b,r,t = cv.boundingRect(region)
            x1,y1 = ox+a, oy+b
            x2,y2 = x1+r, y1+t
            clipped = x1 == 0 or y1 == 0 or x2 == width or y2 == height
            info = describe(hsv[roi], region, clipped)
            info.update(x1=round(x1*ow/width), y1=round(y1*oh/height),
                        x2=round(x2*ow/width), y2=round(y2*oh/height))
            preview[roi][region > 0] = palette[len(output)%len(palette)]
            output.append(info)
        for a,b in seeds:
            cv.circle(preview, (ox+a,oy+b), 4, (255,255,255), -1)
    output.sort(key=lambda row: (row['y1'],row['x1']))
    for i, row in enumerate(output, 1):
        row['id'] = i
    return output, mask, preview