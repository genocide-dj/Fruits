"""CPU inference for Phase 11. One full-resolution resize."""
from pathlib import Path
import argparse
import json
import cv2 as cv
import numpy as np
import adaptive
import segment
from src.preprocessing import prepare
from src.segmentation import masks
from src.watershed import split
from src.features import describe


def detect(frame, compact=False):
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
        raise ValueError('Expected a BGR image')
    scale = 640 / max(frame.shape[:2])
    if scale * min(frame.shape[:2]) < 20:
        raise ValueError('Image too narrow')
    small = cv.resize(frame, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    method = segment.choose(small)
    if method == 'adaptive':
        search = adaptive.detect
        if compact:
            gray = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
            edges = cv.Canny(cv.GaussianBlur(gray,(5,5),1.2),40,80)
            if np.count_nonzero(edges) > .055 * edges.size:
                from src.compact import detect as search
                method = 'compact'
        rows = search(small)
        for row in rows:
            for key in ('cx','cy','radius'):
                row[key] = round(row[key]/scale)
    else:
        img, hsv, light, _ = prepare(small)
        seeds, markers, _, _ = split(img, masks(hsv, light))
        rows = describe(hsv, markers, seeds, scale)
    for row in rows:
        row['method'] = method
    return rows


def decode(data, div):
    flags = {1:cv.IMREAD_COLOR, 2:cv.IMREAD_REDUCED_COLOR_2, 4:cv.IMREAD_REDUCED_COLOR_4}
    img = cv.imdecode(np.frombuffer(data,np.uint8), flags[div]) if data else None
    if img is None:
        raise ValueError('Image cannot be decoded')
    return img


def restore(rows, original, decoded):
    sx, sy = original[1]/decoded[1], original[0]/decoded[0]
    return [dict(r, cx=round(r['cx']*sx), cy=round(r['cy']*sy),
                 radius=round(r['radius']*(sx+sy)/2)) for r in rows]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--divisor', type=int, choices=[1,2,4], default=1)
    p.add_argument('--out', type=Path, default=Path('outputs/edge'))
    p.add_argument('--compact', action='store_true')
    args = p.parse_args()
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    frame = decode(args.image.read_bytes(), args.divisor)
    rows = detect(frame, args.compact)
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(width=frame.shape[1],height=frame.shape[0],detections=rows)
    (args.out/'detections.json').write_text(json.dumps(result,indent=2))
    cv.imencode('.jpg',segment.annotate(frame,rows))[1].tofile(str(args.out/'labelled.jpg'))
    print('Detections in decoded image coordinates:',len(rows),args.out.resolve())
