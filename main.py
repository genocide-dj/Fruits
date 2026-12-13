"""Run from the project root. Use --demo, --image images/fruit.jpg or --camera 0."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import time

import cv2 as cv
import numpy as np

from src.fruit import detect


def take_photo(index):
    cap = cv.VideoCapture(index)
    try:
        if not cap.isOpened():
            raise RuntimeError('Camera failed to open. Check the index and Windows permissions.')
        print('Press Space to capture one photo, or Q to cancel.')
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('Cannot read webcam frame.')
            cv.imshow('Fruit capture | SPACE saves one frame', frame)
            key = cv.waitKey(20) & 255
            if key == 32:
                return frame
            if key in (27,81,113):
                raise SystemExit('Capture cancelled.')
    finally:
        cap.release()
        cv.destroyAllWindows()


def annotate(image, rows):
    image = image.copy()
    h,w = image.shape[:2]
    size = max(.42, max(w,h)/1600)
    thick = max(1, round(size*2))
    colours = {'Apple': (70,65,212), 'Orange': (8,123,223), 'Review': (146,55,116)}
    for row in rows:
        a,b,c,d = (row[k] for k in ('x1','y1','x2','y2'))
        colour = colours[row['label']]
        cv.rectangle(image,(a,b),(c-1,d-1),colour,thick+1)
        name = f"{row['label']} {row['id']:02}"
        (tw,th),base = cv.getTextSize(name,0,size,thick)
        pad = max(4, thick*2)
        left = max(0,min(a,w-tw-2*pad))
        top = max(0,b-th-base-2*pad)
        cv.rectangle(image,(left,top),(left+tw+2*pad,top+th+base+2*pad),(41,36,22),-1)
        cv.putText(image,name,(left+pad,top+th+pad),0,size,(255,255,255),thick,cv.LINE_AA)
    return image


def save(path, image):
    cv.imencode(path.suffix, image)[1].tofile(str(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--demo',action='store_true')
    group.add_argument('--image',type=Path)
    group.add_argument('--camera',type=int)
    parser.add_argument('--out', type=Path, help='Output folder. Existing results here are replaced.')
    parser.add_argument('--show',action='store_true')
    args = parser.parse_args()
    if args.demo:
        from src.fixture import scene
        photo, name = scene(), 'demo'
    elif args.image is not None:
        name = args.image.stem
        if not args.image.is_file() or not args.image.stat().st_size:
            parser.error(f'Missing or empty file: {args.image}')
        photo = cv.imdecode(np.fromfile(str(args.image),dtype=np.uint8),cv.IMREAD_COLOR)
        if photo is None:
            parser.error('Use a readable JPG or PNG.')
    else:
        photo, name = take_photo(args.camera), 'camera'
    folder = args.out or Path('outputs')/name
    folder.mkdir(exist_ok=True,parents=True)
    if args.image is None:
        save(folder/'input.png',photo)
    start = time.perf_counter()
    try:
        rows, mask, preview = detect(photo)
    except ValueError as exc:
        parser.error(str(exc))
    ms = (time.perf_counter()-start)*1000
    result = annotate(photo,rows)
    save(folder/'01_mask.png',mask)
    save(folder/'02_instances.png',preview)
    save(folder/'03_labels.jpg',result)
    fields = ['id','label','x1','y1','x2','y2','red','orange','coverage','circularity','reason']
    with (folder/'detections.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    n = Counter(row['label'] for row in rows)
    print(f"Apples: {n['Apple']} | Oranges: {n['Orange']} | Review: {n['Review']} | Regions: {len(rows)}")
    print(f'Detection only: {ms:.1f} ms | Results: {folder.resolve()}')
    if args.show:
        ratio = min(1.,1100/result.shape[1],700/result.shape[0])
        cv.imshow('Fruit labels | press any key to exit',cv.resize(result,None,fx=ratio,fy=ratio))
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == '__main__':
    main()