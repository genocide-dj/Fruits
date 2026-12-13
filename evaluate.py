"""Offline evaluation for Fruits. No model training or detector changes.
Examples: python evaluate.py --image images/fruit.jpg --stress
          python evaluate.py --folder images/unseen --mark --runs 5
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

import crate


def variants(image, stress):
    yield 'original', image
    if stress:
        yield 'darker', cv.convertScaleAbs(image, alpha=.65)
        yield 'brighter', cv.convertScaleAbs(image, alpha=1.25)
        yield 'blur', cv.GaussianBlur(image, (0, 0), 2.0)
        yield 'jpeg50', cv.imdecode(cv.imencode('.jpg', image,
                                  [cv.IMWRITE_JPEG_QUALITY, 50])[1], cv.IMREAD_COLOR)
        # Keep the image dimensions fixed so reference points stay valid.
        small = cv.resize(image, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
        yield 'half_detail', cv.resize(small, image.shape[1::-1])


def mark(image, previous):
    """Manual assessment only. These clicks never enter the detector."""
    points = list(previous)
    h, w = image.shape[:2]
    s = min(1, 1100/w, 650/h)
    base = cv.resize(image, None, fx=s, fy=s)
    title = 'Evaluation only | Left: apple  Right: orange  U: undo  C: clear  Enter: save  Esc: cancel'

    def click(event, x, y, flags, param):
        if event in (cv.EVENT_LBUTTONDOWN, cv.EVENT_RBUTTONDOWN):
            label = 'Apple' if event == cv.EVENT_LBUTTONDOWN else 'Orange'
            points.append([round(x/s), round(y/s), label])

    cv.namedWindow(title)
    cv.setMouseCallback(title, click)
    try:
        while True:
            panel = base.copy()
            for x,y,name in points:
                p = round(x*s),round(y*s)
                cv.circle(panel,p,11,(24,24,24),-1)
                cv.putText(panel,name[0],(p[0]-6,p[1]+6),0,.5,(255,255,255),2)
            cv.imshow(title,panel)
            key = cv.waitKey(25) & 255
            if key in (10,13):
                return points
            if key == 27 or cv.getWindowProperty(title,cv.WND_PROP_VISIBLE)<1:
                raise SystemExit('Marking cancelled')
            if key in (85,117) and points:
                points.pop()
            if key in (67,99):
                points.clear()
    finally:
        cv.destroyAllWindows()


def score(reference, rows, width):
    """Match nearest centres one-to-one within 4% of image width, ignoring class."""
    possible = []
    for i,(x,y,label) in enumerate(reference):
        for j,row in enumerate(rows):
            distance = np.hypot(x-row['cx'],y-row['cy'])
            if distance <= .04*width:
                possible.append((distance,i,j))
    used_ref, used_rows = set(), set()
    wrong = 0
    for _,i,j in sorted(possible):
        if i in used_ref or j in used_rows:
            continue
        used_ref.add(i)
        used_rows.add(j)
        wrong += int(reference[i][2] != rows[j]['label'])
    correct = len(used_ref)-wrong
    return dict(correct=correct, missed=len(reference)-len(used_ref),
                extra=len(rows)-len(used_rows), wrong_or_review=wrong,
                precision=round(correct/len(rows),4) if rows else '',
                recall=round(correct/len(reference),4) if reference else '',
                exact=(correct == len(rows) == len(reference)))


def run(args):
    files = [args.image] if args.image else sorted(
        p for p in args.folder.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
    if not files:
        raise SystemExit('No input photos found.')
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for file in files:
        data = file.read_bytes()
        photo = cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR) if data else None
        if photo is None:
            raise SystemExit(f'Cannot decode {file}')
        folder = args.out / (file.stem+'_'+hashlib.sha256(data).hexdigest()[:10])
        folder.mkdir(exist_ok=True)
        path = folder/'reference.json'
        ref = json.loads(path.read_text()) if path.exists() else None
        if args.mark:
            ref = mark(photo, ref or [])
            path.write_text(json.dumps(ref,indent=2))
        for variant,image in variants(photo,args.stress):
            times = []
            record = dict(file=file.name, variant=variant)
            try:
                if args.runs > 1:
                    crate.detect(image)  # warm-up, excluded
                for _ in range(args.runs):
                    start = perf_counter()
                    rows = crate.detect(image)
                    times.append((perf_counter()-start)*1000)
                counts = Counter(row['label'] for row in rows)
                record.update(apples=counts['Apple'],oranges=counts['Orange'],
                              review=counts['Review'],total=len(rows),
                              median_ms=round(float(np.median(times)),2),
                              p95_ms=round(float(np.percentile(times,95)),2) if args.runs>=20 else '')
                if ref is not None:
                    record.update(score(ref,rows,image.shape[1]))
                marked = crate.annotate(image,rows)
                cv.imencode('.jpg',marked)[1].tofile(str(folder/(variant+'.jpg')))
                (folder/(variant+'.json')).write_text(json.dumps(rows,indent=2))
                print(file.name, variant, counts, 'median ms',record['median_ms'],
                      'exact',record.get('exact','unscored'))
            except (ValueError,cv.error) as error:
                record['error'] = str(error)
                print(file.name,variant,'FAILED',error)
            results.append(record)
    with (args.out/'summary.csv').open('w',newline='',encoding='utf8') as f:
        fields = ('file variant apples oranges review total median_ms p95_ms correct '
                  'missed extra wrong_or_review precision recall exact error').split()
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print('Summary:', (args.out/'summary.csv').resolve())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--image',type=Path)
    inputs.add_argument('--folder',type=Path)
    p.add_argument('--out',type=Path,default=Path('outputs/evaluation'))
    p.add_argument('--stress',action='store_true',help='Five extra variants of each photo')
    p.add_argument('--mark',action='store_true',help='Click fruit centres to score predictions')
    p.add_argument('--runs',type=int,default=1)
    args = p.parse_args()
    if args.runs<1:
        p.error('--runs must be positive')
    run(args)