"""Classical detection for a tightly framed landscape photo of fruit in a crate.
Run: python crate.py --image images/fruit.webp --show
This mode leaves the original blue-sheet detector unchanged.
"""
import argparse
import csv
from pathlib import Path
from collections import Counter

import cv2 as cv
import numpy as np


def search(image):
    """Vote for circular arcs at several smoothing levels. Merge matching centres."""
    w = image.shape[1]
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    groups = []
    for plane in (gray, image[:,:,1], image[:,:,2]):
        for sigma in (1.2, 1.6, 2.1):
            smooth = cv.GaussianBlur(plane, (0,0), sigma)
            circles = cv.HoughCircles(smooth, cv.HOUGH_GRADIENT, 1.2, w*.117,
                                      param1=65, param2=19, minRadius=round(.066*w),
                                      maxRadius=round(.115*w))
            if circles is None:
                continue
            for x,y,r in circles[0]:
                if x < .45*r or x > w-.45*r or y < r:
                    continue
                closest = min(groups, key=lambda g: np.linalg.norm(np.median(g,0)[:2]-[x,y]), default=None)
                if closest is not None and np.linalg.norm(np.median(closest,0)[:2]-[x,y]) < w*.065:
                    closest.append((x,y,r))
                else:
                    groups.append([(x,y,r)])
    return [(*map(int,np.rint(np.median(g,0))),len(g)) for g in groups if len(g)>=3]


def detect(photo):
    oh,ow = photo.shape[:2]
    w = 960
    h = round(oh*w/ow)
    if h > 1600:
        raise ValueError('Crop the photo around the crate in landscape orientation.')
    img = cv.resize(photo,(w,h),interpolation=cv.INTER_AREA)
    hue,sat,val = cv.split(cv.cvtColor(img,cv.COLOR_BGR2HSV))
    gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    rows = []
    for x,y,r,votes in search(img):
        # Sample the interior to limit contamination from touching neighbours.
        a,b,c,d = max(0,x-r),max(0,y-r),min(w,x+r),min(h,y+r)
        roi = np.s_[b:d,a:c]
        yy,xx = np.ogrid[b:d,a:c]
        core = (xx-x)**2+(yy-y)**2 < (.60*r)**2
        valid = core & (sat[roi]>55) & (val[roi]>45)
        hues = hue[roi][valid]
        if len(hues)<.48*core.sum():
            continue
        red = float(np.mean((hues<=7)|(hues>=170)))
        orange = float(np.mean((hues>=8)&(hues<=24)))
        if red+orange < .77:
            continue
        # A broad dark depression with lighter skin on both sides suggests an apple.
        smooth = cv.GaussianBlur(gray[roi],(0,0),r*.09)
        k = round(.31*r)
        dip = cv.subtract(np.minimum(smooth[:,:-2*k],smooth[:,2*k:]),smooth[:,k:-k])
        upper = (abs(xx[:,k:-k]-x)<.27*r)&(yy>y-.92*r)&(yy<y-.32*r)
        score = int(dip[upper].max(initial=0))
        if red >= .60:
            label, reason = 'Apple','red skin'
        elif score >= 32:
            label, reason = 'Apple','stem depression'
        elif orange >= .60:
            label, reason = 'Orange','orange skin'
        else:
            label, reason = 'Review','mixed colour'
        rows.append(dict(label=label, reason=reason, votes=votes, red=round(red,3),
                         orange=round(orange,3), dip=score, cx=round(x*ow/w),
                         cy=round(y*oh/h), radius=round(r*ow/w)))
    rows.sort(key=lambda q:(q['cy'],q['cx']))
    for i,row in enumerate(rows,1):
        row['id'] = i
    return rows


def annotate(photo,rows):
    out = photo.copy()
    height,width = photo.shape[:2]
    scale = width/1271
    for p in rows:
        x,y,r = p['cx'],p['cy'],p['radius']
        color = {'Apple':(179,254,131),'Orange':(30,202,255),'Review':(244,172,255)}[p['label']]
        # Show only a central marker and an ID, so overlapping circles stay readable.
        radius = max(4,round(7*scale))
        cv.circle(out,(x,y),radius+2,(28,26,17),-1,cv.LINE_AA)
        cv.circle(out,(x,y),radius,color,-1,cv.LINE_AA)
        text = f"{p['label']} {p['id']:02}"
        size,thickness = max(.35,.56*scale), max(1,round(1.6*scale))
        (tw,th),base = cv.getTextSize(text,0,size,thickness)
        pad = max(4,round(9*scale))
        left = max(0,min(x-tw//2-pad,width-tw-2*pad))
        top = max(0,y-radius-2*pad-th-base-pad)
        cv.rectangle(out,(left,top),(left+tw+2*pad,top+th+base+2*pad),(35,29,21),-1)
        cv.putText(out,text,(left+pad,top+pad+th),0,size,color,thickness,cv.LINE_AA)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('outputs/crate'))
    parser.add_argument('--show',action='store_true')
    args = parser.parse_args()
    if not args.image.is_file() or not args.image.stat().st_size:
        parser.error(f'File missing or empty: {args.image}')
    image = cv.imdecode(np.fromfile(str(args.image),np.uint8),cv.IMREAD_COLOR)
    if image is None:
        parser.error('Could not decode the image')
    rows = detect(image)
    result = annotate(image,rows)
    args.out.mkdir(parents=True,exist_ok=True)
    cv.imencode('.jpg',result,[cv.IMWRITE_JPEG_QUALITY,96])[1].tofile(str(args.out/'labelled.jpg'))
    with (args.out/'detections.csv').open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames='id label cx cy radius red orange dip votes reason'.split())
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(p['label'] for p in rows)
    print(f"Apples: {counts['Apple']} | Oranges: {counts['Orange']} | Review: {counts['Review']} | Total: {len(rows)}")
    print(args.out.resolve())
    if args.show:
        factor = min(1.,1100/result.shape[1],700/result.shape[0])
        cv.imshow('Fruit candidates | press any key',cv.resize(result,None,fx=factor,fy=factor))
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == '__main__':
    main()
