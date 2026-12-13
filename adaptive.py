"""Classical multiscale fruit detection. No training data or models."""
import cv2 as cv
import numpy as np
from crate import annotate


def circles(img, sat):
    """Vote on three planes, then check radial edges in 96 directions.""" 
    h,w = sat.shape
    size = max(h,w)
    candidates = []
    gradients = []
    for channel in (cv.cvtColor(img,cv.COLOR_BGR2GRAY),sat,img[:,:,1]):
        plane = cv.GaussianBlur(channel,(0,0),1.6)
        found = cv.HoughCircles(plane,cv.HOUGH_GRADIENT,1.25,.047*size,
                                param1=54,param2=23,minRadius=int(.045*size),
                                maxRadius=int(.18*size))
        if found is not None:
            candidates.extend(found[0][:65])
        gradients.append((cv.Sobel(plane,cv.CV_32F,1,0),cv.Sobel(plane,cv.CV_32F,0,1)))
    # A circular boundary has strong radial and weak tangential gradient.
    angle = np.arange(96)*np.pi/48
    u,v = np.cos(angle),np.sin(angle)
    for x,y,r in candidates:
        if min(x,w-x,y,h-y)<.46*r:
            continue
        radial = r*np.linspace(.91,1.09,11)[:,None]
        ix,iy = np.rint(x+radial*u).astype(int),np.rint(y+radial*v).astype(int)
        inside = (ix>=0)&(iy>=0)&(ix<w)&(iy<h)
        ix,iy = ix.clip(0,w-1),iy.clip(0,h-1)
        support = np.zeros_like(inside)
        for gx,gy in gradients:
            dx,dy = gx[iy,ix], gy[iy,ix]
            support |= abs(dx*u+dy*v)>np.maximum(45,3*abs(dx*v-dy*u))
        strength = (support&inside).any(axis=0).mean()
        if strength>=.42:
            yield float(strength),*map(round,(x,y,r))


def detect(photo):
    """Accept one BGR frame. Return JSON-safe measurements in original pixels."""
    if photo is None or photo.ndim != 3 or photo.shape[2] != 3 or not photo.size:
        raise ValueError("Expected a nonempty BGR image")
    oh,ow = photo.shape[:2]
    scale = 640/max(oh,ow)
    if scale * min(oh,ow) < 16:
        raise ValueError("Image too narrow for circle detection")
    img = cv.resize(photo,None,fx=scale,fy=scale,interpolation=cv.INTER_AREA)
    hue,sat,val = cv.split(cv.cvtColor(img,cv.COLOR_BGR2HSV))
    h,w = sat.shape
    gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    dip_limit = 40 * max(.6, float(np.percentile(val,99))/255)
    rows = []
    accepted = []
    for strength,x,y,r in sorted(circles(img,sat),reverse=True):
        # Keep the strongest arc when several channels propose the same fruit.
        if any(np.hypot(x-a,y-b)<.64*(r+c) for a,b,c in accepted):
            continue
        a,b,c,d = max(0,x-r),max(0,y-r),min(w,x+r),min(h,y+r)
        roi = np.s_[b:d,a:c]
        yy,xx = np.ogrid[b:d,a:c]
        core = (xx-x)**2+(yy-y)**2 < (.60*r)**2
        valid = core & (sat[roi]>45) & (val[roi]>35)
        hues = hue[roi][valid]
        if len(hues)<.45*core.sum():
            continue
        red = float(np.mean((hues<=7)|(hues>=170)))
        green = float(np.mean((hues>=25)&(hues<=80)))
        orange = float(np.mean((hues>=8)&(hues<=24)))
        # Green foliage can mimic apple skin. Demand stronger edges there.
        if green>.55 and strength<.52:
            continue
        if np.mean((hues>40)&(hues<=80))>.5 and strength<.6:
            continue
        if red+orange+green < .78:
            continue
        # Look for a local dark notch above the centre, between two lighter sides.
        smooth = cv.GaussianBlur(gray[roi],(0,0),r*.09)
        k = round(.31*r)
        dip = cv.subtract(np.minimum(smooth[:,:-2*k],smooth[:,2*k:]),smooth[:,k:-k])
        upper = (abs(xx[:,k:-k]-x)<.27*r)&(yy>y-.92*r)&(yy<y-.32*r)
        score = int(dip[upper].max(initial=0))
        if red+green >= .55 or score>=dip_limit:
            label='Apple'
        elif orange>=.55:
            label='Orange'
        else:
            label='Review'
        accepted.append((x,y,r))
        rows.append(dict(label=label, support=round(strength,3), red=round(red,3),
                         green=round(green,3),orange=round(orange,3), dip=score,
                         cx=round(x/scale),cy=round(y/scale),radius=round(r/scale)))
    rows.sort(key=lambda q:(q['cy'],q['cx']))
    for i,row in enumerate(rows,1):
        row['id'] = i
    return rows


def main():
    """Reuse the existing scoring and timing protocol in a separate output tree."""
    import argparse
    import hashlib
    from pathlib import Path
    import shutil
    import sys
    import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path)
    source.add_argument('--folder', type=Path)
    parser.add_argument('--refs', type=Path, help='Previous evaluation directory')
    parser.add_argument('--out', type=Path, default=Path('outputs/adaptive'))
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--stress', action='store_true')
    parser.add_argument('--mark', action='store_true')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('Use at least one run')
    if args.image and not args.image.is_file():
        parser.error(f'Missing image {args.image}')
    if args.folder and not args.folder.is_dir():
        parser.error(f'Missing folder {args.folder}')
    if args.refs:
        if args.refs.resolve() == args.out.resolve() or args.mark:
            parser.error('Use separate input and output folders and omit --mark with --refs')
        files = [args.image] if args.image else [
            f for f in args.folder.iterdir()
            if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}]
        for file in files:
            key = file.stem + '_' + hashlib.sha256(file.read_bytes()).hexdigest()[:10]
            ref = args.refs / key / 'reference.json'
            if not ref.is_file():
                parser.error(f'No saved clicks for {file} at {ref}')
            target = args.out / key / 'reference.json'
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != ref.read_bytes():
                parser.error(f'Different references in {target}. Choose another --out')
            if not target.exists():
                shutil.copyfile(ref, target)
    # Only replace the detector for this call. Leave evaluate.py and crate.py intact.
    previous = evaluate.crate
    try:
        evaluate.crate = sys.modules[__name__]
        evaluate.run(args)
    finally:
        evaluate.crate = previous


if __name__ == '__main__':
    main()
