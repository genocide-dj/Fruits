"""Phase 10 classification on a smaller working image for dense circle searches."""
import cv2 as cv
import numpy as np
from adaptive import circles


def detect(photo):
    """Accept one BGR frame. Return JSON-safe measurements in original pixels."""
    if photo is None or photo.ndim != 3 or photo.shape[2] != 3 or not photo.size:
        raise ValueError("Expected a nonempty BGR image")
    oh,ow = photo.shape[:2]
    scale = 384/max(oh,ow)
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
