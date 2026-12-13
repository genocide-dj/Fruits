"""Phase 11 marker-based fruit segmentation."""
import cv2 as cv
import numpy as np
from crate import annotate
from src.preprocessing import prepare
from src.segmentation import masks
from src.watershed import split
from src.features import describe


def analyze(photo):
    img, hsv, light, scale = prepare(photo)
    seeds, markers, distance, fg = split(img, masks(hsv, light))
    rows = describe(hsv, markers, seeds, scale)
    return rows, img, markers, distance, fg, seeds


def choose(img):
    """Prefer arcs when colour segmentation is unreliable."""
    h, s, v = cv.split(cv.cvtColor(img, cv.COLOR_BGR2HSV))
    foliage = np.mean((h > 24) & (h < 70) & (s > 80))
    if np.mean(s > 155) > .88 or (foliage > .27 and np.mean(v < 95) > .08):
        return 'adaptive'
    return 'watershed'


def detect(photo, mode='auto'):
    import adaptive
    if mode == 'auto':
        mode = choose(prepare(photo)[0])
    if mode == 'adaptive':
        rows = adaptive.detect(photo)
    elif mode == 'watershed':
        rows = analyze(photo)[0]
    else:
        raise ValueError('Unknown method')
    for row in rows:
        row['method'] = mode
    return rows


def debug_view(photo, rows, mode):
    _, img, markers, distance, fg, seeds = analyze(photo)
    method = choose(img) if mode == 'auto' else mode
    heat = cv.applyColorMap(cv.normalize(distance, None, 0, 255, cv.NORM_MINMAX,
                                          cv.CV_8U), cv.COLORMAP_INFERNO)
    overlay = img.copy()
    overlay[markers == -1] = (255, 255, 0)
    for _, x, y in seeds:
        cv.circle(heat, (x, y), 4, (0, 255, 0), -1)
    final = cv.resize(annotate(photo, rows), img.shape[1::-1], interpolation=cv.INTER_AREA)

    def panel(frame, title):
        frame = cv.copyMakeBorder(frame, 38, 0, 0, 0, cv.BORDER_CONSTANT, value=(35,27,22))
        cv.putText(frame, title, (12,25), 0, .58, (235,245,250), 1, cv.LINE_AA)
        return frame
    return np.vstack((np.hstack((panel(cv.cvtColor(fg, cv.COLOR_GRAY2BGR), '01   Foreground'),
                                 panel(heat, '02   Distance peaks'))),
                      np.hstack((panel(overlay, '03   Watershed boundaries'),
                                 panel(final, f'04   Final | {method} | {len(rows)}')))))

def main():
    """Reuse the existing scoring and timing protocol in a separate output tree."""
    import argparse
    import hashlib
    from pathlib import Path
    import shutil
    import evaluate

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path)
    source.add_argument('--folder', type=Path)
    parser.add_argument('--refs', type=Path, help='Previous evaluation directory')
    parser.add_argument('--out', type=Path, default=Path('outputs/phase11'))
    parser.add_argument('--runs', type=int, default=1)
    parser.add_argument('--stress', action='store_true')
    parser.add_argument('--mark', action='store_true')
    parser.add_argument('--mode', choices=['auto','watershed','adaptive'], default='auto')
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
    from types import SimpleNamespace
    def selected(photo):
        return detect(photo, args.mode)

    previous = evaluate.crate
    try:
        evaluate.crate = SimpleNamespace(detect=selected, annotate=annotate)
        evaluate.run(args)
    finally:
        evaluate.crate = previous

    # Export original-image diagnostics outside timed detector runs.
    files = [args.image] if args.image else sorted(
        p for p in args.folder.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
    for file in files:
        data = file.read_bytes()
        key = file.stem + '_' + hashlib.sha256(data).hexdigest()[:10]
        folder = args.out / key
        image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
        rows = selected(image)
        method = choose(prepare(image)[0]) if args.mode == 'auto' else args.mode
        print(file.name, 'method', method)
        panel = debug_view(image, rows, args.mode)
        cv.imencode('.jpg', panel)[1].tofile(str(folder / 'stages.jpg'))


if __name__ == '__main__':
    main()
