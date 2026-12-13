"""CPU benchmarking in isolated processes. Run from the Fruits project root."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import cv2 as cv
import numpy as np
import edge
import segment
from evaluate import score

PROFILES = ('baseline','one','reuse','smart','half','quarter','compact')


def peak_mib():
    if sys.platform == 'win32':
        import ctypes as c
        from ctypes import wintypes as w

        class Counters(c.Structure):
            _fields_ = [('cb',w.DWORD),('faults',w.DWORD),('peak',c.c_size_t),
                        ('other',c.c_size_t * 7)]
        info = Counters()
        info.cb = c.sizeof(info)
        handle = c.windll.kernel32.GetCurrentProcess
        handle.restype = w.HANDLE
        query = c.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo
        query.argtypes = [w.HANDLE,c.POINTER(Counters),w.DWORD]
        query.restype = w.BOOL
        if not query(handle(),c.byref(info),info.cb):
            raise c.WinError(c.get_last_error())
        return info.peak / 1048576
    # Linux getrusage can carry the launching process high-water mark.
    status = Path('/proc/self/status')
    if sys.platform.startswith('linux') and status.exists():
        for line in status.read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1])/1024
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1048576 if sys.platform == 'darwin' else 1024)


def divisor(profile, shape):
    if profile in ('smart','compact'):
        return 4 if max(shape) >= 2560 else 2 if max(shape) >= 1280 else 1
    return {'half':2,'quarter':4}.get(profile,1)


def save(path, rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def worker(profile, jobs, runs, out):
    cv.ocl.setUseOpenCL(False)
    if profile != 'baseline':
        cv.setNumThreads(1)
    detector = segment.detect if profile in ('baseline','one') else edge.detect
    if profile == 'compact':
        from functools import partial
        detector = partial(edge.detect,compact=True)
    details, samples = [], []
    cpu = wall = 0.
    for job in jobs:
        path = Path(job['path'])
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != job['hash']:
            raise ValueError('File changed during benchmark')
        div = divisor(profile,job['shape'])

        def once():
            start = time.perf_counter()
            frame = edge.decode(data,div)
            mid = time.perf_counter()
            rows = edge.restore(detector(frame),job['shape'],frame.shape)
            end = time.perf_counter()
            return rows,frame.shape[:2],(mid-start)*1000,(end-mid)*1000

        reference, shape, _, _ = once()
        local = []
        t0, c0 = time.perf_counter(), time.process_time()
        for _ in range(runs):
            rows, _, dec, det = once()
            local.append((dec,det,rows == reference))
        cpu += time.process_time()-c0
        wall += time.perf_counter()-t0
        for i,(dec,det,same) in enumerate(local):
            samples.append(dict(file=str(path),run=i+1,decode_ms=dec,detect_ms=det,
                                total_ms=dec+det,same_as_warmup=same))
        result = score(job['ref'],reference,job['shape'][1])
        details.append(dict(file=str(path),divisor=div,width=shape[1],height=shape[0],
                            predictions=len(reference),references=len(job['ref']),
                            median_ms=round(float(np.median([d+t for d,t,_ in local])),2),
                            stable=all(item[2] for item in local),**result))
    peak = peak_mib()
    totals = [s['total_ms'] for s in samples]
    correct = sum(r['correct'] for r in details)
    pred = sum(r['predictions'] for r in details)
    truth = sum(r['references'] for r in details)
    summary = dict(profile=profile,cv_threads=cv.getNumThreads(),runs_per_image=runs,
                   median_ms=round(float(np.median(totals)),2),
                   p95_ms=round(float(np.percentile(totals,95)),2),
                   images_per_s=round(len(totals)/wall,2),
                   cpu_pct_one_core=round(cpu/wall*100,1),peak_mib=round(peak,1),
                   correct=correct,predictions=pred,references=truth,
                   precision=round(correct/pred,4) if pred else '',
                   recall=round(correct/truth,4) if truth else '',
                   f1=round(2*correct/(truth+pred),4) if truth+pred else '',
                   exact_images=sum(r['exact'] for r in details),
                   stable=all(r['stable'] for r in details))
    save(out/(profile+'_images.csv'),details)
    save(out/(profile+'_runs.csv'),samples)
    print(json.dumps(summary))


def main():
    if sys.argv[1:2] == ['_worker']:
        worker(sys.argv[2],json.load(sys.stdin),int(sys.argv[3]),Path(sys.argv[4]))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=int,default=20)
    p.add_argument('--profiles',nargs='+',choices=PROFILES,default=PROFILES)
    p.add_argument('--crate',type=Path,default=Path('images/fruit.jpg'))
    p.add_argument('--folder',type=Path,default=Path('images/unseen'))
    p.add_argument('--crate-refs',type=Path,default=Path('outputs/evaluation'))
    p.add_argument('--refs',type=Path,default=Path('outputs/unseen'))
    p.add_argument('--out',type=Path,default=Path('outputs/phase12'))
    args = p.parse_args()
    if args.runs < 1:
        p.error('Use at least one run')
    files = sorted(f for f in args.folder.glob('*') if f.suffix.lower() in {'.jpg','.jpeg','.png','.webp'})
    if not files:
        p.error(f'No photos in {args.folder}')
    jobs = []
    for path,root in [(args.crate,args.crate_refs)] + [(f,args.refs) for f in files]:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        ref = root / (path.stem+'_'+digest[:10]) / 'reference.json'
        if not ref.exists():
            p.error(f'Missing {ref}. Use the original evaluated files and clicks.')
        jobs.append(dict(path=str(path),hash=digest,shape=edge.decode(data,1).shape[:2],
                         ref=json.loads(ref.read_text())))
    args.out.mkdir(exist_ok=True,parents=True)
    meta = dict(system=platform.platform(),machine=platform.machine(),logical_cpus=os.cpu_count(),
                python=platform.python_version(),opencv=cv.__version__,numpy=np.__version__,
                runs=args.runs,profiles=args.profiles,inputs=[j['hash'] for j in jobs])
    (args.out/'environment.json').write_text(json.dumps(meta,indent=2))
    results = []
    for profile in args.profiles:
        print('Testing',profile,flush=True)
        env = os.environ.copy()
        if profile != 'baseline':
            env.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
        run = subprocess.run([sys.executable,__file__,'_worker',profile,str(args.runs),str(args.out)],
                             input=json.dumps(jobs),text=True,stdout=subprocess.PIPE,check=True,env=env)
        results.append(json.loads(run.stdout))
        save(args.out/'summary.csv',results)
        print(results[-1],flush=True)
    print((args.out/'summary.csv').resolve())


if __name__ == '__main__':
    main()
