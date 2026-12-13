# Phase 12 | CPU benchmarking

Requires Phase 11 plus the same NumPy and OpenCV packages. Use the original six files and the reference.json files saved by evaluate.py. Do not rename or recompress photos after marking. The runner checks the filename stem and SHA-256 prefix. No reference clicks enter the detector.

## Windows quick start

Run in PowerShell from the project root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe edge.py --image images/fruit.jpg
.\.venv\Scripts\python.exe benchmark.py --runs 2 --profiles baseline reuse --out outputs/smoke12
.\.venv\Scripts\python.exe benchmark.py --runs 20 --out outputs/phase12
Import-Csv .\outputs\phase12\summary.csv | Format-Table -AutoSize
```

Use --crate-refs outputs/phase11/crate --refs outputs/phase11/batch if only the copied Phase 11 references are available. Use different --out paths to keep repeat experiments separate. The standalone edge.py saves labelled.jpg and detections.json in outputs/edge. Its optional --divisor 2 or 4 gives coordinates in the decoded image. Benchmarking always maps results back to original coordinates.

## Compare like with like

| Profile | OpenCV threads | Input decoding | Detector |
|---|---|---|---|
| baseline | runtime default | full | Phase 11 auto |
| one | 1 | full | Phase 11 auto |
| reuse | 1 | full | reuse resized frame |
| smart | 1 | largest divisor in 1, 2, 4 keeping long side at least 640 if possible | reuse |
| half | 1 | half width and height | reuse |
| quarter | 1 | quarter width and height | reuse |
| compact | 1 | smart | reuse plus 384-pixel circle search when edge density exceeds 5.5% |

The new path chooses a detector from a 640-pixel preview. It skips unused colour conversion for the adaptive path and avoids resizing the full image twice. The normal working size is 640 pixels on the long side. Compact reduces only the adaptive branch on edge-heavy images. This threshold was selected on the development photos. Smaller decoded inputs are enlarged internally and can lose detail. JPEG supports reduced decoding. Other codecs may fully decode first. OpenCL is disabled. The limited profiles request one OpenCV thread and one thread in common math libraries. CPU clocks, core affinity, thermals and RAM are unrestricted.

## Read the report

Each profile gets a fresh process. One warm-up per file is excluded from timing. Each image is scored once using its warm-up output. Stable means every measured output matched that output exactly. Treat unstable scores as provisional. Each score uses the existing one-to-one 4% width centre tolerance plus the correct label. All six photos are development examples. F1 uses pooled correct, prediction and reference totals. Check the crate image separately in each profile's images CSV.

* summary.csv contains pooled median and 95th percentile latency, measured serial throughput, CPU, peak memory, and scores. Lower latency is better. Check the slowest files too.
* Each runs CSV separates in-memory decode and detection including coordinate mapping. Disk reads, startup, hashing, scoring, drawing and saving are excluded. Throughput uses the full timed loop including bookkeeping. It is not live camera FPS.
* CPU is process CPU time divided by timed wall time times 100. 100% represents one busy logical CPU. Multithreaded runs can exceed 100%.
* Peak MiB is the worker's lifetime peak resident memory including imports and warm-up, from Windows PeakWorkingSetSize or Linux VmHWM with Unix ru_maxrss fallback. It excludes the controller. The controller performs a full decode to obtain dimensions before launching workers. The benchmark harness needs more RAM than standalone inference.
* environment.json records platform, versions, runs and input hashes. Do not compare times across unlike machines as an optimisation result.

## Validate hardware

On a target with Python, compatible OpenCV and NumPy, copy the project plus the same photos and reference folders. Run python3 benchmark.py --runs 20 --out outputs/target12. Record board model, RAM, cooling, power mode and software versions. Run on stable power with other programs closed. Repeat with a new output folder. Agree on peak memory, latency and accuracy limits before choosing a profile. No target board performance is implied by a laptop benchmark.

## Compact mode

For the six development photos use divisor 4 on fruit_02 and fruit_04 and divisor 1 on the rest to reproduce the compact profile in edge.py. For new photos use 4 for long sides of at least 2560 pixels, 2 for 1280 through 2559, otherwise 1. The benchmark does this automatically from dimensions measured outside the timed loop.

```powershell
.\.venv\Scripts\python.exe edge.py --image images/unseen/fruit_04.jpg --compact --divisor 4 --out outputs/edge/basket
.\.venv\Scripts\python.exe benchmark.py --profiles baseline compact --runs 10 --out outputs/compare12
```

A low CPU percentage alone does not imply shorter processing time. Inspect per-image errors, pooled p95 and throughput together. The two-profile comparison is a useful first run. All seven profiles take longer.
