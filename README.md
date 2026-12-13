# Fruits · Apple and orange detection with OpenCV

Find, label and count individual apples and oranges in one photograph. The detector uses colour, shape and edges. It runs offline on a CPU without training data, model weights or a pretrained detector.

**Start with the demo.** It generates nine objects, including a touching pair, and saves the intermediate masks so you can see how the detector separates them.

![Synthetic input, separated regions and labelled output with five apples and four oranges](docs/figures/demo.png)

[Quick start](#quick-start) · [Photo gallery](#photo-gallery) · [Architecture](#architecture) · [Algorithm details](docs/algorithms.md) · [Windows benchmarks](#windows-benchmarks)

## Quick start

Use Python 3.10 on Windows with PowerShell. The tested environment used Python 3.10.11, OpenCV 5.1.0 and NumPy 2.2.6. The demo needs no camera, external photo or annotation files.

```powershell
git clone https://github.com/genocide-dj/Fruits.git
Set-Location .\Fruits
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --demo
Invoke-Item .\outputs\demo\03_labels.jpg
```

If you already have a configured environment, run just the last two commands from the project root. The expected demo count is **5 apples, 4 oranges and 0 reviews**. Look in `outputs/demo` for the input, mask, separated instances, labels and `detections.csv`.

## Run your own photograph

Place a JPEG at `images/fruit.jpg`. Aim for four or five apples and four or five oranges in one layer. Keep fruit fully in frame and use diffuse light. Start with the automatic detector for a normal tabletop or crate.

```powershell
.\.venv\Scripts\python.exe segment.py --image images/fruit.jpg --out outputs/photo
Get-ChildItem .\outputs\photo -Recurse -Filter stages.jpg | ForEach-Object { Invoke-Item $_.FullName }
```

The image-specific directory contains `original.jpg`, `original.json` and `stages.jpg`. The last panel names the selected detector. The first three panels always show watershed diagnostics, even when the circle detector supplied the final labels. A `Review` label flags an uncertain region.

| Goal | Command from the project root |
|---|---|
| Detect red apples and oranges on a matte blue sheet | `.\.venv\Scripts\python.exe main.py --image images/fruit.jpg --show` |
| Take one blue-sheet webcam photo | `.\.venv\Scripts\python.exe main.py --camera 0 --show` |
| Force watershed to inspect touching fruit | `.\.venv\Scripts\python.exe segment.py --image images/fruit.jpg --mode watershed --out outputs/watershed` |
| Force circular edge detection | `.\.venv\Scripts\python.exe segment.py --image images/fruit.jpg --mode adaptive --out outputs/circles` |
| Run the compact CPU path | `.\.venv\Scripts\python.exe edge.py --image images/fruit.jpg --compact --divisor 1` |
| Run the test suite | `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` |

For webcam capture, press **Space** to take the photo or **Q** to exit. If the blue border check fails, switch to `segment.py` or leave more of the sheet visible. The test suite includes **31 tests** covering segmentation, scoring, image scaling and CPU inference.

The compact command writes `outputs/edge/labelled.jpg` and `detections.json`. Choose divisor 1 for a long side under 1,280 pixels, 2 for 1,280–2,559, or 4 for 2,560 and above to mirror the benchmark. Output coordinates refer to the decoded image.

## Photo gallery

The maps below plot saved detections and human reference clicks from four photographs. A hollow ring marks a reference centre. A filled circle marks an apple prediction and a diamond marks an orange prediction. The maps preserve relative positions without embedding the source photographs.

![Centre maps for the crate, wooden plate, overlapping fruit and woven basket](docs/figures/centres.png)

| Development photo | Automatic path | Marked | Predicted | Correctly located and labelled |
|---|---|---:|---:|---:|
| Crate | Circles | 9 | 9 | **9** |
| Single row | Watershed | 7 | 7 | **7** |
| Wooden plate | Watershed | 5 | 5 | 4 |
| Overlapping fruit | Watershed | 17 | 14 | 9 |
| Woven basket | Circles | 9 | 9 | 2 |
| Crowded assortment | Watershed | 20 | 16 | 12 |
| **Total** | | **67** | **60** | **43** |

The basket illustrates why the count alone can mislead. The detector proposed nine regions for nine fruit, but only two matched both location and class. The crate matched all nine, including under the darker and brighter stress tests. Blur, JPEG compression and reduced detail produced extra detections.

## Architecture

![The blue-sheet, watershed and circle search paths converge on classification and export](docs/figures/architecture.png)

| Module | Responsibility |
|---|---|
| `main.py` and `src/fruit.py` | Capture a single image, remove a blue background and split connected objects. |
| `segment.py` and `src/preprocessing.py` | Prepare a 640-pixel preview and select a detector using colour statistics. |
| `src/segmentation.py`, `src/watershed.py` and `src/features.py` | Build masks, locate interior peaks, split regions and measure shape and colour. |
| `adaptive.py` and `src/compact.py` | Propose circles, verify radial edges and classify their interiors. |
| `edge.py` | Reuse the preview and optionally reduce the circle search to 384 pixels. |
| `evaluate.py` and `benchmark.py` | Score against saved clicks and measure performance in separate worker processes. |

[Read the equations, decision thresholds and worked scoring example](docs/algorithms.md).

## Windows benchmarks

**Compact** gave the highest throughput and lowest peak worker memory. **Smart** gave the highest F1 and lowest median latency. Compact handled the slowest images better, although its median image took longer than baseline.

![Throughput, 95th-percentile latency and peak working set for all seven Windows profiles](docs/figures/performance.png)

| Profile | Threads | Median ms | P95 ms | Images/s | Peak MiB | Correct / 67 | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 12 | 106.64 | 1750.81 | 2.75 | 150.5 | 43 | 67.72% |
| one | 1 | 169.62 | 5585.45 | 1.17 | 143.5 | 43 | 67.72% |
| reuse | 1 | 122.42 | 2678.62 | 1.82 | 143.6 | 43 | 67.72% |
| smart | 1 | 94.21 | 2584.3 | 1.93 | 56.0 | 45 | 69.77% |
| half | 1 | 95.04 | 2670.47 | 1.9 | 68.7 | 45 | 69.23% |
| quarter | 1 | 122.51 | 2899.4 | 1.76 | 56.3 | 45 | 68.18% |
| compact | 1 | 147.53 | 468.37 | 5.01 | 54.4 | 44 | 68.22% |

![Precision, recall and F1 compared across seven detector configurations](docs/figures/quality.png)

**Test conditions.** Windows x64, Intel Core i5-12450H, 8 physical cores, 12 logical processors and 15.68 GiB RAM. Six photographs × seven profiles × 20 timed runs gave 840 measurements. Each image had one excluded warm-up per profile. All timed predictions matched their respective warm-ups. Scoring uses each photograph once per profile.

Timing includes in-memory decoding, detection and coordinate mapping. It excludes disk reads, startup, scoring, drawing and saving. Peak memory covers the worker process, including imports and warm-up. Throughput measures serial still-image processing. No physical edge board was tested.

[Windows results CSV](docs/measurements/windows.csv) · [Benchmark procedure and profile definitions](docs/Phase12.md)

## Evaluate a new set

Use a fresh set to measure generalisation. The six images above informed development. The source photographs and manual clicks are local inputs and are unnecessary for the synthetic demo.

1. Put one photograph at `images/fruit.jpg` and additional photos in `images/unseen/`. Keep filenames and file contents unchanged after marking.
2. Run the commands below. Left-click each apple centre and right-click each orange centre. Press **U** to undo, **C** to clear and **Enter** to save each photograph. `evaluate.py` runs the original crate detector while collecting references.
3. Run the automatic detector with the saved references, then benchmark the same input files. Use a new output directory for each experiment.

```powershell
.\.venv\Scripts\python.exe evaluate.py --image images/fruit.jpg --mark --out outputs/evaluation
.\.venv\Scripts\python.exe evaluate.py --folder images/unseen --mark --out outputs/unseen
.\.venv\Scripts\python.exe segment.py --image images/fruit.jpg --refs outputs/evaluation --stress --out outputs/check-crate
.\.venv\Scripts\python.exe segment.py --folder images/unseen --refs outputs/unseen --out outputs/check-batch
.\.venv\Scripts\python.exe benchmark.py --runs 20 --out outputs/phase12
Import-Csv .\outputs\phase12\summary.csv | Format-Table -AutoSize
```

For a shorter comparison, pass `--profiles baseline compact --runs 2` instead of `--runs 20`. Treat the short run as a setup check. [See the segmentation guide](docs/Phase11.md) for diagnostic output.

## Scope and limitations

- The classifier encodes assumptions about apple and orange skin. A different product requires new rules or another matching strategy.
- Severe overlap can hide boundaries. Striped baskets, foliage, reflections and yellow apples can confuse the colour and edge tests.
- IDs identify regions within one photo. There is no tracking across frames.
- The development results describe these six images. A deployment decision needs new photographs, a target device and an agreed latency, memory and error budget.
