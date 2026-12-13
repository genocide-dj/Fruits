# Phase 11 | Separating touching fruit

Install in the existing Fruits project at commit 346ac0b. Copy segment.py, the four new src modules and tests/test_segmentation.py. No additional packages are needed.

Run in PowerShell from the project root.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe segment.py --image images/fruit.jpg --refs outputs/evaluation --stress --runs 5 --out outputs/phase11/crate
.\.venv\Scripts\python.exe segment.py --folder images/unseen --refs outputs/unseen --runs 5 --out outputs/phase11/batch
.\.venv\Scripts\python.exe segment.py --folder images/unseen --refs outputs/unseen --mode watershed --out outputs/phase11/watershed
```

For a new image omit --refs. Add --mark to record answers for scoring only. Use separate output directories for different methods. A reference directory must contain the old hashed folders for the same input bytes. Check summary.csv for errors before interpreting results.

## How to read stages.jpg

1. White pixels cover possible fruit. CLAHE enhances local contrast in the LAB lightness channel. HSV masks and morphological filters isolate colour regions.
2. Green dots mark peaks of the distance transform. Each is a possible interior point. Nearby peaks are suppressed.
3. Cyan lines show watershed boundaries before shape filtering. Solidity and circularity reject irregular regions. Colour fractions assign labels. The reported watershed radius is an interior distance estimate.
4. Final labels come from the method named on the panel. In auto mode, strong saturation or extensive green areas with shadows trigger the Phase 10 adaptive circle detector. When it runs, the first three panels are diagnostics only. To force one method use --mode adaptive or --mode watershed.

The 640-pixel long side and thresholds assume fairly large fruit. Small objects, occlusion, foliage and textured containers remain difficult. All supplied photos were used for development. Validate on new photographs before making accuracy claims. Scoring matches centres one-to-one within 4% of image width and requires the correct class. Timing covers detection only.
