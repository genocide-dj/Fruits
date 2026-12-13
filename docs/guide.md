# Fruits | First build

Use Python 3.10 with the two packages in requirements.txt. Run all commands in the project root. The code uses OpenCV image operations and NumPy arrays. It loads no detector weights, training examples or network services.

## Windows PowerShell

    & "C:\Users\HP\AppData\Local\Programs\Python\Python310\python.exe" -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v
    .\.venv\Scripts\python.exe main.py --demo --show

The demo is a synthetic geometric fixture. The expected output is five Apple labels, four Orange labels and zero Review. It tests the processing pipeline only. Press a key in the image window to close it.

## Your photo

Choose red apples and oranges with visibly distinct skins. Cover the whole background with matte blue paper. Keep all four edges blue. Use diffuse light from a window, avoid flash and photograph from directly overhead. Arrange four or five of each in one layer. Try one touching pair and avoid stacking. Avoid printed packaging, other objects, strong creases or deep shadows. Use a normal colour JPG or PNG.

    .\.venv\Scripts\python.exe main.py --image images\fruit.jpg --show

Alternatively use the built-in camera. Press Space on the preview to take one picture, or Q to cancel.

    .\.venv\Scripts\python.exe main.py --camera 0 --show

For separate trials add --out outputs\trial_02. Existing files of the same names in an output folder are replaced. Camera and demo runs also save input.png. Leave out --show for batch image runs. Camera capture always needs a desktop.

## Read the outputs in order

1. 01_mask.png shows the foreground in white. If fruit is missing or the surface is white, check BLUE_MIN and BLUE_MAX in src/fruit.py. The border check requires at least 55% blue border pixels.
2. 02_instances.png shows different regions and white seed points. Colours here only distinguish adjacent regions. The algorithm scans connected regions, locates peaks in the distance transform, suppresses nearby peaks, and applies marker-based watershed to candidates with multiple seeds. Any unassigned foreground goes to the nearest seed after distance normalisation. A large size mismatch or heavy overlap can merge fruit or split one object.
3. 03_labels.jpg shows one box per retained instance at the input image resolution. The numerical suffix is a global region ID. Apple 05 means region 5 is an apple.
4. detections.csv contains the assigned class, pixel box (exclusive right and bottom), two hue fractions, usable pixel coverage, contour circularity and a reason for uncertain decisions. Hue fractions are evidence, not probabilities.

## Decision rules and evaluation

The longest side is reduced to at most 960 pixels for detection. Small regions below max(80 pixels, 0.15% of the working image) are discarded. Boundary regions and shapes with circularity below 0.45 go to Review. We ignore poorly saturated or very dark pixels and require 40% usable interior coverage. OpenCV hue 0–7 and 170–179 votes red, 8–22 votes orange. A class must reach 60% of usable pixels and lead by 20 percentage points. Other candidates get Review. The detector contains no prior about the correct count.

These rules assume colour identifies the selected fruit. They can mislabel a red ball, a red-orange apple, or a similarly coloured unrelated product. A new product calls for an updated visual description. Green apples are outside the current design. No labelled data is used for training.

Check every visible fruit manually after running. Record misses, extra boxes, wrong names and Review cases. Compare a new photo after changing lighting or spacing. A perfect count can hide a duplicate paired with a missed fruit. The printed runtime is for detection only. Benchmark on the intended device before making performance claims. Resizing limits computation, but decoding the input and drawing the original photo still use full-resolution memory.