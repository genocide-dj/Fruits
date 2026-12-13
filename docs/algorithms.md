# How the fruit detector works

[Back to the project](../README.md) · [Segmentation commands](Phase11.md) · [CPU benchmark](Phase12.md)

The system first searches for candidate regions. It then measures each region and applies explicit colour and shape rules. Only the evaluator reads manual centre annotations.

## 1. Choose a search strategy

In `segment.py` a preview with a 640-pixel long side supplies hue, saturation and brightness. OpenCV stores 8-bit HSV hue in 0–179 and saturation and value in 0–255. For any condition $B$, let $p(B)$ be the fraction of preview pixels satisfying it.

$$
q=p(S>155),\qquad g=p(24<H<70\ \land\ S>80),\qquad d=p(V<95)
$$

The automatic path selects circles if $q>0.88$ or if both $g>0.27$ and $d>0.08$. Otherwise it selects watershed. This heuristic favours edges when saturated backgrounds or dark foliage may connect unrelated objects.

The separate `main.py` path assumes a matte blue sheet. It requires at least 55% of the sampled border to look blue, inverts the blue mask and splits connected regions. Its red-versus-orange decision uses its own thresholds. The next two sections describe the automatic path.

## 2. Separate touching regions

The watershed branch applies CLAHE to the Lab lightness channel to enhance local contrast. It builds warm and green masks in HSV. Closing joins small gaps, Canny edges cut across potential boundaries, and opening removes narrow fragments.

For foreground mask $M$, the ideal Euclidean distance to background at a foreground pixel $p$ is

$$
D(p)=\min_{q\,:\,M(q)=0}\|p-q\|_2.
$$

`src/watershed.py` uses OpenCV's 5-pixel approximation to this distance and smooths it with a Gaussian of standard deviation 4 pixels. Local maxima above 15 working pixels become potential seeds. A peak is discarded if it lies closer than $\max(40,1.25r)$ pixels to a retained peak of height $r$. Two touching fruit can therefore have distinct seeds even in a single connected region.

The markers seed watershed on a smoothed colour image. Boundaries receive label −1. For each retained contour with area $A$, perimeter $P$ and convex hull area $A_h$, the implementation computes

$$
C=\frac{4\pi A}{P^2},\qquad S_h=\frac{A}{A_h}.
$$

A perfect continuous circle has $C=1$. Deep indentations reduce solidity $S_h$. The code rejects regions with $A<900$ working pixels squared, $S_h<0.60$ or $C<0.23$. Protective denominators avoid division by zero.

The reported centre blends the seed $s$ and contour centroid so a single off-centre peak has less influence.

$$
c=\frac{1}{2}\left[s+\left(\frac{m_{10}}{m_{00}},\frac{m_{01}}{m_{00}}\right)\right]
$$

Here $m_{ij}$ are contour moments. A watershed radius records interior distance at the seed. It does not describe a fitted outer circle.

## 3. Verify circular candidates

The adaptive branch searches grayscale, saturation and green-channel images with the Hough gradient method. A proposed circle with centre $(a,b)$ and radius $r$ follows

$$
(x-a)^2+(y-b)^2=r^2.
$$

At each of 96 angles the detector samples 11 radii between $0.91r$ and $1.09r$. It projects the Sobel gradient onto a radial unit vector $u$ and a tangential unit vector $v$.

$$
G_r=|\nabla I\cdot u|,\qquad G_t=|\nabla I\cdot v|
$$

An angle counts if any sampled point on any plane satisfies $G_r>\max(45,3G_t)$. At least 42% of the angles must pass. Some green candidates require stronger support. This score measures edge alignment and has no probability calibration.

Candidates are processed strongest first. Reject a proposed circle if its centre lies within $0.64(r_i+r_j)$ of an accepted centre. This reduces duplicate detections from different colour planes.

## 4. Assign a label

For usable pixels $U$ inside a region, the fraction of skin in hue band $B$ is

$$
f_B=\frac{1}{|U|}\sum_{p\in U}\mathbf{1}[H(p)\in B].
$$

| Decision | Watershed | Adaptive circles |
|---|---|---|
| Usable pixels | Region pixels with saturation and value above 55 | Inner 60% of radius with saturation above 45 and value above 35 |
| Apple | Red + green fraction above 0.35, reduced to 0.25 in a predominantly pale warm scene | Red + green fraction at least 0.55 or a strong upper stem depression |
| Orange | Orange fraction above 0.53 after the apple rule fails | Orange fraction at least 0.55 after the apple rule fails |
| Review | Neither accepted class | Neither accepted class |

In the circle branch, a dark notch above the centre is measured against lighter pixels on its left and right. A shadow can produce a similar response. The two branches use slightly different hue boundaries. See `src/features.py` and `adaptive.py` for the exact bands.

## 5. Score objects one at a time

Let $W$ be original image width. Candidate pairs satisfy $\|c_i-t_j\|_2\le 0.04W$, where $c_i$ is a prediction and $t_j$ is a reference click. Sort all eligible pairs by distance and greedily accept each pair whose two endpoints remain unused. Pairing ignores class, then the evaluator checks the labels.

For $K$ correctly labelled pairs, $N$ predictions and $T$ marked objects, pooled scores are

$$
\mathrm{Precision}=\frac K N,\qquad
\mathrm{Recall}=\frac K T,\qquad
F_1=\frac{2K}{N+T}.
$$

A matched wrong class or `Review` contributes to neither correct count. Unmatched predictions are extras and unmatched clicks are misses. An exact result requires $K=N=T$. A centre outside the tolerance can cause both a miss and an extra.

**Worked example.** Compact produced 62 predictions for 67 marked fruit. Of these, 44 matched both class and position. Precision was 44/62 = 70.97%, recall was 44/67 = 65.67%, and F1 was 88/129 = 68.22%. Repeating the timing loop 20 times does not increase the number of labelled examples.

## 6. Interpret the CPU measurements

Reduced decoding changes image dimensions. Before scoring, the benchmark restores coordinates by multiplying horizontal and vertical positions by the corresponding original-to-decoded dimension ratios. Compact also reduces the adaptive search to a 384-pixel long side when Canny edges cover more than 5.5% of the preview.

$$
\mathrm{CPU}_{\%}=100\frac{\Delta t_{\mathrm{process}}}{\Delta t_{\mathrm{wall}}},\qquad
\mathrm{throughput}=\frac{\text{timed images}}{\text{elapsed loop seconds}}.
$$

One fully occupied logical CPU corresponds to 100%. P95 is the 95th percentile of pooled decode and detection times. Compact had a slower median than baseline but avoided several very slow frames. This explains how its throughput increased. The Windows process peak working set includes imports and warm-up, but excludes the controller.
