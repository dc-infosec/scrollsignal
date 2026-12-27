# Can curved sampling help an existing surface reader?

Papyrus sheets are seldom parallel across a 128-voxel cube. A flat stack may slice across an ink stroke and into the background. We compared two ways to feed the same reader. The control uses a single estimated orientation per cube and parallel stacks. The second method estimates a smoothly varying displacement field and tilts each stack to follow its local slopes. Everything after sampling is held fixed. The comparison tests the combined effect of bending and tilting.

## What goes into one prediction

1. **Orientation.** Smooth the raw cube with a Gaussian of width 0.85 voxel. Form a 3×3 second moment of spatial gradients. Use the eigenvector of largest eigenvalue as the depth axis. The vector to the umbilicus chooses its sign. Project scan z onto the transverse plane unless it is nearly collinear, in which case use scan y. A cross product completes the basis.
2. **Local displacement.** In that frame, estimate slopes from derivatives of the CT. Pool gradient products in 4×4×4 cells. Smooth, regularize the depth denominator and limit slopes to ±0.75. Integrate the two transverse slopes by solving a screened least-squares problem with a cosine transform, zero mean and penalty 0.001. Update three times, clipping displacements to 16 voxels and enforcing a monotone depth order. Offset each nominal plane by 65% of this displacement, tapering near the first and last planes. No sheet or mesh is supplied.
3. **Reader input.** For each nominal centre from 8 to 119 in steps of 3, sample 17 slices along the estimated local normal. Transform directly to the original cube and interpolate once with reflection inside that cube. Winsorize each stack at its own 1st and 99th percentiles. Centre by its median and divide by its scaled median absolute deviation, with finite fallbacks. A frozen hybrid 3D/2D reader emits one logit plane per stack. Batch size six changes neither the crop input nor the normalization population. A constant cube yields zero signal.
4. **Depth localization.** Invert the ordered sampling positions by linear interpolation. Smooth each depth ray with a Gaussian of width 2.4 voxels truncated at seven voxels. Subtract one quarter of each of the two flanking traces at ±7. Map the contrast `c` to `sigmoid(5(c+0.125))`. This is a display score without probability calibration. Rotate the field back and taper support toward the faces and the limits of the reader's context.
5. **Overlap.** The output lattice uses 128³ crops with stride 64 in each axis. Every target cell receives eight contributions. At the scan boundary we reflect inside the available crop. Multiply predictions by supports, accumulate in float32, divide by the total support and round to uint8. Stripes may recompute an edge crop to bound memory. No intermediate feature passes from one crop to another.

## What the numbers measure

For each test cube we computed both prediction fields before sampling any labels. Surface coordinates enter the scoring step alone. Retain points less than 50 voxels from the cube centre in each scan axis. Add half a voxel along the reference normal for the 28-layer Vesuvius renders, zero for the supplied PHerc1447 surfaces. Retain points less than 53 voxels from the centre in each oriented axis. Require positive centre support. Query each float field with trilinear interpolation at 25 depths from −12 through +12 on the reference normal.

The primary score is **pooled ROC AUC on the seven-depth mean, −3 through +3**, within each case. It measures how often a labelled positive ranks above a negative, giving ties half credit. This single-cube assay avoids counting repeated overlap predictions. It differs from both a final quantized volume and a human reading test. The reference annotations and registration can be wrong. No score in this study measures letters recovered on reserved scrolls.

We resampled the same set of nonempty CT cubes for both predictors, with replacement, 5,000 times per case, seed 27. We recomputed pooled AUC from all positive-negative comparisons using each cube's multiplicity and discarded draws without both classes. The table shows the 2.5th and 97.5th percentiles of paired changes. Adjacent cubes can be correlated, so these are sensitivity intervals. We report cases separately because annotations, physical sheets and even some CT chunks overlap. There are **540 distinct CT chunks** across 564 case entries. The two studies share no CT chunk. Within studies, cases 3 and 4 share three chunks, extra-2 and extra-4 share three, extra-3 and extra-4 share two, and w058 and w060 share sixteen.

## A · Curvature study

Reader held fixed at the cross-scroll `loso0139/base_seed43.pth`. We used w041 for development. We explored settings and several models on PHerc0841, so this is a development study. The PHerc0500P2 fragment uses a fixed +Y sign convention and only illustrates an additional geometry.

| Case | Scored / selected cubes | Labelled samples | Straight | Curved | Change | Paired range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0139 w041 | 41 / 44 | 249,324 | .7772 | .8451 | +.0679 | +.0004 to +.1392 |
| 0139 w044 | 87 / 94 | 527,310 | .7631 | .8203 | +.0572 | +.0242 to +.0920 |
| 0841 2 | 32 / 32 | 234,855 | .6008 | .7227 | +.1218 | +.0081 to +.2398 |
| 0841 3 | 32 / 32 | 192,984 | .5933 | .6400 | +.0467 | −.0518 to +.1328 |
| 0841 4 | 32 / 32 | 216,379 | .7190 | .7755 | +.0565 | +.0096 to +.1028 |
| 0500P2 0 | 48 / 48 | 433,034 | .6729 | .7484 | +.0755 | +.0251 to +.1376 |

On 0139 we selected blocks with at least 480 supervised points in the inner 100³. We allocated w044 first, then w041, then the discarded prototype's w035/039/040. Each split excluded the previous splits' blocks and immediate neighbours. The other cases used at least 2,300 points in the inner 94³. We sampled without replacement, seed 604617 in order 0, 2, 3, 4.

![Three columns showing straight, curved and reference fields for all six original windows](panels-loso.png)

## B · Transfer study

We fixed **Reader V3** and the algorithm above before running these new blocks. For 0841 we excluded every earlier comparison and display block, then used all remaining cubes with at least 600 mapped points in the inner 94³. For PHerc1447 we required 180 points in that region and sampled 96 cubes without replacement for each winding, in order w058, w060, seed 20261227. This is a local split without public preregistration.

| Case | Scored / selected cubes | Labelled samples | Straight | Curved | Change | Paired range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1447 w058 | 96 / 96 | 50,395 | .7350 | .7676 | +.0326 | −.0031 to +.0719 |
| 1447 w060 | 96 / 96 | 48,771 | .6644 | .6812 | +.0168 | −.0205 to +.0522 |
| 0841 extra-2 | 28 / 29 | 133,819 | .8467 | .8278 | −.0189 | −.1082 to +.0313 |
| 0841 extra-3 | 41 / 45 | 224,477 | .8284 | .8182 | −.0102 | −.0759 to +.0529 |
| 0841 extra-4 | 14 / 16 | 58,469 | .6609 | .6938 | +.0329 | −.0095 to +.1084 |

All five intervals include zero. A possible benefit on curved regions comes with a real risk of losing contrast elsewhere. The median within-cube AUC also drops in 0841 case 3 in study A and extra-2 in B. The global ranking can conceal this. [Full results](metrics.json) include central-plane AUC, mean and median within-cube scores for cubes with at least 80 samples of each class, orientation disagreements and class contrast at all 25 depths.

![Same three PHerc0841 display regions with Reader V3](panels-v3.png)

## Reading the images

The panel windows are separate diagnostics selected by annotation coverage, not examples of the `extra-` cubes. Each spans 400×1,050 surface pixels at step two. [The panel manifest](../evaluation/panels.json) lists the exact windows and CT objects. For display, sample each finished field and its support at the 3D reference queries before taking the eight-way weighted mean. Average the seven depths. This interpolation order differs slightly from projecting a pre-blended quantized volume. Label fractions are binned onto the same display grid. Blue areas have no label. The display range is fixed to 0–1 without local contrast adjustment. The reader misses fine strokes and produces signal away from labelled ink.

## Repeat a measurement

Install the dependencies, prepare the relevant scan's line and unpack the [reference archive](https://github.com/dc-infosec/scrollsignal/releases/tag/v1.0.0) following the repository README. For a transfer case run

```bash
python -m scrollsignal prepare PHerc1447
python -m evaluation.benchmark w058 --download --out measured-w058
```

For the original curvature comparison run

```bash
python -m scrollsignal prepare PHerc0139 --line-only
python -m evaluation.benchmark w044 --download --out measured-w044
```

For the extra and original PHerc0841 cases prepare `PHerc0841`. Case `0` needs no line. Use a fresh output path each time. The first run with `--download` fills `ct-cache` with verified raw chunks and fetches the separate LOSO checkpoint when needed. The complete score suite needs about 1.06 GiB of raw CT. Omit the flag to force offline use. The script writes `metrics.json` and `probes.npy`. The latter stores label, cube index, normal agreement, surface y and x, then the 25 straight and 25 curved samples. Hardware, PyTorch version and interpolation arithmetic can affect exact ties.

To reproduce a single displayed V3 plane from raw data, use

```bash
python -m scrollsignal prepare PHerc0841
python -m evaluation.panel_replay 3 v3 curved --download --out display-3.npy
```

This step runs hundreds of overlapping predictions. Use `loso` for the original reader and `straight` for the baseline. The program reports mean and maximum absolute error against the stored display. To redraw all plots from the saved fields and measurements without reading CT, run `python -m evaluation.figures --out figures` after installing `requirements-test.txt`.
