# What the reader can see

At inference, each prediction depends only on a single cube from the named scan, the fixed Reader V3 parameters and the direction from the crop centre towards the scan's umbilicus. At a shared output voxel we take a weighted mean of the contributing crop predictions. The raw detector runs without the evaluation package. It never loads a surface, an annotation mask or a prediction from another crop.

## Training disclosure

**This submission adds no training or adaptation.** The list of training volumes, regions, coordinates and pseudo-labels added to the submitted model by this project is empty. We evaluated other models during development, including an abandoned small supervised prototype on PHerc0139. Its [249 input cubes](discarded-prototype.json) came from w035, w039 and w040, separated from development w041 and evaluation w044 by at least one block. None of those weights or their predictions go into the submitted model. The experiments informed the choice of settings. The final reader and settings are the same on each scan.

The only inference weights are [Reader V3](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) by **Domenico Russo** (MIT). The [3D Ink Detection rules](https://scrollprize.org/prizes#3d-ink-detection-prize) specifically list this reader as an allowed example. Its published [training configuration](https://github.com/DomRusso2/reader-v3/blob/4a9f1c633d2f30d9b522922ec1cb52c082013183/train_config.json), [upstream instructions](https://github.com/DomRusso2/reader-v3/tree/4a9f1c633d2f30d9b522922ec1cb52c082013183) and [labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels) describe its training. We copied the 13 dataset groups and their segment IDs into [upstream-segments.json](upstream-segments.json). The published segment IDs identify the source regions. Individual random crop draws are unavailable. We did not retrain the upstream checkpoint or independently audit its training logs.

For the separate curvature study we used TequilaYuen's [cross-scroll seed 43 baseline](https://huggingface.co/TequilaYuen/vesuvius-ink-9um-cross-scroll/tree/39eab1b26c7484c2975698b03d881049f9520af6/loso0139), CC BY-NC 4.0. The model card lists PHerc1667, Paris 4 and PHerc0814 as its training set. It is independent of the production reader. Its favourable results on PHerc0139 do not measure Reader V3, which includes PHerc0139 training segments.

| Asset | SHA-256 |
| --- | --- |
| `reader-v3.pth` | `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a` |
| `loso0139/base_seed43.pth` | `004e99ffc50c474c2248c6f46afcdb3ef584de39347f1d973fbe6e1a4ba59ec1` |

The inference implementation follows the hybrid 3D/2D network in [Vesuvius Challenge software](https://github.com/ScrollPrize/villa/tree/c8f498097390750cf514c4029281f332ed863a15). Licences are in [licenses](../licenses). Weight files remain on their authors' public repositories. The loader verifies the pinned bytes before tensor-only deserialization.

## Centre lines and scans

[centres.json](../scrollsignal/centres.json) lists 15 original scans, their voxel coordinates, line authors, sources, SHA-256 hashes and licences. The 13 prize scans use ten lines credited to Alexey Drobkov (MIT) and three from the Vesuvius Challenge collection. The PHerc0139 and PHerc0841 evaluation lines are credited to Chase Hendrick. The line files come from the [pinned centre-line collection](https://huggingface.co/datasets/SharpMeow/vesuvius-center-lines/tree/99ea1e2bba1c3d53e36406e038a1378d9f19d1e3). Only a line that corresponds to the actual scan will give the intended orientation. We interpolate the line at the middle z of the current cube, extending its nearest endpoint outside the supplied range.

Raw CT comes from [Vesuvius Challenge Open Data](https://scrollprize.org/data). The canonical base for the keys is `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/`. The [case manifest](../evaluation/cases.json) lists every measured CT object and SHA-256. Each key ends in `/0/z/y/x`. A chunk index `k` means the half-open voxel interval `[128k, 128(k+1))`. [Panel keys](../evaluation/panels.json) separately describe the illustration windows.

| Subject | Original volume | Role |
| --- | --- | --- |
| PHerc0139 | `20250728140407` at 9.362 µm | development and same-scan testing with the leave-one-scroll-out reader |
| PHerc0841 | `20250821151531` at 9.366 µm | first comparison, displayed projections and a second group of cubes |
| PHerc0500P2 | `20250820143440` at 9.362 µm | fragment diagnostic, positive y for sign |
| PHerc1447 | `20250521151220` at 8.640 µm | evaluation only, w058 and w060 |

Of these four scans, only PHerc1447 is in the 13-scroll judging list. PHerc1447 evaluation cubes span z = [13,184, 14,464) for w058 and [11,136, 13,952) for w060. All end below z = 16,198, the start of the last third of the 24,297-slice original scan. No reserved volume data or derived labels were used for training.

## How we made the reference pack

[Surface IDs and paths](surfaces.json) identify the masks and mesh for each scoring case. Each `extra-` case uses its base segment. Known surfaces provide locations to sample a completed 3D field for evaluation. The model never receives those coordinates. We did choose the evaluation cubes by annotation coverage, so this study describes annotated regions.

* **0139.** Use all nonzero supervision pixels from the public 20260918 labels on each older render. Interpolate XYZ and tangents from its corresponding TIFXYZ mesh. Keep finite positions whose tangent cross-product length is strictly between 0.1 and 10. Normalize the cross product. The ink value is positive if the ink mask is nonzero.
* **0841 and 0500P2.** Subsample supervision every four pixels in both axes on the high-resolution render. Map positions through the public catalogue's affine transform between scans. Start at the corresponding pixel-centre ratio on the native mesh and take four nearest-surface updates with [InkBridge geometry](https://github.com/dc-infosec/inkbridge/blob/1d37ec53468454125bf3227ad436994a1969bc79/inkbridge/geometry.py). Retain residuals below 1.5 voxels, shifts below 25 pixels and normal cosines above 0.9. This introduces registration uncertainty. InkBridge's remapped output labels are not used.
* **1447.** Use [Youssef Nader's released surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317), CC BY-NC 4.0. On the TIFXYZ grid, take every fourth pixel of the labels, mask above 0 and ink above 127. Require positive finite XYZ and valid neighbours in both directions. Take centred differences with spacing 4. Normalize cross products whose lengths lie strictly between 0.15 and 5.

Each `references/NAME.npz` stores a float32 `refs` matrix and int32 `ends` offsets. Chunk `i` owns rows `ends[i]:ends[i+1]`. The nine columns are local z, y, x, normal z, y, x, surface row, surface column and binary ink. The half-voxel correction, if present, is applied only when sampling. Arrays in `panel-NAME.npz` include absolute surface positions after the correction, normals, mean labels (NaN where unknown) and the seven-depth mean score for each display variant.

## Credit and reuse

See [NOTICE](../NOTICE) for the full dataset citation and contributors. [Vesuvius Challenge data terms](https://scrollprize.org/data#licenses) apply. The transformed coordinates, comparisons, data-derived manifests and measurements in this project are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The reference archive includes no raw CT, trained weights or commercial licence. The licence of the code is separate.
