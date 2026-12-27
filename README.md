# ScrollSignal

**Dense ink scores from local X-ray CT.** ScrollSignal estimates the local orientation of papyrus layers in a 128³ cube, bends a stack of sampling planes to follow local curvature and feeds the stacks to a frozen [Reader V3](https://github.com/DomRusso2/reader-v3). It maps the results back into scan coordinates. You can run it on a box, a z interval or a full level-0 volume without a surface file.

This is a reproducible candidate for the [Vesuvius Challenge 3D Ink Detection Prize](https://scrollprize.org/prizes#3d-ink-detection-prize). The study measures separation of known ink and background. It does **not** establish readable text in any reserved region. Official evaluation is outstanding.

![Three PHerc0841 windows showing the straight baseline, curved prediction and reference labels](docs/panels-v3.png)

The same procedure sometimes helps and sometimes loses contrast. On previously unused PHerc1447 cubes, the change in pooled AUC was +0.033 on w058 and +0.017 on w060. Three further PHerc0841 regions gave −0.019, −0.010 and +0.033. All five paired ranges include zero. The images above are separate display windows. [Full method, measurements and negative results](docs/EXPERIMENTS.md) · [Data origins and training disclosure](docs/DATA.md) · [Licence and credit](NOTICE)

## Run a real example

Tested locally with Python 3.12, PyTorch on CPU and Apple MPS, NumPy, SciPy and Zarr. CUDA is an available option but has not been validated here. Use a current `curl` and a filesystem that supports hard links. Run commands from this checkout.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m scrollsignal prepare PHerc0841
python -m evaluation.example example --download
python -m scrollsignal infer example/scan.zarr example/scores.zarr \
    --line example/line.json --voxel-um 9.366 --box 64 192 64 192 64 192
```

`prepare` downloads the [pinned Reader V3 weights](https://huggingface.co/domenicor046/reader-v3/tree/aee1d64bced4eb35546348f3d276b9e2a0b99c46) and the line for this scan. The example fetches eight checked raw chunks (16 MiB), assembles a 256³ piece of PHerc0841 and translates the centre line by the same origin, (14080, 3968, 3584) in ZYX. It needs no labels or release archive. The central 128³ output takes 27 prediction calls. Use a new destination for each run. Inference itself is offline.

```python
import zarr

scores = zarr.open_array("example/scores.zarr", mode="r")
assert scores.attrs["complete"] and scores.shape == (128, 128, 128)
print(scores.attrs["source_origin_zyx"], scores.dtype)
section = scores[64].astype("float32") / 255
```

The example gave a maximum difference of one uint8 step between CPU and MPS, with 220 differing voxels out of 2,097,152. This observation is specific to that run. Hardware-dependent floating-point differences are possible.

## Run on a full scan or z range

Choose the original 8–9 µm scan listed in [centres.json](scrollsignal/centres.json). Each entry gives the exact volume filename, scan ID and source of its line. Use a locally mounted level-0 **uint8 ZYX array**. For a multiscale Zarr store, point to the `0` array inside it. Supply the scan's true isotropic voxel size in µm. Leave the input at the original scan origin. Do not pass a cropped array with the unshifted centre line.

```bash
python -m scrollsignal prepare PHerc1447
CT=/data/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0
python -m scrollsignal infer "$CT" out.zarr \
    --line assets/PHerc1447.json --voxel-um 8.640 --z 13312 13440 --plan
```

Remove `--plan` to compute. Remove `--z 13312 13440` for the full volume or substitute `--box Z0 Z1 Y0 Y1 X0 X1` to limit all three axes. All ranges are half-open. `--device auto` selects CUDA, MPS or CPU in that order. Use the same reader and settings on every scroll. A 128-voxel edge spans at most 1.199 mm on the listed scans.

**Check the work estimate first.** Full-resolution volumes are large. `--plan` counts crop calls and uncompressed output bytes without opening the weights or creating the destination. Each nonconstant crop uses 38 stacks. Run a representative box on the target device before budgeting a full scan. There is no resume feature. Long jobs can use separate z ranges and output stores. The overlap lattice stays fixed in original coordinates. The program reads the surrounding part of the same scan needed for the boundary crops.

The destination is a fresh, chunked Zarr v2 uint8 array. The attributes include `source_origin_zyx` relative to the supplied array, `source_shape_zyx`, `scale`, hashes, `crops` and `complete`. Treat any store without `complete=true` as incomplete. Larger values mean stronger ink-like contrast. The scores have no probability calibration.

## Reproduce the experiments

The optional [reference ZIP](https://github.com/dc-infosec/scrollsignal/releases/download/v1.0.0/scrollsignal-references-v1.zip) contains 11 geometry/label packs, 6 sets of display arrays, manifests, attribution and checksums. The 99,192,518-byte archive excludes CT and weights. See [terms for noncommercial use](NOTICE).

```bash
BASE=https://github.com/dc-infosec/scrollsignal/releases/download/v1.0.0
curl -fLO "$BASE/scrollsignal-references-v1.zip"
echo 'd212ca49a3d09ff2c502f03246446b19a2c7430591e20c1b0af14e2f0994adad  scrollsignal-references-v1.zip' | shasum -a 256 -c -
unzip -q scrollsignal-references-v1.zip
(cd references && shasum -a 256 -c SHA256SUMS)
python -m pip install -r requirements-test.txt
python -m pytest -q
python -m evaluation.figures --out figures
python -m scrollsignal prepare PHerc1447
python -m evaluation.benchmark w058 --download --out measured-w058
```

The [experiment notes](docs/EXPERIMENTS.md) cover all cases and the more expensive display replay. Case names and hashes are fixed. You can prepopulate `ct-cache` by digest and omit `--download`. No evaluation assets are needed by the production predictor.

![Changes in AUC with paired cube resampling ranges, shown separately by reader and case](docs/comparison.png)

## Provenance

No training, pseudo-labels or per-scroll weights were added to the submitted Reader V3. The [data disclosure](docs/DATA.md) names the public checkpoint, upstream segments, separate development experiments and evaluation coordinates. This project does not imply endorsement by the Vesuvius Challenge or any reader author.

[MIT](LICENSE) for original code. Scan-derived data, reported experiments and illustrations are provided for noncommercial research under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Upstream terms apply to models, code and centre lines. [Full attribution](NOTICE).

OpenAI Codex designed, implemented and tested this entry and prepared the public release with the account holder's authorization. No human transcription or independent confirmation of legibility is claimed.
