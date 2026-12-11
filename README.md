# STMP and Q-STMP for compressive imaging

Small inference demos for **Score-Based Turbo Message Passing for Plug-and-Play
Compressive Imaging**. Both demos reconstruct FFHQ 256×256 RGB images using
the pretrained first- and second-order score models.

- `demo_stmp.py`: noisy linear measurements, STMP reconstruction.
- `demo_qstmp.py`: quantized noisy measurements, Q-STMP reconstruction.
- Both plot empirical MSE/NMSE over iterations and ground-truth/recovered pairs.
- Ten original float32 test images are included in `data/test_batch_10.mat`.
- No training, state evolution, lookup tables, duplicate experiment scripts,
  or NumPy result saving is included.

## Installation and models

Tested with Python 3.8, PyTorch 2.4.1+cu118, NumPy 1.24.3, SciPy 1.10.1,
Matplotlib 3.7.5, torch-dct 0.1.6 and an NVIDIA A800. Python 3.8 or newer is
required. Install the PyTorch build appropriate for your device, then:

```bash
pip install -r requirements.txt
```

CUDA execution uses the original resampling kernel. Its first run compiles a
small extension and requires a matching CUDA toolkit, a C++ compiler and Ninja.
CPU execution uses the native PyTorch resampler and does not compile CUDA code,
but 256×256 inference is substantially slower on a CPU.

Two pretrained model files are available as assets in the
[v1.0.0 release](https://github.com/chang-cai/STMP/releases/tag/v1.0.0).
See [`checkpoints/README.md`](checkpoints/README.md) for download commands and
checksums. Either place them at the default
paths below, pass paths on the command line, or set the corresponding environment
variables:

```text
checkpoints/score_first.pth   # historical first_order_dir/checkpoint_48.pth
checkpoints/score_second.pth  # historical results/checkpoints/checkpoint_24.pth
```

Use the exported tensor-only state dictionaries, not the old full training checkpoints.
The omitted, non-learned `sigmas` buffer is regenerated from the original FFHQ
configuration; all learned weights must match exactly. The model loader uses PyTorch's restricted `weights_only=True` mode.

## Run

With model files at the default locations:

```bash
python demo_stmp.py
python demo_qstmp.py
```

Both defaults use 10 images, 20 iterations, sampling ratio 0.8, noise standard
deviation 0.1, damping 1.0, and seed 2026. Q-STMP defaults to 4 bits. For example:

```bash
python demo_qstmp.py --bits 3 --cr 0.8 --sigma 0.1 --beta 0.6 --num-images 1
```

Select a GPU using `CUDA_VISIBLE_DEVICES`; neither script overrides it:

```bash
CUDA_VISIBLE_DEVICES=0 python demo_stmp.py --device cuda:0
```

For a server without a graphical display:

```bash
python demo_stmp.py --no-show --output-dir outputs/stmp \
  --first-checkpoint /path/to/score_first.pth \
  --second-checkpoint /path/to/score_second.pth
python demo_qstmp.py --no-show --output-dir outputs/qstmp \
  --first-checkpoint /path/to/score_first.pth \
  --second-checkpoint /path/to/score_second.pth
```

Each output directory receives `convergence.png` and `reconstructions.png`.
Using the same output directory again overwrites those figures. No `.npy` or
`.npz` output is written. Without `--output-dir`, figures are only displayed.
The displayed image pairs share the fixed [0,1] range; recovered images are
clipped only for display, never for MSE evaluation.

The plots show **empirical MSE of the MMSE reconstruction**, not an independently
known theoretical minimum error. Mean NMSE is computed by normalizing each
image's MSE by its own image power, averaging, then converting to dB.

## Quantization and ground truth

The quantization step is `(max(y_noisy) - min(y_noisy)) / 2**bits`, measured
from the noisy acquisition, with a grid centered at zero.

The reconstruction API in `stmp.py` receives measurements or quantization bins,
the sensing operator and the denoiser. Ground truth appears only in acquisition
simulation and metric/plot code in `demo_common.py`. The initial mean is 0.5
and the initial variance is 0.25.

The old output-name field `delta` referred to measurement noise standard
deviation; the new command line uses the unambiguous `--sigma` name.

## Test data and reproducibility

`data/test_batch_10.mat` contains the **first ten** images of the original test
batch, in `[10, 3, 256, 256]` float32 format under key `batch`. Compression is
lossless; no resizing, reordering or pixel quantization was applied. It occupies
about 2.9 MB instead of the original approximately 786 MB file. The full batch
is not needed to run either demo. `--data` accepts another MAT file with the same
layout and pixels in [0,1].

The seed is reset after model loading so the two demos use the same sensing
operators and noise for matching settings. Bitwise reproducibility across
different PyTorch/CUDA/hardware versions is not promised.

Run the lightweight numerical checks without model weights:

```bash
python -m unittest discover -s tests -v
```

## Files and provenance

`stmp.py` contains the shared message-passing iteration; `quantization.py`
contains the quantizer and module C; `score_model.py` loads the
FFHQ NCSN++ models. `models/` and `op/` contain the required network layers and
resampling kernel, derived from the original Score-SDE-based experiment tree.
The original copyright headers and [Apache-2.0 license](LICENSE-APACHE-2.0)
are retained for the upstream-derived code. The repository's existing
[MIT license](LICENSE) is also retained. Unused
network families, training routines, SDE samplers and evaluation dependencies
have been removed.

Checkpoint files, generated figures and caches are excluded by `.gitignore`.
Download the model weights separately from the release assets.
