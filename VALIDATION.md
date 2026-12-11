# Validation of the prepared release

Environment: Python 3.8, PyTorch 2.4.1+cu118, NumPy 1.24.3, SciPy 1.10.1,
Matplotlib 3.7.5, torch-dct 0.1.6, NVIDIA A800. No training was performed.

## Default demonstrations

Both public entry points completed on all ten included images, with 20
iterations, seed 2026, `cr=0.8`, `sigma=0.1`, `beta=1`. Q-STMP used 4 bits.

| Method | Mean MSE after iteration 1 | Mean MSE after iteration 20 |
| --- | ---: | ---: |
| STMP | 0.011080526 | 0.00046550916 |
| Q-STMP | 0.0095760996 | 0.00061577352 |

Every iteration was checked for finite reconstruction/feedback values. Both
convergence figures and all ten GT/recovered image pairs were rendered and
visually checked. MSE is measured on raw tensors, before display clipping.

## Cleanup equivalence and unit tests

The original STMP and Q-STMP iteration loops were extracted from the historical
scripts and evaluated on the same sensing operator, measurements and score
models as the new solver. For the first image, four iterations and `beta=0.6`,
the maximum absolute final pixel difference was **0 for both algorithms**;
per-iteration MSE also matched. This is a targeted loop-equivalence check, not
a claim of full-dataset equivalence for every possible setting.

Six lightweight tests passed: DCT adjoint, row orthogonality, legacy quantizer
levels/step, finite-bin Gaussian moments, invalid quantizer inputs, Gaussian
prior reconstruction against a closed-form posterior, and independence from
unquantized values once Q-STMP bins are supplied (some tests cover two checks).

The exported first-/second-order weights were compared tensor by tensor with
the original checkpoints and are exactly equal. Training/optimizer metadata was
removed. File sizes are 262,503,436 and 262,544,984 bytes. All learned parameters
load strictly; the known missing non-learned `sigmas` buffer is reconstructed.

The ten-image MAT file is exactly 2,903,534 bytes. Its float32 pixels match the
first ten images of the original test set exactly.

## Full original-script comparison: 1-bit Q-STMP

The original `STMP_TSP_GLM_exp_1118.py` was run with its original imports,
model loaders, checkpoints and test data. Experiment settings were aligned in
memory: 10 images, 100 iterations, 1 bit, `cr=0.8`, `sigma=0.1`, `beta=0.6`
and seed 2026. The source file and original reconstruction loop were unchanged.

The release and original runs used identical observations, quantized values
and quantization steps. All 1,000 per-image/per-iteration MSE values matched
exactly. The maximum absolute difference across all final recovered pixels
was **0**. Final mean MSE was **0.0016525237355381251**, with mean normalized
MSE **-21.45564674466081 dB**.

A fresh 4-bit release run on the same ten images with 20 iterations and
`beta=1` gave mean MSE **0.0006157735188025981** and mean normalized MSE
**-25.71114135827672 dB**. Both demos' numerical tests passed (6 tests).

