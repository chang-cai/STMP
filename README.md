# STMP and Q-STMP

Code for **[Score-Based Turbo Message Passing for Plug-and-Play Compressive Imaging](https://doi.org/10.1109/TSP.2026.3720360)**, IEEE Transactions on Signal Processing, 2026.

- **STMP:** compressive image recovery from noisy linear measurements.
- **Q-STMP:** compressive image recovery from quantized noisy measurements.

Both demos use pretrained score models to reconstruct 256×256 RGB images and
plot MSE/NMSE curves alongside ground-truth and recovered images. Ten test
images are included.

## Installation

Tested with Python 3.8 and PyTorch 2.4.1+cu118. Install a PyTorch build suitable
for your device, then:

```bash
git clone https://github.com/chang-cai/STMP.git
cd STMP
pip install -r requirements.txt
```

GPU execution requires a compatible CUDA toolkit and C++ compiler to build the
resampling extension on its first run.

## Pretrained models

Download both models from the [release assets](https://github.com/chang-cai/STMP/releases/tag/v1.0.1)
and place them in `checkpoints/`:

```text
checkpoints/score_first.pth
checkpoints/score_second.pth
```

Each file is approximately 250 MiB. See [download commands and checksums](checkpoints/README.md).

## Run

```bash
python demo_stmp.py
python demo_qstmp.py --bits 4
```

Defaults: 10 images, 20 iterations, sampling ratio 0.8, noise standard deviation
0.1, damping 1.0 and seed 2026.

For 1-bit quantization:

```bash
python demo_qstmp.py --bits 1 --beta 0.6 --iterations 100
```

To save figures on a server without a display:

```bash
CUDA_VISIBLE_DEVICES=0 python demo_qstmp.py --bits 4 --no-show --output-dir outputs/qstmp
```

Use `--help` to see all options. Numerical tests and experiment results are
described in [VALIDATION.md](VALIDATION.md).

## Citation

If you find this code useful in your research, please cite our paper:

```bibtex
@article{cai2026stmp,
  author  = {Cai, Chang and Jiang, Hao and Yuan, Xiaojun and Zhang, Ying-Jun Angela},
  title   = {Score-Based Turbo Message Passing for Plug-and-Play Compressive Imaging},
  journal = {IEEE Transactions on Signal Processing},
  year    = {2026},
  volume  = {74},
  pages   = {3536--3552},
  doi     = {10.1109/TSP.2026.3720360}
}
```

## License

[MIT](LICENSE). Upstream-derived network and resampling code retains its
copyright notices and [Apache-2.0 license](LICENSE-APACHE-2.0).
