"""Shared demo data loading, evaluation and plotting (truth lives here only)."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
import scipy.io
import torch
from quantization import quantize
from score_model import ScoreDenoiser
from stmp import DCTSelect, iterate_reconstruction

ROOT = Path(__file__).resolve().parent


def load_images(path, count):
    data = scipy.io.loadmat(path)
    if 'batch' not in data:
        raise ValueError('MAT file must contain an array named batch')
    images = np.asarray(data['batch'], dtype=np.float32)
    if images.ndim != 4 or images.shape[1:] != (3, 256, 256):
        raise ValueError('expected batch shape [N, 3, 256, 256]')
    if not 1 <= count <= len(images):
        raise ValueError('num-images must be between 1 and %d' % len(images))
    images = images[:count]
    if not np.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError('test pixels must be finite values in [0, 1]')
    return torch.from_numpy(images)


def plot_results(truth, recovered, mse_a, mse_b, method, output_dir=None, show=True):
    import matplotlib.pyplot as plt
    iterations = np.arange(1, mse_b.shape[1] + 1)
    power = truth.square().mean(dim=(1, 2, 3)).numpy()[:, None]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for errors, label in [(mse_a, 'Module A'), (mse_b, 'Module B (recovered)')]:
        axes[0].semilogy(iterations, errors.mean(axis=0), marker='.', label=label)
        nmse = (errors / np.maximum(power, 1e-12)).mean(axis=0)
        axes[1].plot(iterations, 10 * np.log10(np.maximum(nmse, 1e-12)), marker='.', label=label)
    for axis, ylabel in zip(axes, ['Mean squared error', 'Mean normalized MSE (dB)']):
        axis.set(xlabel='Iteration', ylabel=ylabel)
        axis.grid(True, alpha=.25)
        axis.legend()
    fig.suptitle('%s: empirical error of MMSE reconstruction (%d images)' % (method, len(truth)))
    fig.tight_layout()
    rows = (len(truth) + 1) // 2
    comparison, grid = plt.subplots(rows, 4, figsize=(10, 2.6 * rows), squeeze=False)
    for axis in grid.flat:
        axis.axis('off')
    for i, (original, estimate) in enumerate(zip(truth, recovered)):
        row, col = i // 2, 2 * (i % 2)
        for axis, image, title in [(grid[row, col], original, 'Ground truth #%d' % i),
                                    (grid[row, col + 1], estimate, 'Recovered #%d' % i)]:
            # Same display range for both; never independently normalize images.
            axis.imshow(image.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy(), vmin=0, vmax=1)
            axis.set_title(title, fontsize=10)
    comparison.suptitle(method + ': ground truth and recovered images')
    comparison.tight_layout(rect=(0, 0, 1, .98))
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_dir / 'convergence.png', dpi=150, bbox_inches='tight')
        comparison.savefig(output_dir / 'reconstructions.png', dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    plt.close(fig)
    plt.close(comparison)


def main(quantized=False):
    method = 'Q-STMP' if quantized else 'STMP'
    parser = argparse.ArgumentParser(description=method + ' FFHQ reconstruction demo')
    parser.add_argument('--data', type=Path, default=ROOT / 'data/test_batch_10.mat')
    parser.add_argument('--first-checkpoint', type=Path,
                        default=Path(os.environ.get('STMP_FIRST_CHECKPOINT', ROOT / 'checkpoints/score_first.pth')))
    parser.add_argument('--second-checkpoint', type=Path,
                        default=Path(os.environ.get('STMP_SECOND_CHECKPOINT', ROOT / 'checkpoints/score_second.pth')))
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num-images', type=int, default=10)
    parser.add_argument('--iterations', type=int, default=20)
    parser.add_argument('--cr', type=float, default=.8)
    parser.add_argument('--sigma', type=float, default=.1)
    parser.add_argument('--beta', type=float, default=1.)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--output-dir', type=Path, help='optionally save figures as PNG')
    parser.add_argument('--no-show', action='store_true', help='headless execution; use with --output-dir')
    if quantized:
        parser.add_argument('--bits', type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.cr < 1 or args.sigma <= 0 or not 0 < args.beta <= 1 or args.iterations < 1:
        parser.error('require 0 < cr < 1, sigma > 0, 0 < beta <= 1 and iterations >= 1')
    if quantized and not 1 <= args.bits <= 16:
        parser.error('bits must be between 1 and 16')
    if args.no_show:
        import matplotlib
        matplotlib.use('Agg')
    truth = load_images(args.data, args.num_images)
    for checkpoint in (args.first_checkpoint, args.second_checkpoint):
        if not checkpoint.is_file():
            parser.error('checkpoint not found: %s; see checkpoints/README.md' % checkpoint)
    device = torch.device(args.device)
    denoiser = ScoreDenoiser(args.first_checkpoint, args.second_checkpoint, device)
    # Model construction consumes randomness; reset after loading for paired experiments.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    mse_a, mse_b = np.zeros((len(truth), args.iterations)), np.zeros((len(truth), args.iterations))
    recovered = []
    start = time.perf_counter()
    for sample, original in enumerate(truth):
        image = original.to(device)
        operator = DCTSelect(image.shape[-2:], int(args.cr * 256 * 256), device)
        # Ground truth is used ONLY to simulate the acquisition and compute errors.
        y = torch.stack([operator.A(channel) + args.sigma * torch.randn(operator.m, device=device)
                         for channel in image])
        bins = quantize(y, args.bits) if quantized else None
        solver_input = bins.values if bins is not None else y
        for state in iterate_reconstruction(solver_input, operator, denoiser, args.sigma,
                                             args.iterations, args.beta, quantized=bins):
            mse_a[sample, state.number - 1] = (image - state.linear_estimate).square().mean().item()
            mse_b[sample, state.number - 1] = (image - state.recovered).square().mean().item()
        recovered.append(state.recovered.detach().cpu())
        print('%s image %d/%d: MSE %.8g -> %.8g' %
              (method, sample + 1, len(truth), mse_b[sample, 0], mse_b[sample, -1]), flush=True)
    recovered = torch.stack(recovered)
    print('%s complete: mean MSE %.8g -> %.8g; %.2f seconds' %
          (method, mse_b[:, 0].mean(), mse_b[:, -1].mean(), time.perf_counter() - start), flush=True)
    plot_results(truth, recovered, mse_a, mse_b, method, args.output_dir, not args.no_show)
    return mse_a, mse_b, recovered
