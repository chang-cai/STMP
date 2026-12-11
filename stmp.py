"""STMP and Q-STMP reconstruction without access to ground-truth images."""
from dataclasses import dataclass
import math
import torch
import torch_dct as dct
from quantization import legacy_mmse


class DCTSelect:
    """Randomly selected rows of an orthonormal DCT with a random sign mask."""
    def __init__(self, image_shape, measurements, device):
        self.image_shape = tuple(image_shape)
        self.n = math.prod(self.image_shape)
        self.m = int(measurements)
        self.device = torch.device(device)
        if not 0 < self.m < self.n:
            raise ValueError('measurement count must be between 1 and N-1')
        self.indices = torch.randperm(self.n, device=self.device)[:self.m]
        self.signs = (2 * (torch.rand(self.n) > .5).float() - 1).to(self.device)

    def A(self, image):
        return dct.dct(self.signs * image.reshape(-1), norm='ortho')[self.indices]

    def At(self, measurements):
        full = torch.zeros(self.n, dtype=measurements.dtype, device=measurements.device)
        full[self.indices] = measurements
        return self.signs * dct.idct(full, norm='ortho')


@dataclass
class Iteration:
    number: int
    linear_estimate: torch.Tensor
    recovered: torch.Tensor


def iterate_reconstruction(measurements, operator, denoiser, noise_sigma,
                           iterations=20, damping=1., quantized=None,
                           dequantizer=legacy_mmse):
    """Yield estimates for evaluation; truth is deliberately absent from this API.

    denoiser(mean, channel_variances) returns posterior mean and variances.
    If quantized is provided, only its bin values/indices/step enter module C;
    unquantized measurement values are not used by the Q-STMP iteration.
    """
    if iterations < 1 or not 0 < damping <= 1 or noise_sigma <= 0:
        raise ValueError('require iterations >= 1, 0 < damping <= 1 and noise_sigma > 0')
    if measurements.ndim != 2 or measurements.shape[1] != operator.m:
        raise ValueError('measurements must have shape [channels, M]')
    noise_variance = noise_sigma ** 2
    x_prior = torch.full((measurements.shape[0], *operator.image_shape), .5,
                         dtype=measurements.dtype, device=measurements.device)
    v_prior = torch.mean(x_prior ** 2, dim=(1, 2))
    if quantized is not None:
        z_prior = torch.stack([operator.A(channel) for channel in x_prior])
        vz_prior = v_prior.mean()
    for iteration in range(iterations):
        if quantized is None:
            pseudo_y, pseudo_variance = measurements, noise_variance
        else:
            z_post, vz_post = dequantizer(quantized, z_prior, vz_prior, noise_variance)
            pseudo_variance = 1 / (1 / vz_post - 1 / vz_prior)
            pseudo_y = pseudo_variance * (z_post / vz_post - z_prior / vz_prior)
        x_post, x_ext = torch.zeros_like(x_prior), torch.zeros_like(x_prior)
        v_post, v_ext = torch.zeros_like(v_prior), torch.zeros_like(v_prior)
        for c in range(measurements.shape[0]):
            vp = v_prior[c]
            x_post[c] = x_prior[c] + vp / (vp + pseudo_variance) * operator.At(
                pseudo_y[c] - operator.A(x_prior[c])).reshape(operator.image_shape)
            v_post[c] = vp - (operator.m / operator.n) * (vp ** 2 / (vp + pseudo_variance))
            v_ext[c] = 1 / (1 / v_post[c] - 1 / vp)
            x_ext[c] = v_ext[c] * (x_post[c] / v_post[c] - x_prior[c] / vp)
        if iteration:
            x_ext = (1 - damping) * x_ext_old + damping * x_ext
            v_ext = (1 - damping) * v_ext_old + damping * v_ext
        x_ext_old, v_ext_old = x_ext, v_ext
        recovered, v_recovered = denoiser(x_ext, v_ext)
        v_feedback = 1 / (1 / v_recovered - 1 / v_ext)
        x_feedback = v_feedback[:, None, None] * (
            recovered / v_recovered[:, None, None] - x_ext / v_ext[:, None, None])
        if iteration:
            x_feedback = (1 - damping) * x_feedback_old + damping * x_feedback
            v_feedback = (1 - damping) * v_feedback_old + damping * v_feedback
        x_feedback_old, v_feedback_old = x_feedback, v_feedback
        if not all(torch.isfinite(x).all() for x in (x_post, recovered, x_feedback, v_feedback)):
            raise FloatingPointError('non-finite message at iteration %d; check noise, bits and damping' % (iteration + 1))
        x_prior, v_prior = x_feedback, v_feedback
        if quantized is not None:
            z_prior = torch.stack([operator.A(channel) for channel in x_prior])
            vz_prior = v_prior.mean()
        yield Iteration(iteration + 1, x_post, recovered)
