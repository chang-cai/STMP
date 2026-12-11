"""Q-STMP quantization and module-C posterior calculations.

The step is computed from noisy measurements, never from a clean image.
"""
from dataclasses import dataclass
import math
import torch


@dataclass
class QuantizedMeasurements:
    values: torch.Tensor
    indices: torch.Tensor
    step: torch.Tensor
    bits: int


def quantize(measurements, bits):
    if not isinstance(bits, int) or not 1 <= bits <= 16:
        raise ValueError('bits must be an integer between 1 and 16')
    if not torch.isfinite(measurements).all():
        raise ValueError('measurements must be finite')
    levels = 2 ** bits
    step = (measurements.max() - measurements.min()) / levels
    if step <= 0:
        raise ValueError('observed-range quantization requires nonconstant measurements')
    minimum = -step * (levels - 1) / 2
    indices = torch.round((measurements - minimum) / step).clamp(0, levels - 1)
    return QuantizedMeasurements(minimum + indices * step, indices.long(), step, bits)


def legacy_mmse(observations, prior_mean, prior_variance, noise_variance):
    """Module C posterior mean and averaged variance, as in the 1118 script."""
    scale = torch.sqrt(prior_variance + noise_variance)
    eta1 = ((prior_mean - (observations.values - observations.step / 2)) / scale).clamp(-4, 14)
    eta2 = ((prior_mean - (observations.values + observations.step / 2)) / scale).clamp(-14, 4)
    # Keep the original float32 scalar constants and arithmetic order.
    coefficient = 1.0 / torch.sqrt(torch.tensor(2 * math.pi))
    pdf1, pdf2 = coefficient * torch.exp(-.5 * eta1 ** 2), coefficient * torch.exp(-.5 * eta2 ** 2)
    sqrt2 = torch.sqrt(torch.tensor(2.0))
    cdf1, cdf2 = .5 * (1 + torch.erf(eta1 / sqrt2)), .5 * (1 + torch.erf(eta2 / sqrt2))
    mass = cdf1 - cdf2
    aux1 = (pdf1 - pdf2) / mass
    aux2 = (eta1 * pdf1 - eta2 * pdf2) / mass
    mean = prior_mean + prior_variance / scale * aux1
    variance = torch.mean(prior_variance - prior_variance ** 2 /
                          (prior_variance + noise_variance) * (aux2 + aux1 ** 2))
    return mean, variance
