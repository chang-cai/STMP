"""Minimal FFHQ NCSN++ inference configuration and checkpoint loader."""
from pathlib import Path
from types import SimpleNamespace as NS
import torch


def model_config():
    return NS(training=NS(continuous=True), data=NS(image_size=256, num_channels=3, centered=False),
              model=NS(sigma_min=.01, sigma_max=348., num_scales=2000,
                       nf=128, ch_mult=(1, 1, 2, 2, 2, 2, 2), num_res_blocks=2,
                       attn_resolutions=(16,), dropout=0., resamp_with_conv=True,
                       conditional=True, fir=True, fir_kernel=[1, 3, 3, 1],
                       skip_rescale=True, resblock_type='biggan', progressive='output_skip',
                       progressive_input='input_skip', embedding_type='fourier', init_scale=0.,
                       progressive_combine='sum', fourier_scale=16, nonlinearity='swish',
                       scale_by_sigma=True))


def load_score_model(path, device):
    from models.ncsnpp import NCSNpp
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('Checkpoint not found: %s. See checkpoints/README.md.' % path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint['model'] if 'model' in checkpoint else checkpoint
    state = {key.removeprefix('module.') if hasattr(key, 'removeprefix') else
             (key[7:] if key.startswith('module.') else key): value for key, value in state.items()}
    model = NCSNpp(model_config())
    # Historical checkpoints omit this deterministic, non-learned noise schedule.
    # Recreate only this known buffer; all learned weights still load strictly.
    if 'sigmas' not in state:
        state['sigmas'] = model.sigmas.clone()
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


class ScoreDenoiser:
    def __init__(self, first_checkpoint, second_checkpoint, device):
        self.first = load_score_model(first_checkpoint, device)
        self.second = load_score_model(second_checkpoint, device)

    @torch.no_grad()
    def __call__(self, mean, variance):
        batched = mean.unsqueeze(0)
        std = torch.mean(torch.sqrt(torch.abs(variance))).unsqueeze(0)
        first, second = self.first(batched, std), self.second(batched, std)
        recovered = (batched + std ** 2 * first).squeeze(0)
        posterior = std ** 4 * second + std ** 2 * torch.ones_like(second)
        posterior = posterior.clamp_min(1e-6).mean(dim=(0, 2, 3))
        return recovered, posterior
