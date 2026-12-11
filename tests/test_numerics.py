"""Numerical contracts: sensing adjoint and legacy quantization behavior."""
import importlib.util
import unittest
import torch


class NumericsTests(unittest.TestCase):
    def modules(self):
        self.assertIsNotNone(importlib.util.find_spec('stmp'), 'shared solver is missing')
        self.assertIsNotNone(importlib.util.find_spec('quantization'), 'quantizer is missing')
        import stmp
        import quantization
        return stmp, quantization

    def test_dct_adjoint_and_row_orthogonality(self):
        stmp, _ = self.modules()
        torch.manual_seed(12)
        op = stmp.DCTSelect((8, 8), 32, torch.device('cpu'))
        x, z = torch.randn(64), torch.randn(32)
        self.assertTrue(torch.allclose(torch.dot(op.A(x), z), torch.dot(x, op.At(z)), atol=1e-5))
        self.assertTrue(torch.allclose(op.A(op.At(z)), z, atol=1e-5))

    def test_legacy_quantization_levels_and_observed_step(self):
        _, q = self.modules()
        obs = q.quantize(torch.tensor([-3., -1., 0., 1., 3.]), bits=2)
        self.assertEqual(float(obs.step), 1.5)
        self.assertEqual(obs.indices.tolist(), [0, 1, 2, 2, 3])
        self.assertEqual(obs.values.tolist(), [-2.25, -.75, .75, .75, 2.25])

    def test_finite_bin_mmse_matches_symmetric_truncated_normal(self):
        _, q = self.modules()
        obs = q.QuantizedMeasurements(torch.tensor([0.], dtype=torch.float64), torch.tensor([1]),
                                      torch.tensor(2., dtype=torch.float64), 2)
        mean, var = q.legacy_mmse(obs, torch.zeros(1, dtype=torch.float64), torch.tensor(1.), 0.)
        self.assertAlmostEqual(float(mean[0]), 0., places=12)
        # Variance of N(0,1) truncated to [-1,1], independently tabulated.
        self.assertAlmostEqual(float(var), 0.291125094772793, places=6)

    def test_invalid_quantizer_settings_rejected(self):
        _, q = self.modules()
        for bits in [0, -1, 1.5]:
            with self.assertRaises(ValueError):
                q.quantize(torch.tensor([-1., 1.]), bits)
        with self.assertRaises(ValueError):
            q.quantize(torch.ones(3), 2)

    def test_stmp_gaussian_prior_matches_closed_form_posterior(self):
        stmp, _ = self.modules()
        torch.manual_seed(6)
        op = stmp.DCTSelect((8, 8), 32, 'cpu')
        y = torch.randn(3, 32)
        def gaussian_denoiser(mean, variance):
            return mean / (1 + variance[:, None, None]), variance / (1 + variance)
        states = list(stmp.iterate_reconstruction(y, op, gaussian_denoiser, .1, iterations=3))
        expected = torch.stack([op.At(channel).reshape(8, 8) / 1.01 for channel in y])
        self.assertTrue(torch.allclose(states[-1].recovered, expected, atol=3e-6))

    def test_qstmp_uses_only_quantized_observations(self):
        stmp, q = self.modules()
        torch.manual_seed(7)
        op = stmp.DCTSelect((8, 8), 32, 'cpu')
        y = torch.randn(3, 32)
        bins = q.quantize(y, 2)
        def gaussian_denoiser(mean, variance):
            return mean / (1 + variance[:, None, None]), variance / (1 + variance)
        a = list(stmp.iterate_reconstruction(y, op, gaussian_denoiser, .1, 2, quantized=bins))
        b = list(stmp.iterate_reconstruction(torch.zeros_like(y), op, gaussian_denoiser, .1, 2, quantized=bins))
        self.assertTrue(torch.equal(a[-1].recovered, b[-1].recovered))


if __name__ == '__main__':
    unittest.main()
