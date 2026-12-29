"""Small CPU-only contract test, independent of CIFAR downloads."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
import torch

from evaluator import current, legacy, main, restore


class Checkpoint(unittest.TestCase):
    def test_both_model_families(self):
        for mod in (legacy, current):
            options = dict(model_size="nano", time_steps=2, learnable_delay=False)
            if mod is current:
                options["surrogate_grad_clip"] = 16.0
            net = mod.build_discrete_ttfs_convnext(**options).eval()
            loaded = restore(options, net.state_dict()).eval()
            x = torch.rand(2, 3, 32, 32)
            with torch.no_grad():
                torch.testing.assert_close(net(x), loaded(x))

    def test_synthetic_eval(self):
        cfg = dict(model_size="nano", time_steps=2, surrogate_grad_clip=16.0,
                   learnable_delay=False, readout_mode="spike_integrator")
        model = current.build_discrete_ttfs_convnext(**cfg)
        with TemporaryDirectory() as d:
            ckpt = Path(d)/"net.pt"
            torch.save(dict(model=model.state_dict(), config=cfg), ckpt)
            args = SimpleNamespace(checkpoint=ckpt, config="", device="cpu",
                synthetic_data=True, batch_size=2, num_workers=0, max_batches=1, output_dir=d)
            with contextlib.redirect_stdout(io.StringIO()):
                result = main(args)
            self.assertEqual(result["test_samples"], 2)
            self.assertEqual(result["prediction_rule"], "spike_integrator")
            self.assertGreater(result["synops_per_sample_estimate"], 0)
            self.assertIsNone(result["spike_count_per_timestep_per_sample"])
