"""Shared empty-prompt diffusion inversion with optional decoder inversion."""

from __future__ import annotations

import numpy as np

from pilotbind.images import image512
from pilotbind.trajectory import STEPS


class Inverter:
    """Fit one latent per query with the published VAE reconstruction loss."""

    def __init__(self, backend):
        self.b = backend
        self.vae = None

    def initialize_decoder(self):
        if self.vae is None:
            from diffusers import AutoencoderKL

            self.vae = (
                AutoencoderKL.from_pretrained(
                    str(self.b.assets.sd21),
                    subfolder="vae",
                    local_files_only=True,
                    torch_dtype=self.b.torch.float32,
                )
                .requires_grad_(False)
                .eval()
                .to("cuda")
            )

    def latent_sequence(self, images, stops):
        torch = self.b.torch
        if not stops or min(stops) < 0 or not images:
            raise ValueError("Expected images and nonnegative iteration counts")
        self.initialize_decoder()
        x = np.stack([np.asarray(image512(im), np.float32) / 127.5 - 1 for im in images])
        pixels = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to("cuda")
        scale = self.vae.config.scaling_factor
        with torch.no_grad():
            z0 = self.vae.encode(pixels).latent_dist.mean * scale
        if 0 in stops:
            yield 0, z0.half()
        with torch.enable_grad():
            z = torch.nn.Parameter(z0.detach().clone())
            optimizer = torch.optim.Adam([z], lr=0.01)
            for i in range(1, max(stops) + 1):
                optimizer.zero_grad(set_to_none=True)
                decoded = self.vae.decode(z / scale, return_dict=False)[0]
                (decoded - pixels).square().mean((1, 2, 3)).sum().backward()
                optimizer.step()
                if i in stops:
                    yield i, z.detach().half()

    def trajectory(self, latent):
        b = self.b
        torch = b.torch
        with torch.no_grad():
            emb, _ = b.pipe.encode_prompt([""], "cuda", 1, False)
            b.inverse.set_timesteps(50, device="cuda")
            steps = [latent]
            for i, t in enumerate(b.inverse.timesteps, 1):
                model_in = b.inverse.scale_model_input(latent, t)
                pred = b.pipe.unet(
                    model_in,
                    t,
                    encoder_hidden_states=emb.expand(len(latent), -1, -1),
                    return_dict=False,
                )[0]
                latent = b.inverse.step(pred, t, latent, return_dict=False)[0]
                if i in STEPS:
                    steps.append(latent)
            data = torch.stack(steps, dim=1).float().cpu().numpy()
        if not np.isfinite(data).all():
            raise ValueError("Nonfinite inversion")
        return [dict(zip(STEPS, row, strict=True)) for row in data]

    def invert(self, images, steps=100):
        if steps == 0:
            return self.b.invert(images)
        return self.trajectory(next(self.latent_sequence(images, (steps,)))[1])
