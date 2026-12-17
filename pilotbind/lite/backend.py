"""Reduced-step private previews with an unchanged SD 2.1 release and public attack."""

from __future__ import annotations

import numpy as np
from PIL import Image

from pilotbind.images import Backend, image512
from pilotbind.trajectory import STEPS


def step_map(count):
    if type(count) is not int or not 12 <= count <= 50:
        raise ValueError("Use 12 to 50 DDIM steps")
    return {round(count * t / 50): t for t in STEPS}


class LiteBackend(Backend):
    def preview(self, prompts, latents, *, steps, order):
        from diffusers import DPMSolverMultistepScheduler

        if (
            not prompts
            or latents.shape != (len(prompts), 4, 64, 64)
            or not np.isfinite(latents).all()
            or type(steps) is not int
            or not 4 <= steps <= 50
            or order not in (1, 2)
        ):
            raise ValueError("Invalid preview inputs")
        if steps == 50 and order == 1:
            return self.generate(prompts, latents)
        pipe = self.pipe
        torch = self.torch
        # Keep the release sampler intact across all intermediate estimates.
        scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, solver_order=order)
        with torch.no_grad():
            positive, negative = pipe.encode_prompt(prompts, "cuda", 1, True)
            embeddings = torch.cat([negative, positive])
            scheduler.set_timesteps(steps, device="cuda")
            z = (
                torch.as_tensor(latents, device="cuda", dtype=torch.float16)
                * scheduler.init_noise_sigma
            )
            for t in scheduler.timesteps:
                x = scheduler.scale_model_input(torch.cat([z, z]), t)
                pred = pipe.unet(x, t, encoder_hidden_states=embeddings, return_dict=False)[0]
                a, b = pred.chunk(2)
                z = scheduler.step(a + 7.5 * (b - a), t, z, return_dict=False)[0]
            rgb = pipe.vae.decode(z / pipe.vae.config.scaling_factor, return_dict=False)[0].float()
            if not torch.isfinite(rgb).all():
                raise ValueError("Invalid preview pixels")
            pixels = (
                (rgb / 2 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            )
        return [Image.fromarray(x) for x in pixels]

    def verification_path(self, images, steps):
        """The positions in the returned trace denote fractions of the reader's own budget."""
        if steps == 50:
            return self.invert(images)
        mapping = step_map(steps)
        if not images:
            raise ValueError("Empty queries")
        torch = self.torch
        with torch.no_grad():
            emb, _ = self.pipe.encode_prompt([""], "cuda", 1, False)
            x = np.stack([np.asarray(image512(im), np.float32) / 127.5 - 1.0 for im in images])
            x = (
                torch.from_numpy(x)
                .permute(0, 3, 1, 2)
                .contiguous()
                .to(device="cuda", dtype=torch.float16)
            )
            z = self.pipe.vae.encode(x).latent_dist.mean * self.pipe.vae.config.scaling_factor
            self.inverse.set_timesteps(steps, device="cuda")
            saved = {0: z}
            for i, t in enumerate(self.inverse.timesteps, 1):
                x = self.inverse.scale_model_input(z, t)
                prediction = self.pipe.unet(
                    x, t, encoder_hidden_states=emb.expand(len(images), -1, -1), return_dict=False
                )[0]
                z = self.inverse.step(prediction, t, z, return_dict=False)[0]
                if i in mapping:
                    saved[mapping[i]] = z
            values = torch.stack([saved[t] for t in STEPS], dim=1).float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("Invalid reconstruction")
        return [dict(zip(STEPS, x, strict=True)) for x in values]
