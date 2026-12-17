"""Offline, GPU-only image adapter. Importing this module loads no model."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .descriptors import unit, visual_bundle
from .trajectory import STEPS


@dataclass(frozen=True)
class Assets:
    sd21: Path
    sscd: Path
    dinov2: Path | None = None
    sd15: Path | None = None

    @classmethod
    def from_env(cls, transfer: bool = False, *, instance_only: bool = False) -> Assets:
        def path(name: str) -> Path:
            value = os.environ.get("PILOTBIND_" + name)
            if not value or not Path(value).exists():
                raise ValueError(f"Set PILOTBIND_{name} to a locally staged model on the GPU server")
            return Path(value).resolve()

        return cls(
            path("SD21"),
            path("SSCD"),
            None if instance_only else path("DINOV2"),
            path("SD15") if transfer else None,
        )


def offline_gpu():
    """Require an explicitly selected remote GPU before importing inference code."""
    if sys.platform != "linux" or os.getenv("PILOTBIND_REMOTE") != "1":
        raise RuntimeError("Image inference requires an opted-in remote Linux GPU")
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or visible == "-1":
        raise RuntimeError("Select one authorized idle GPU")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected a single visible CUDA device")
    return torch


def image512(image):
    from PIL import Image

    return image.convert("RGB").resize((512, 512), Image.Resampling.BICUBIC)


class Backend:
    """SD 2.1 issuance, empty-prompt inversion and frozen visual descriptors."""

    def __init__(self, assets: Assets):
        torch = offline_gpu()
        from diffusers import DDIMInverseScheduler, StableDiffusionImg2ImgPipeline
        from torchvision import transforms

        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.assets = assets
        self.pipe = self._pipeline(assets.sd21)
        self.inverse = DDIMInverseScheduler.from_config(self.pipe.scheduler.config)
        self.reconstruct = StableDiffusionImg2ImgPipeline(**self.pipe.components)
        self.reconstruct.set_progress_bar_config(disable=True)
        self.transfer = None
        self.instance = torch.jit.load(str(assets.sscd), map_location="cuda").eval()
        self.to_sscd = transforms.Compose(
            [
                transforms.Resize((320, 320)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        self.dino = None
        self.n_reg = 0
        if assets.dinov2 is None:
            return
        from transformers import AutoModel

        self.dino = (
            AutoModel.from_pretrained(
                str(assets.dinov2), local_files_only=True, trust_remote_code=False, use_safetensors=True
            )
            .eval()
            .to("cuda")
        )
        self.n_reg = int(getattr(self.dino.config, "num_register_tokens", 0))

    def _pipeline(self, path):
        from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

        pipe = StableDiffusionPipeline.from_pretrained(
            str(path), local_files_only=True, torch_dtype=self.torch.float16
        ).to("cuda")
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, solver_order=1)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    def generate(self, prompts: list[str], latents: np.ndarray, *, transfer: bool = False):
        """50-step first-order DPM sampling. The SD 1.5 adapter is evaluation-only."""
        from PIL import Image

        torch = self.torch
        if not prompts or latents.shape != (len(prompts), 4, 64, 64) or not np.isfinite(latents).all():
            raise ValueError("Mismatched or invalid latent batch")
        if transfer and self.transfer is None:
            if self.assets.sd15 is None:
                raise ValueError("Missing transfer checkpoint")
            self.transfer = self._pipeline(self.assets.sd15)
        pipe = self.transfer if transfer else self.pipe
        with torch.no_grad():
            positive, negative = pipe.encode_prompt(prompts, "cuda", 1, True)
            embeddings = torch.cat([negative, positive])
            sched = pipe.scheduler
            sched.set_timesteps(50, device="cuda")
            lat = torch.as_tensor(latents, device="cuda", dtype=torch.float16) * sched.init_noise_sigma
            for t in sched.timesteps:
                model_in = sched.scale_model_input(torch.cat([lat, lat]), t)
                noise = pipe.unet(model_in, t, encoder_hidden_states=embeddings, return_dict=False)[0]
                uncond, cond = noise.chunk(2)
                lat = sched.step(uncond + 7.5 * (cond - uncond), t, lat, return_dict=False)[0]
            rgb = pipe.vae.decode(lat / pipe.vae.config.scaling_factor, return_dict=False)[0].float()
            if not torch.isfinite(rgb).all():
                raise ValueError("Non-finite decoded pixels")
            pixels = (
                (rgb / 2 + 0.5).clamp(0, 1).mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            )
        return [Image.fromarray(x) for x in pixels]

    def invert(self, images) -> list[dict]:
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
            lat = self.pipe.vae.encode(x).latent_dist.mean * self.pipe.vae.config.scaling_factor
            self.inverse.set_timesteps(50, device="cuda")
            steps = {0: lat}
            for i, t in enumerate(self.inverse.timesteps, 1):
                model_in = self.inverse.scale_model_input(lat, t)
                pred = self.pipe.unet(
                    model_in,
                    t,
                    encoder_hidden_states=emb.expand(len(images), -1, -1),
                    return_dict=False,
                )[0]
                lat = self.inverse.step(pred, t, lat, return_dict=False)[0]
                if i in STEPS:
                    steps[i] = lat
            if set(steps) != set(STEPS):
                raise RuntimeError("Unexpected scheduler trajectory")
            data = torch.stack([steps[i] for i in STEPS], dim=1).float().cpu().numpy()
        return [dict(zip(STEPS, path)) for path in data]

    def purify(self, images, *, regeneration: bool = False):
        """Reconstruction consistency uses the same fixed seed per independent query."""
        torch = self.torch
        seed, strength, n = (190917, 0.06, 50) if regeneration else (99000, 0.05, 200)
        with torch.no_grad():
            rng = [torch.Generator(device="cuda").manual_seed(seed) for _ in images]
            return self.reconstruct(
                prompt=[""] * len(images),
                image=images,
                strength=strength,
                num_inference_steps=n,
                guidance_scale=1.0,
                generator=rng,
            ).images

    def sscd(self, images):
        torch = self.torch
        with torch.no_grad():
            x = torch.stack([self.to_sscd(im.convert("RGB")) for im in images]).to("cuda")
            return unit(self.instance(x).float().cpu().numpy())

    def features(self, images, *, instance_only: bool = False) -> list[dict]:
        from PIL import Image

        torch = self.torch
        emb = self.sscd(images)
        if instance_only:
            return [{"sscd": x} for x in emb]
        if self.dino is None:
            raise RuntimeError("The four-descriptor experiment needs DINOv2 assets")
        with torch.no_grad():
            pixels = np.stack(
                [
                    np.asarray(
                        im.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC), np.float32
                    )
                    / 255.0
                    for im in images
                ]
            )
            x = torch.from_numpy(pixels).permute(0, 3, 1, 2).contiguous().to("cuda")
            mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
            std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
            tokens = self.dino(pixel_values=(x - mean) / std).last_hidden_state.float().cpu().numpy()
        return [
            visual_bundle(e, t[0], t[1 + self.n_reg :], np.asarray(im.convert("RGB"), np.uint8))
            for e, t, im in zip(emb, tokens, images, strict=True)
        ]
