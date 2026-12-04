"""Self-referenced operation probes using CLIP and sd-vae-ft-mse."""

from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch import nn
from torch.nn import functional as F


def orthogonal_projection():
    """Generate a signed reduced QR projection matrix of shape [1024, 64]."""
    matrix = torch.randn((1024, 64), dtype=torch.float64)
    q, r = torch.linalg.qr(matrix, mode="reduced")
    return (q * torch.where(r.diagonal() < 0, -1.0, 1.0)).float()


def jpeg_compress(image, quality=85):
    """Apply a JPEG encode/decode round-trip to a uint8 [3, H, W] image."""
    buffer = BytesIO()
    Image.fromarray(np.ascontiguousarray(image.transpose(1, 2, 0))).save(
        buffer, format="JPEG", quality=quality, subsampling=2,
        optimize=False, progressive=False,
    )
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return np.array(decoded.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1).copy()


def processed_view(image, operation):
    """Apply an outer perturbation view (JPEG, blur, or scaling) to uint8 RGB pixels."""
    if operation == "J":
        return jpeg_compress(image)
    pil = Image.fromarray(np.ascontiguousarray(image.transpose(1, 2, 0)))
    if operation == "G":
        pil = pil.filter(ImageFilter.GaussianBlur(radius=0.5))
    elif operation == "S":
        pil = pil.resize((168, 168), Image.Resampling.BICUBIC)
        pil = pil.resize((224, 224), Image.Resampling.BICUBIC)
    else:
        raise ValueError(f"Unknown processed view {operation!r}")
    return np.array(pil, dtype=np.uint8).transpose(2, 0, 1).copy()


class SelfReferencedOperationResponse(nn.Module):
    """Generate paired operation views and project CLIP patch tokens into regions."""

    def __init__(self, jpeg_quality=85, response_scale=32):
        super().__init__()
        self.register_buffer("P", orthogonal_projection())
        self.jpeg_quality = jpeg_quality
        self.response_scale = response_scale

    @staticmethod
    def load_vae(model_id, device, local_files_only=False):
        """Load the frozen FP32 VAE reconstruction operator."""
        from diffusers import AutoencoderKL

        vae = AutoencoderKL.from_pretrained(
            model_id, use_safetensors=True,
            torch_dtype=torch.float32, local_files_only=local_files_only,
        )
        vae.disable_slicing()
        vae.disable_tiling()
        return vae.to(device).eval().requires_grad_(False)

    @staticmethod
    @torch.no_grad()
    def reconstruct(vae, rgb, microbatch=8):
        """Return VAE-reconstructed uint8 [B, 3, 224, 224] images."""
        if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (3, 224, 224):
            raise ValueError("Expected a uint8 RGB224 batch")
        device = next(vae.parameters()).device
        reconstructed = []
        for start in range(0, len(rgb), microbatch):
            pixels = torch.from_numpy(rgb[start:start + microbatch].copy()).to(device)
            pixels = pixels.float() / 127.5 - 1
            with torch.autocast(device.type, enabled=False):
                latent = vae.encode(pixels).latent_dist.mode()
                decoded = vae.decode(latent).sample
            if decoded.shape != pixels.shape or not torch.isfinite(decoded).all():
                raise FloatingPointError("Invalid VAE reconstruction")
            reconstructed.append(((decoded + 1) / 2).clamp(0, 1).mul(255).round().byte().cpu().numpy())
        return np.concatenate(reconstructed)

    def regions(self, blocks):
        """Reduce 24 sets of [B, 257, 1024] tokens to [B, 24, 64, 4, 4]."""
        projected = []
        with torch.autocast(self.P.device.type, enabled=False):
            for block in blocks:
                patches = F.normalize(block[:, 1:, :].float(), dim=-1)
                grid = patches.reshape(-1, 4, 4, 4, 4, 1024).mean((2, 4))
                projected.append((grid @ self.P).permute(0, 3, 1, 2).contiguous())
        return torch.stack(projected, dim=1)

    def forward(self, trajectories):
        """Map regional views [B, 24, 3, 64, 4, 4] to states and static queries.

        Returns [B*16, 24, 128] paired responses and [B*16, 64] queries.
        """
        if trajectories.ndim != 6 or trajectories.shape[1:] != (24, 3, 64, 4, 4):
            raise ValueError("Expected original, reconstructed and compressed region trajectories")
        original, reconstructed, compressed = trajectories.float().unbind(dim=2)
        responses = torch.cat((
            torch.asinh(self.response_scale * (original - reconstructed)),
            torch.asinh(self.response_scale * (original - compressed)),
        ), dim=2)
        states = responses.permute(0, 3, 4, 1, 2).reshape(-1, 24, 128)
        query = torch.asinh(self.response_scale * original[:, -1])
        return states, query.permute(0, 2, 3, 1).reshape(-1, 64)
