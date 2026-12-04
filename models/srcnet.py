"""Two-stage SRCNet model built on CLIP and sd-vae-ft-mse."""

from contextlib import nullcontext

import numpy as np
import torch
from torch import nn

from .cdrc_fusion import CrossDepthResponseCooperation
from .sar_backbone import SharedAuthenticityRepresentation
from .sro_probe import SelfReferencedOperationResponse, jpeg_compress


def make_processor(config):
    """Load the CLIP image processor."""
    from transformers import CLIPImageProcessor

    return CLIPImageProcessor.from_pretrained(
        config["clip_model"], local_files_only=config["local_files_only"]
    )


class SRCNet(nn.Module):
    """Combine static authenticity logits with a learned cross-depth response update."""

    def __init__(self, config, *, pretrained=False):
        super().__init__()
        self.sar = SharedAuthenticityRepresentation(
            config["clip_model"], pretrained=pretrained,
            local_files_only=config["local_files_only"],
        )
        self.probe = SelfReferencedOperationResponse(
            config["jpeg_quality"], config["response_scale"],
        )
        self.cdrc = CrossDepthResponseCooperation()
        self.config = config

    def autocast_encoder(self, device):
        """Use BF16 autocast on CUDA when configured, otherwise FP32."""
        if device.type == "cuda" and self.config["encoder_precision"] == "bf16":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    @torch.no_grad()
    def encode_views(self, rgb, processor, vae):
        """Return [B, 24, 3, 64, 4, 4] trajectories and [B, 2] static logits.

        Inputs are unnormalized uint8 RGB224 in [B, 3, 224, 224] order.
        """
        if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (3, 224, 224) or not len(rgb):
            raise ValueError("Expected a nonempty uint8 RGB224 batch")
        device = self.probe.P.device
        view_batches, base_batches = [], []
        microbatch = self.config["encoder_batch_size"]
        for start in range(0, len(rgb), microbatch):
            original = rgb[start:start + microbatch]
            reconstructed = self.probe.reconstruct(vae, original, self.config["vae_batch_size"])
            compressed = np.stack([jpeg_compress(image, self.probe.jpeg_quality) for image in original])
            region_views = []
            for index, view in enumerate((original, reconstructed, compressed)):
                pixel_values = processor(
                    images=list(view), input_data_format="channels_first",
                    do_resize=False, do_center_crop=False, return_tensors="pt",
                )["pixel_values"].to(device)
                with self.autocast_encoder(device):
                    logits, blocks = self.sar(pixel_values, patch_layers=True)
                region_views.append(self.probe.regions(blocks))
                del blocks
                if index == 0:
                    base_batches.append(logits)
            view_batches.append(torch.stack(region_views, dim=2))
        return torch.cat(view_batches), torch.cat(base_batches)

    def score_features(self, trajectories, base_logits, *, return_routing=False):
        """Compute updated binary logits from regional trajectories and static logits in FP32."""
        device = self.cdrc.projection[0].weight.device
        with torch.autocast(device.type, enabled=False):
            states, query = self.probe(trajectories.detach().to(device))
            output = self.cdrc(states, query, return_routing=return_routing)
            delta, routing = output if return_routing else (output, None)
            base_logits = base_logits.detach().to(device, dtype=torch.float32)
            logits = torch.stack((base_logits[:, 0], base_logits[:, 1] + delta), dim=1)
        return (logits, routing) if return_routing else logits

    def forward(self, rgb, processor, vae, *, return_routing=False):
        """Score [B, 3, 224, 224] uint8 RGB images as two logits per image."""
        trajectories, logits = self.encode_views(rgb, processor, vae)
        return self.score_features(trajectories, logits, return_routing=return_routing)
