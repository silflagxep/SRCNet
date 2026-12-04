"""Shared authenticity representation adapted from the MIT-licensed GenD.

Copyright (c) 2025 Andy (GenD). See THIRD_PARTY_NOTICES.md.
The visual encoder uses OpenAI CLIP ViT-L/14 through Transformers.
"""

import torch
from torch import nn
from torch.nn import functional as F


class SharedAuthenticityRepresentation(nn.Module):
    """Adapt the visual LayerNorms and classify the normalized 1024-D CLS vector."""

    def __init__(self, model_id, *, pretrained, local_files_only=False):
        super().__init__()
        from transformers import CLIPModel, CLIPVisionConfig, CLIPVisionModel

        options = {"local_files_only": local_files_only}
        if pretrained:
            clip = CLIPModel.from_pretrained(model_id, **options)
            self.vision = clip.vision_model
            config = clip.config.vision_config
        else:
            config = CLIPVisionConfig.from_pretrained(model_id, **options)
            self.vision = CLIPVisionModel(config).vision_model
        if (config.image_size, config.patch_size, config.hidden_size,
                config.num_hidden_layers) != (224, 14, 1024, 24):
            raise ValueError("SRCNet requires the 224-pixel CLIP ViT-L/14 encoder")
        self.classifier = nn.Linear(config.hidden_size, 2)
        self.vision.requires_grad_(False)
        for module in self.vision.modules():
            if isinstance(module, nn.LayerNorm):
                module.requires_grad_(True)

    def forward(self, pixel_values, *, patch_layers=False):
        """Map normalized [B, 3, 224, 224] to [B, 2] and optional block tokens.

        The second return value contains 24 tensors [B, 257, 1024] when
        requested, omitting the embedding layer and including the final block.
        """
        output = self.vision(pixel_values, output_hidden_states=patch_layers)
        logits = self.classifier(F.normalize(output.pooler_output, p=2, dim=1))
        layers = output.hidden_states[1:] if patch_layers else None
        return logits.float(), layers
