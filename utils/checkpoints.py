"""Save and load SRCNet checkpoints."""

from pathlib import Path

import torch

FORMAT = "srcnet-v1"


def save_checkpoint(path, model, *, use_response):
    """Save model weights and active detector mode."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "format": FORMAT,
        "use_response": use_response,
        "sar": model.sar.state_dict(),
        "cdrc": model.cdrc.state_dict(),
        "projection": model.probe.P.detach().cpu(),
    }, pending)
    pending.replace(path)


def read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != FORMAT:
        raise ValueError("Unsupported checkpoint format")
    return checkpoint


def restore_checkpoint(model, checkpoint):
    model.sar.load_state_dict(checkpoint["sar"], strict=True)
    model.cdrc.load_state_dict(checkpoint["cdrc"], strict=True)
    model.probe.P.copy_(validate_projection(checkpoint["projection"]))


def validate_projection(projection):
    if not isinstance(projection, torch.Tensor) or projection.shape != (1024, 64):
        raise ValueError("Expected a [1024, 64] projection tensor")
    projection = projection.float()
    torch.testing.assert_close(
        projection.T @ projection,
        torch.eye(64, device=projection.device),
        rtol=0.0,
        atol=1e-5,
    )
    return projection
