"""Evaluate SRCNet on image and video test groups."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.srcnet import SRCNet, make_processor
from models.sro_probe import SelfReferencedOperationResponse
from utils.checkpoints import read_checkpoint, restore_checkpoint
from utils.data import FrameDataset, canonical_rgb, read_config, read_manifest, write_csv
from utils.metrics import aggregate_units, summarize


@torch.inference_mode()
def evaluate(model, records, processor, device, vae):
    """Score unique image inputs and aggregate their probabilities by group."""
    unique = {row["sample_id"]: row for row in records}
    members = sorted(unique.values(), key=lambda row: row["path"])
    scores = {}
    batch_size = model.config["encoder_batch_size"]
    for start in range(0, len(members), batch_size):
        subset = members[start:start + batch_size]
        if vae is None:
            dataset = FrameDataset(subset, processor)
            pixels = torch.stack([tensor for tensor, _ in dataset]).to(device)
            with model.autocast_encoder(device):
                logits, _ = model.sar(pixels)
        else:
            rgb = np.stack([canonical_rgb(row["file"], processor) for row in subset])
            logits = model(rgb, processor, vae)
        probabilities = logits.cpu().softmax(dim=1).numpy()
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("Nonfinite evaluation scores")
        scores.update((row["sample_id"], p) for row, p in zip(subset, probabilities))
    return aggregate_units(records, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose an empty evaluation output directory")
    config = read_config(args.config)["model"]
    checkpoint = read_checkpoint(args.checkpoint)
    device = torch.device(args.device)
    model = SRCNet(config)
    restore_checkpoint(model, checkpoint)
    model.to(device).eval().requires_grad_(False)
    processor = make_processor(config)
    vae = None
    if checkpoint["use_response"]:
        vae = SelfReferencedOperationResponse.load_vae(
            config["vae_model"], device, config["local_files_only"]
        )
    records = read_manifest(args.manifest, args.data_root, evaluation=True)
    units = evaluate(model, records, processor, device, vae)
    metrics = summarize(units)
    write_csv(output / "metrics.csv", [dict(group=group, **values) for group, values in metrics.items()])
    write_csv(output / "unit_scores.csv", [
        dict(group=group, unit_id=unit, label=label, prob_real=real, prob_fake=fake)
        for group, values in units.items() for unit, label, real, fake in values
    ])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
