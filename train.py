"""Train the static detector, build the reconstruction pool, or train the readout."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from models.srcnet import SRCNet, make_processor
from models.sro_probe import SelfReferencedOperationResponse, processed_view
from utils.checkpoints import read_checkpoint, save_checkpoint, validate_projection
from utils.data import (
    MANIPULATIONS, FrameDataset, VideoStream, canonical_rgb, choose_pool_parents,
    read_config, read_manifest, source_augmentation, write_csv,
)
from utils.metrics import aggregate_units, macro_ap

PROCESSED_OPS = ("J", "G", "S")


def new_output(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Choose an empty output directory: {path}")
    return path


def load_vae(config, device):
    return SelfReferencedOperationResponse.load_vae(
        config["vae_model"], device, config["local_files_only"]
    )


def build_pool(args, config, processor, device, target):
    train = read_manifest(args.train_manifest, args.data_root)
    count = config["stage2"]["pool_size"]
    parents = choose_pool_parents(train, count)
    vae = load_vae(config["model"], device)
    batch = config["model"]["vae_batch_size"]
    images = target / "images"
    images.mkdir()
    manifest = []
    for start in range(0, count, batch):
        rows = parents[start:start + batch]
        rgb = np.stack([canonical_rgb(row["file"], processor) for row in rows])
        generated = SelfReferencedOperationResponse.reconstruct(vae, rgb, batch)
        for index, (parent, result) in enumerate(zip(rows, generated), start=start):
            path = images / f"{index:05d}.png"
            Image.fromarray(result.transpose(1, 2, 0)).save(path, format="PNG")
            manifest.append({
                "path": path.relative_to(target).as_posix(),
                "sample_id": "R:" + parent["sample_id"],
                "parent_id": parent["sample_id"],
                "video_id": parent["video_id"],
                "label": 1,
                "mechanism": "reconstruction",
            })
    write_csv(target / "pool.csv", manifest)


@torch.no_grad()
def validation(model, rows, processor, device, vae=None):
    model.eval()
    unique = list({row["sample_id"]: row for row in rows}.values())
    parent_scores, scores = {}, {}
    batch = model.config["encoder_batch_size"]
    for start in range(0, len(unique), batch):
        subset = unique[start:start + batch]
        if vae is None:
            items = FrameDataset(subset, processor)
            pixels = torch.stack([tensor for tensor, _ in items]).to(device)
            with model.autocast_encoder(device):
                parent, _ = model.sar(pixels)
            logits = parent
        else:
            rgb = np.stack([canonical_rgb(row["file"], processor) for row in subset])
            trajectories, parent = model.encode_views(rgb, processor, vae)
            logits = model.score_features(trajectories, parent)
        parent_probs = parent.cpu().softmax(1).numpy()
        endpoint_probs = logits.cpu().softmax(1).numpy()
        for row, p, s in zip(subset, parent_probs, endpoint_probs):
            parent_scores[row["sample_id"]] = p
            scores[row["sample_id"]] = s
    group = "FFPP_source_validation"
    return (
        macro_ap(aggregate_units(rows, parent_scores)[group]),
        macro_ap(aggregate_units(rows, scores)[group]),
    )


def train_sar(args, config, processor, device, target, train, val):
    setup = config["stage1"]
    model = SRCNet(config["model"], pretrained=True).to(device)
    loader = DataLoader(
        FrameDataset(train, processor, source_augmentation()),
        batch_size=setup["batch_size"],
        shuffle=True,
        drop_last=True,
        num_workers=setup["workers"],
        pin_memory=device.type == "cuda",
    )
    if len(loader) == 0:
        raise ValueError("Training manifest is smaller than one Stage 1 batch")
    params = [(name, param) for name, param in model.sar.named_parameters() if param.requires_grad]
    decay = [param for name, param in params if "bias" not in name and "norm" not in name]
    no_decay = [param for name, param in params if "bias" in name or "norm" in name]
    optimizer = torch.optim.AdamW(
        [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=setup["learning_rate"], betas=tuple(setup["betas"]), weight_decay=setup["weight_decay"],
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=setup["cycle_epochs"] * len(loader), eta_min=setup["minimum_learning_rate"],
    )
    warmup_steps = setup["warmup_epochs"] * len(loader)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=setup["minimum_learning_rate"] / setup["learning_rate"],
        total_iters=warmup_steps,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], [warmup_steps])
    best = -float("inf")
    for epoch in range(1, setup["epochs"] + 1):
        model.sar.train()
        for pixels, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            with model.autocast_encoder(device):
                logits, _ = model.sar(pixels.to(device))
                loss = F.cross_entropy(logits, labels.to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()
        _, score = validation(model, val, processor, device)
        print(json.dumps({"epoch": epoch, "source_video_macro_ap": score}), flush=True)
        if score > best:
            save_checkpoint(target / "sar.pt", model, use_response=False)
            best = score


def pool_records(args, config):
    path = Path(args.pool_manifest)
    pool = read_manifest(path, path.parent)
    if len(pool) != config["stage2"]["pool_size"]:
        raise ValueError("Reconstruction pool does not match the configured size")
    if any(row["label"] != 1 for row in pool):
        raise ValueError("Reconstruction pool entries must have label 1")
    return pool


def training_batches(train, pool, updates):
    by_group = [[row for row in train if row["label"] == 0]]
    by_group.extend(
        [row for row in train if row["label"] == 1 and row["mechanism"] == kind]
        for kind in MANIPULATIONS
    )
    by_group.append(pool)
    counts = (64, 12, 12, 12, 12, 16)
    streams = [VideoStream(group) for group in by_group]
    for _ in range(updates):
        yield [row for stream, count in zip(streams, counts) for row in stream.take(count)]


def grouped_loss(logits):
    labels = torch.cat((torch.zeros(64), torch.ones(64))).to(logits.device, torch.long)
    values = F.cross_entropy(logits, labels, reduction="none")
    return 0.5 * values[:64].mean() + 0.4 * values[64:112].mean() + 0.1 * values[112:].mean()


def train_cdrc(args, config, processor, device, target, train, val):
    setup = config["stage2"]
    checkpoint = read_checkpoint(args.sar_checkpoint)
    if checkpoint["use_response"]:
        raise ValueError("Provide a Stage 1 static SAR checkpoint")
    model = SRCNet(config["model"]).to(device)
    model.sar.load_state_dict(checkpoint["sar"], strict=True)
    model.probe.P.copy_(validate_projection(checkpoint["projection"]).to(device))
    model.sar.eval().requires_grad_(False)
    vae = load_vae(config["model"], device)
    pool = pool_records(args, config)
    optimizer = torch.optim.AdamW(
        model.cdrc.parameters(),
        lr=setup["learning_rate"],
        betas=tuple(setup["betas"]),
        eps=setup["epsilon"],
        weight_decay=setup["weight_decay"],
    )
    for step, batch in enumerate(training_batches(train, pool, setup["updates"]), start=1):
        clean = np.stack([canonical_rgb(row["file"], processor) for row in batch])
        processed = np.stack([processed_view(rgb, random.choice(PROCESSED_OPS)) for rgb in clean])
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for view in (clean, processed):
            features, base = model.encode_views(view, processor, vae)
            losses.append(grouped_loss(model.score_features(features, base)))
        loss = (losses[0] + losses[1]) / 2
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite Stage 2 loss")
        loss.backward()
        optimizer.step()
        if step == 1 or step % 64 == 0:
            print(json.dumps({"step": step, "loss": loss.item()}), flush=True)
    parent, endpoint = validation(model, val, processor, device, vae)
    accepted = endpoint > parent
    save_checkpoint(target / "srcnet_readout_endpoint.pt", model, use_response=True)
    save_checkpoint(target / "srcnet.pt", model, use_response=accepted)
    (target / "source_selection.json").write_text(json.dumps({
        "sar_source_video_macro_ap": parent,
        "endpoint_source_video_macro_ap": endpoint,
        "selected": "endpoint" if accepted else "sar",
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("sar", "pool", "cdrc"), required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--val-manifest")
    parser.add_argument("--pool-manifest")
    parser.add_argument("--sar-checkpoint")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.stage != "pool" and not args.val_manifest:
        parser.error("--val-manifest is required for both training stages")
    if args.stage == "cdrc" and not all((args.pool_manifest, args.sar_checkpoint)):
        parser.error("CDRC training requires --pool-manifest and --sar-checkpoint")
    config = read_config(args.config)
    device = torch.device(args.device)
    processor = make_processor(config["model"])
    target = new_output(args.output_dir)
    if args.stage == "pool":
        build_pool(args, config, processor, device, target)
        return
    train = read_manifest(args.train_manifest, args.data_root)
    val = read_manifest(args.val_manifest, args.data_root, evaluation=True)
    if any(row["group"] != "FFPP_source_validation" or row["unit_type"] != "video" for row in val):
        raise ValueError("Validation manifest must use group FFPP_source_validation with unit_type video")
    if {row["path"] for row in train} & {row["path"] for row in val}:
        raise ValueError("Train and validation manifests share frame paths")
    run = train_sar if args.stage == "sar" else train_cdrc
    run(args, config, processor, device, target, train, val)


if __name__ == "__main__":
    main()
