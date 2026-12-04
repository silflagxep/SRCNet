"""Image and video evaluation metrics for SRCNet."""

from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from .data import MANIPULATIONS


def aggregate_units(rows, scores):
    """Aggregate two-column FP32 probabilities over video frames or image units."""
    buckets = defaultdict(dict)
    for row in rows:
        key = (row["group"], row["unit_id"])
        members = buckets[key]
        members[row["sample_id"]] = row
    groups = defaultdict(list)
    for (group, unit), members in buckets.items():
        row = next(iter(members.values()))
        label = row["label"]
        unit_type = row["unit_type"]
        if any((r["label"], r["unit_type"]) != (label, unit_type) for r in members.values()):
            raise ValueError(f"Conflicting label or unit type for {unit!r}")
        if unit_type == "image" and len(members) != 1:
            raise ValueError(f"Image unit {unit!r} has multiple members")
        probabilities = np.asarray([scores[key] for key in members], dtype=np.float32)
        real, fake = probabilities.mean(axis=0, dtype=np.float32)
        groups[group].append((unit, label, float(real), float(fake)))
    return groups


def macro_ap(probabilities):
    """Return the mean of class-wise AP from labeled two-column probabilities."""
    _, labels, real, fake = zip(*probabilities)
    labels = np.asarray(labels)
    if len(np.unique(labels)) != 2:
        raise ValueError("Both classes are required for model selection")
    return (average_precision_score(labels, fake) + average_precision_score(1 - labels, real)) / 2


def binary_metrics(labels, scores):
    """Return AUC, fake AP, interpolated EER and ROC TPR at 5% FPR in percent."""
    if len(np.unique(labels)) != 2:
        raise ValueError("Each evaluation group must include real and fake units")
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    gap = fpr + tpr - 1.0
    right = int(np.flatnonzero(gap >= 0)[0])
    eer = fpr[right]
    if gap[right] != 0 and right > 0:
        fraction = -gap[right - 1] / (gap[right] - gap[right - 1])
        eer = fpr[right - 1] + fraction * (fpr[right] - fpr[right - 1])
    return {
        "AUC": 100 * float(roc_auc_score(labels, scores)),
        "AP": 100 * float(average_precision_score(labels, scores)),
        "EER": 100 * float(eer),
        "TPR_at_5FPR": 100 * float(np.interp(0.05, fpr, tpr)),
    }


def summarize(groups):
    """Compute per-group metrics and unweighted group averages."""
    per_group = {}
    for name, values in groups.items():
        _, labels, _, fake_scores = zip(*values)
        per_group[name] = binary_metrics(labels, fake_scores)
    metrics = dict(per_group)
    ff = [f"FFPP_test_{mechanism}" for mechanism in MANIPULATIONS]
    generators = ("StyleGAN2", "StyleGAN3", "StyleGANXL", "sd2.1", "PixArt", "DiT", "SiT")
    images = [f"{generator}_{domain}" for generator in generators for domain in ("FF", "CDF")]
    difficult = [name for name in images if name.startswith(("DiT_", "SiT_"))]
    for name, keys in (
        ("FFPP_4_equal", ff),
        ("FF_domain", [name for name in images if name.endswith("_FF")]),
        ("CDF_domain", [name for name in images if name.endswith("_CDF")]),
        ("GAN6", [name for name in images if name.startswith("StyleGAN")]),
        ("Diffusion8", [name for name in images if not name.startswith("StyleGAN")]),
        ("generation14", images),
        ("DiT_SiT4", difficult),
        ("three_task", ["FFPP_4_equal", "CDFv2_core", "generation14"]),
    ):
        if all(key in metrics for key in keys):
            metrics[name] = {
                metric: float(np.mean([metrics[key][metric] for key in keys]))
                for metric in metrics[keys[0]]
            }
    return metrics
