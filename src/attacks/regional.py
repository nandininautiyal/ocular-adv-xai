"""Region-restricted white-box attacks: the perturbation may only touch the pixels of a region (one anatomical part,
or a control region of the same size and shape somewhere else).

masked_pgd is src/attacks/whitebox.pgd with every step and the random start multiplied by the region mask and the
projection taken onto {x0 + m * d : |d| <= epsilon} (then [0, 1]); with a full mask it is pgd exactly.
shifted_region gives the control: the same mask moved (with wrap-around, so the area is identical) by a seeded
offset to a place where it overlaps the original by at most a given share.
"""
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf

from src.attacks.whitebox import _labels, _loss_gradient
from src.models.arcface_inference import as_batch, get_margin_free


def masked_pgd(image, model, epsilon, region, label=None, steps=20, step_size=None, random_start=True, seed=0,
               loss="margin"):
    """PGD whose perturbation is zero outside *region*.

    Parameters
    ----------
    image : ndarray (256, 256, 3) or (N, 256, 256, 3), float32 in [0, 1]
    model : dual-input [image, label] ArcFace model
    epsilon : float, L-inf budget inside the region
    region : ndarray (256, 256) or (N, 256, 256), bool or {0, 1}; one mask per image (or one for all)
    label, steps, step_size, random_start, seed, loss : as whitebox.pgd (step size 2.5 * epsilon / steps)

    Returns
    -------
    adv : ndarray like *image*; equal to *image* outside the region
    """
    x0, single = as_batch(image)
    region = np.asarray(region, np.float32)
    if region.ndim == 2:
        region = np.broadcast_to(region, (int(x0.shape[0]),) + region.shape)
    if region.shape != tuple(x0.shape[:3]):
        raise ValueError(f"region must be (H, W) or (N, H, W) matching the images {tuple(x0.shape[:3])}, "
                         f"got {region.shape}")
    m = tf.constant(region[..., None])
    net = get_margin_free(model)
    labels = _labels(net, x0, label)
    alpha = 2.5 * epsilon / steps if step_size is None else step_size

    def project(x):
        d = tf.clip_by_value(x - x0, -epsilon, epsilon) * m
        return tf.clip_by_value(x0 + d, 0.0, 1.0)

    x = tf.identity(x0)
    if random_start:
        noise = tf.random.stateless_uniform(tf.shape(x0), seed=[seed, 0], minval=-epsilon, maxval=epsilon)
        x = project(x0 + noise)
    for _ in range(steps):
        x = project(x + alpha * tf.sign(_loss_gradient(net, x, labels, loss)))
    out = np.clip(x.numpy(), 0.0, 1.0).astype(np.float32)
    out = np.where(region[..., None] > 0, out, x0.numpy())         # exactly the clean pixels outside
    return out[0] if single else out


def shifted_region(mask, seed, max_overlap=0.1, min_shift=48, max_shift=128, tries=200):
    """The control region of a part: *mask* moved by a seeded offset (wrap-around, so the area is the same) to a
    place where at most *max_overlap* of it lies on the original. Returns (shifted mask, (dy, dx), overlap);
    if no offset is found, the one with the least overlap."""
    mask = np.asarray(mask, bool)
    area = mask.sum()
    if area == 0:
        return mask.copy(), (0, 0), 0.0
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(tries):
        dy, dx = (int(v) * int(s) for v, s in zip(rng.integers(min_shift, max_shift + 1, 2),
                                                   rng.choice([-1, 1], 2)))
        moved = np.roll(mask, (dy, dx), axis=(0, 1))
        overlap = float((moved & mask).sum() / area)
        if best is None or overlap < best[2]:
            best = (moved, (dy, dx), overlap)
        if overlap <= max_overlap:
            break
    return best
