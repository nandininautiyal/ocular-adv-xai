"""
src/models/swin.py

Phase 2, third robust / normal pair: a Swin Transformer (Liu et al., ICCV 2021) in tf.keras that matches timm's
``SwinTransformer`` (timm >= 0.9 layout: the patch merging sits at the START of stages 2-4) layer for layer, so
RobustBench / timm weights load exactly (scripts/28_convert_vit_weights.py exports them; the parity step checks
the logits against the torch model).

Why: robust or normal x CNN (ResNet-50) or plain ViT (ViT-S) leaves out the windowed, hierarchical transformer,
the architecture the ARES benchmark found best for adversarial training. The pair:
  robust  RobustBench Liu2023Comprehensive_Swin-B (ARES: adversarially trained on ImageNet, l_inf 4/255;
          Liu et al., "A Comprehensive Study on Robustness of Image Classification Models", 2023)
  normal  timm swin_base_patch4_window7_224 (same architecture, standard ImageNet weights)
Robust Swin weights exist only in base and large sizes; base (88 M parameters) is used.

Geometry: inputs in [0, 1], 256 x 256 as every model here. The model resizes them to the pretraining resolution
224 x 224 (bilinear, ``swin_resize``, a linear and differentiable step: attack budgets and part masks stay on the
256 x 256 image), normalises with ImageNet's mean and std, and runs the pretrained geometry unchanged: 4 x 4
patches -> 56 x 56 -> 28 x 28 -> 14 x 14 -> 7 x 7, windows of 7 x 7, shifted windows (shift 3) in every second
block where the stage is larger than one window (timm: no shift in the 7 x 7 last stage). The last stage after
the final LayerNorm, (N, 7, 7, 1024) for Swin-B, is the feature grid ``swin_features`` (CAMs, Shapley Flow).

``swin_gap`` head (src/models/anatomy_model.py): global average pool -> Dense(dense_units, ReLU) -> Dropout ->
ArcFace, as ``rn_gap``. ``freeze_stages`` (default 3) freezes the patch embedding and stages 1-3: stage 4, the
final LayerNorm and the head train, as the ResNet trains its last stage.

DeepLIFT (src/xai/deeplift.py): every ``SwinBlock`` runs its own forward pass with the GELU under the Rescale
rule; LayerNorm, softmax attention and the bilinear resize keep their gradient (LayerNorm and softmax: an
approximation, as for the ViTs; the resize is linear, exact).
"""
import math
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf

from src.models.vit import ImageNormalize

FEATURE_LAYER = "swin_features"
SWIN_ARCHS = ("swin_gap",)
LN_EPS = 1e-5
SWIN_PRESETS = {
    "swin_b": {"embed": 128, "depths": (2, 2, 18, 2), "heads": (4, 8, 16, 32), "window": 7, "patch": 4,
               "mlp_ratio": 4.0, "image_size": 224},
    "swin_tiny_test": {"embed": 32, "depths": (2, 2, 2, 2), "heads": (1, 2, 4, 8), "window": 7, "patch": 4,
                       "mlp_ratio": 4.0, "image_size": 224},
}
SWIN_DEFAULTS = {"preset": "swin_b", "weights": None, "freeze_stages": 3, "allow_random_init": False}


def swin_settings(cfg):
    """The ``swin`` section of *cfg* with defaults filled in, plus the preset."""
    settings = dict(SWIN_DEFAULTS)
    settings.update(cfg.get("swin") or {})
    if settings["preset"] not in SWIN_PRESETS:
        raise ValueError(f"unknown swin preset {settings['preset']!r}; choose from {sorted(SWIN_PRESETS)}")
    if not 0 <= int(settings["freeze_stages"]) <= 4:
        raise ValueError(f"freeze_stages must be in 0..4, got {settings['freeze_stages']}")
    return settings, SWIN_PRESETS[settings["preset"]]


def relative_position_index(window):
    """(window^2, window^2) index into the (2 window - 1)^2 bias table (timm / the paper)."""
    coords = np.stack(np.meshgrid(np.arange(window), np.arange(window), indexing="ij")).reshape(2, -1)
    rel = (coords[:, :, None] - coords[:, None, :]).transpose(1, 2, 0) + (window - 1)
    return (rel[..., 0] * (2 * window - 1) + rel[..., 1]).astype(np.int32)


def shift_mask(h, w, window, shift):
    """(nW, window^2, window^2) additive mask of the shifted windows (0 within a region, -100 across; timm)."""
    img = np.zeros((h, w), np.int32)
    cnt = 0
    for hs in (slice(0, -window), slice(-window, -shift), slice(-shift, None)):
        for ws in (slice(0, -window), slice(-window, -shift), slice(-shift, None)):
            img[hs, ws] = cnt
            cnt += 1
    win = img.reshape(h // window, window, w // window, window).transpose(0, 2, 1, 3).reshape(-1, window * window)
    diff = win[:, None, :] - win[:, :, None]
    return np.where(diff != 0, -100.0, 0.0).astype(np.float32)


@tf.keras.utils.register_keras_serializable(package="swin")
class SwinBlock(tf.keras.layers.Layer):
    """One Swin block on (N, H, W, C): x + attn(norm1(x)) with (shifted) window attention, then x + mlp(norm2(x)).
    ``forward(x, gelu)`` is the computation with a replaceable GELU (DeepLIFT's Rescale rule)."""

    def __init__(self, dim, heads, window, shift, mlp_ratio=4.0, **kwargs):
        super().__init__(**kwargs)
        self.dim, self.heads, self.window, self.shift = int(dim), int(heads), int(window), int(shift)
        self.mlp_ratio = float(mlp_ratio)
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=LN_EPS, name="norm1")
        self.qkv = tf.keras.layers.Dense(3 * self.dim, name="qkv")
        self.proj = tf.keras.layers.Dense(self.dim, name="proj")
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=LN_EPS, name="norm2")
        self.fc1 = tf.keras.layers.Dense(int(self.dim * self.mlp_ratio), name="fc1")
        self.fc2 = tf.keras.layers.Dense(self.dim, name="fc2")

    def build(self, input_shape):
        h, w, c = (int(d) for d in input_shape[1:])
        if h % self.window or w % self.window:
            raise ValueError(f"{self.name}: {h} x {w} is not a multiple of the window {self.window}")
        if c != self.dim:
            raise ValueError(f"{self.name}: {c} channels, dim {self.dim}")
        self.hw = (h, w)
        self.bias_table = self.add_weight(name="relative_position_bias_table",
                                          shape=((2 * self.window - 1) ** 2, self.heads),
                                          initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02))
        self._index = tf.constant(relative_position_index(self.window))
        self._mask = tf.constant(shift_mask(h, w, self.window, self.shift)) if self.shift else None
        n = self.window * self.window
        self.norm1.build((None, h, w, c))
        self.qkv.build((None, n, c))
        self.proj.build((None, n, c))
        self.norm2.build((None, h, w, c))
        self.fc1.build((None, h, w, c))
        self.fc2.build((None, h, w, int(self.dim * self.mlp_ratio)))
        super().build(input_shape)

    def attention(self, x):
        """(Shifted) window multi-head self-attention on normalised (N, H, W, C) features."""
        h, w = self.hw
        ws, c, nh = self.window, self.dim, self.heads
        hd = c // nh
        if self.shift:
            x = tf.roll(x, shift=(-self.shift, -self.shift), axis=(1, 2))
        n_win = (h // ws) * (w // ws)
        t = tf.reshape(x, (-1, h // ws, ws, w // ws, ws, c))
        t = tf.reshape(tf.transpose(t, (0, 1, 3, 2, 4, 5)), (-1, ws * ws, c))            # (N nW, ws^2, C)
        qkv = tf.transpose(tf.reshape(self.qkv(t), (-1, ws * ws, 3, nh, hd)), (2, 0, 3, 1, 4))
        q, k, v = qkv[0] * (hd ** -0.5), qkv[1], qkv[2]
        attn = tf.matmul(q, k, transpose_b=True)                                          # (N nW, nh, n, n)
        bias = tf.transpose(tf.gather(self.bias_table, self._index), (2, 0, 1))           # (nh, n, n)
        attn = attn + bias[None]
        if self._mask is not None:
            attn = tf.reshape(attn, (-1, n_win, nh, ws * ws, ws * ws)) + self._mask[None, :, None]
            attn = tf.reshape(attn, (-1, nh, ws * ws, ws * ws))
        attn = tf.nn.softmax(attn, axis=-1)
        out = tf.reshape(tf.transpose(tf.matmul(attn, v), (0, 2, 1, 3)), (-1, ws * ws, c))
        out = self.proj(out)
        out = tf.reshape(out, (-1, h // ws, w // ws, ws, ws, c))
        out = tf.reshape(tf.transpose(out, (0, 1, 3, 2, 4, 5)), (-1, h, w, c))
        if self.shift:
            out = tf.roll(out, shift=(self.shift, self.shift), axis=(1, 2))
        return out

    def forward(self, x, gelu):
        x = x + self.attention(self.norm1(x))
        return x + self.fc2(gelu(self.fc1(self.norm2(x))))

    def call(self, x):
        return self.forward(x, lambda z: tf.nn.gelu(z, approximate=False))

    def get_config(self):
        return {**super().get_config(), "dim": self.dim, "heads": self.heads, "window": self.window,
                "shift": self.shift, "mlp_ratio": self.mlp_ratio}


@tf.keras.utils.register_keras_serializable(package="swin")
class SwinPatchMerging(tf.keras.layers.Layer):
    """(N, H, W, C) -> (N, H/2, W/2, 2C): the 2 x 2 neighbours concatenated in timm's order
    [(0,0), (1,0), (0,1), (1,1)], LayerNorm over 4C, a linear map without bias to 2C."""

    def __init__(self, dim, **kwargs):
        super().__init__(**kwargs)
        self.dim = int(dim)
        self.norm = tf.keras.layers.LayerNormalization(epsilon=LN_EPS, name="norm")
        self.reduction = tf.keras.layers.Dense(2 * self.dim, use_bias=False, name="reduction")

    def build(self, input_shape):
        h, w, c = (int(d) for d in input_shape[1:])
        if h % 2 or w % 2:
            raise ValueError(f"{self.name}: {h} x {w} is not even")
        self.norm.build((None, h // 2, w // 2, 4 * c))
        self.reduction.build((None, h // 2, w // 2, 4 * c))
        super().build(input_shape)

    def call(self, x):
        _, h, w, c = x.shape
        t = tf.reshape(x, (-1, h // 2, 2, w // 2, 2, c))
        t = tf.reshape(tf.transpose(t, (0, 1, 3, 4, 2, 5)), (-1, h // 2, w // 2, 4 * c))
        return self.reduction(self.norm(t))

    def get_config(self):
        return {**super().get_config(), "dim": self.dim}


@tf.keras.utils.register_keras_serializable(package="swin")
class SwinResize(tf.keras.layers.Layer):
    """Bilinear resize to the pretraining resolution (identity when the input already has it)."""

    def __init__(self, size, **kwargs):
        super().__init__(**kwargs)
        self.size = int(size)

    def call(self, x):
        if x.shape[1] == self.size and x.shape[2] == self.size:
            return x
        return tf.image.resize(x, (self.size, self.size), method="bilinear")

    def get_config(self):
        return {**super().get_config(), "size": self.size}


SWIN_CUSTOM_OBJECTS = {"SwinBlock": SwinBlock, "SwinPatchMerging": SwinPatchMerging, "SwinResize": SwinResize}


def _stage_shift(resolution, window):
    """timm: a stage no larger than one window uses that size and no shift."""
    return 0 if resolution <= window else window // 2


def swin_trunk(image, preset):
    """Swin of *preset* on [0, 1] images at the pretraining resolution after ``swin_resize``; returns the
    final feature grid (after the final LayerNorm), named FEATURE_LAYER."""
    a = SWIN_PRESETS[preset]
    x = SwinResize(a["image_size"], name="swin_resize")(image)
    x = ImageNormalize(name="swin_normalize")(x)
    x = tf.keras.layers.Conv2D(a["embed"], a["patch"], strides=a["patch"], name="swin_patch_embed")(x)
    x = tf.keras.layers.LayerNormalization(epsilon=LN_EPS, name="swin_patch_norm")(x)
    dim = a["embed"]
    res = a["image_size"] // a["patch"]
    for s, (depth, heads) in enumerate(zip(a["depths"], a["heads"]), start=1):
        if s > 1:
            x = SwinPatchMerging(dim, name=f"swin_stage{s}_merge")(x)
            dim, res = dim * 2, res // 2
        window = min(a["window"], res)
        shift = _stage_shift(res, a["window"])
        for b in range(depth):
            x = SwinBlock(dim, heads, window, shift if b % 2 else 0, a["mlp_ratio"], name=f"swin_stage{s}_{b}")(x)
    return tf.keras.layers.LayerNormalization(epsilon=LN_EPS, name=FEATURE_LAYER)(x)


def swin_backbone(cfg, image=None):
    """(image input, feature grid) of the preset in ``cfg["swin"]`` at ``cfg["model"]["input_shape"]``."""
    _, _ = swin_settings(cfg)
    preset = swin_settings(cfg)[0]["preset"]
    if image is None:
        image = tf.keras.Input(tuple(cfg["model"]["input_shape"]), name="image")
    return image, swin_trunk(image, preset)


def freeze(model, freeze_stages):
    """Freeze the patch embedding and stages 1 .. freeze_stages (the merge into a stage belongs to it)."""
    freeze_stages = int(freeze_stages)
    for layer in model.layers:
        name = layer.name
        if name in ("swin_patch_embed", "swin_patch_norm"):
            layer.trainable = freeze_stages == 0
        elif name.startswith("swin_stage"):
            layer.trainable = int(name[len("swin_stage")]) > freeze_stages
    return model


def is_swin(model):
    return any(layer.name == FEATURE_LAYER for layer in model.layers)


def build_swin_classifier(preset, n_classes=1000, image_size=224):
    """ImageNet classifier (no ArcFace) of *preset*: the model of the parity check in 28."""
    image = tf.keras.Input((image_size, image_size, 3), name="image")
    grid = swin_trunk(image, preset)
    x = tf.keras.layers.GlobalAveragePooling2D(name="swin_avgpool")(grid)
    logits = tf.keras.layers.Dense(n_classes, name="swin_head")(x)
    return tf.keras.Model(image, logits, name=f"swin_classifier_{preset}")


# ---------------------------------------------------------------------------
# Weights (timm key names)
# ---------------------------------------------------------------------------

def _assignments(model, state):
    out, used = [], set()

    def get(key):
        if key not in state:
            raise KeyError(f"weights file has no {key!r}")
        used.add(key)
        return np.asarray(state[key], np.float32)

    def dense(key, bias=True):
        w = [get(key + ".weight").T]
        return w + ([get(key + ".bias")] if bias else [])

    def ln(key):
        return [get(key + ".weight"), get(key + ".bias")]

    names = {layer.name: layer for layer in model.layers}
    out.append((names["swin_patch_embed"], [np.transpose(get("patch_embed.proj.weight"), (2, 3, 1, 0)),
                                            get("patch_embed.proj.bias")]))
    out.append((names["swin_patch_norm"], ln("patch_embed.norm")))
    s = 1
    while f"swin_stage{s}_0" in names:
        t = f"layers.{s - 1}"
        if f"swin_stage{s}_merge" in names:
            m = names[f"swin_stage{s}_merge"]
            out.append((m.norm, ln(f"{t}.downsample.norm")))
            out.append((m.reduction, dense(f"{t}.downsample.reduction", bias=False)))
        b = 0
        while f"swin_stage{s}_{b}" in names:
            blk, k = names[f"swin_stage{s}_{b}"], f"{t}.blocks.{b}"
            out.append((blk.norm1, ln(f"{k}.norm1")))
            out.append((blk.qkv, dense(f"{k}.attn.qkv")))
            out.append((blk.proj, dense(f"{k}.attn.proj")))
            out.append((blk.norm2, ln(f"{k}.norm2")))
            out.append((blk.fc1, dense(f"{k}.mlp.fc1")))
            out.append((blk.fc2, dense(f"{k}.mlp.fc2")))
            out.append((("bias_table", blk), [get(f"{k}.attn.relative_position_bias_table")]))
            b += 1
        s += 1
    out.append((names[FEATURE_LAYER], ln("norm")))
    if "swin_head" in names:
        key = "head.fc" if "head.fc.weight" in state else "head"
        out.append((names["swin_head"], dense(key)))
    return out, used


def load_swin_weights(model, path_or_state, strict=True):
    """Set every Swin variable of *model* from a timm-style state (dict or .npz path); returns a report.
    Checks every shape; with *strict*, stops if a key other than the classifier head and the buffers timm
    recomputes (relative_position_index, attn_mask) was not used."""
    if isinstance(path_or_state, (str, os.PathLike)):
        with np.load(path_or_state, allow_pickle=False) as z:
            state = {k: z[k] for k in z.files}
    else:
        state = dict(path_or_state)
    assignments, used = _assignments(model, state)
    n_values = 0
    for owner, arrays in assignments:
        if isinstance(owner, tuple):                       # a single weight of a SwinBlock
            _, blk = owner
            if tuple(blk.bias_table.shape) != arrays[0].shape:
                raise ValueError(f"{blk.name}: bias table {arrays[0].shape} in the file, "
                                 f"{tuple(blk.bias_table.shape)} in the model")
            blk.bias_table.assign(arrays[0])
            n_values += int(arrays[0].size)
            continue
        current = owner.get_weights()
        if len(current) != len(arrays):
            raise ValueError(f"{owner.name}: {len(current)} variables, {len(arrays)} arrays")
        for c, a in zip(current, arrays):
            if tuple(c.shape) != tuple(a.shape):
                raise ValueError(f"{owner.name}: shape {tuple(a.shape)} in the file, {tuple(c.shape)} in the model")
        owner.set_weights(arrays)
        n_values += sum(int(a.size) for a in arrays)
    ignored = sorted(k for k in state if k not in used and not k.startswith("head")
                     and not k.endswith(("relative_position_index", "attn_mask")))
    if strict and ignored:
        raise ValueError(f"keys of the weights file not used: {ignored[:10]}{' ...' if len(ignored) > 10 else ''}")
    return {"layers_set": len(assignments), "values_set": n_values, "keys_used": len(used),
            "keys_ignored": ignored, "keys_in_file": len(state)}


def swin_parameter_count(preset):
    """Backbone parameters of a preset (for the record)."""
    a = SWIN_PRESETS[preset]
    total, dim = a["patch"] ** 2 * 3 * a["embed"] + a["embed"] + 2 * a["embed"], a["embed"]
    for s, depth in enumerate(a["depths"], start=1):
        if s > 1:
            total += 4 * dim * 2 + 4 * dim * 2 * dim
            dim *= 2
        hidden = int(dim * a["mlp_ratio"])
        per = 4 * dim + 3 * dim * dim + 3 * dim + dim * dim + dim + dim * hidden + hidden + hidden * dim + dim
        total += depth * (per + (2 * a["window"] - 1) ** 2 * a["heads"][s - 1])
    return total + 2 * dim
