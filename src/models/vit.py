"""
src/models/vit.py

Vision Transformer backbones in tf-keras (legacy Keras 2) for the phase 2 models, built so that the
whole existing pipeline (03, 04, 14, 15, 22, 24, 26: everything that goes through
``get_margin_free`` and ``load_checkpoint``) runs on them unchanged.

Presets
-------
- ``vit_s_convstem``  ViT-S + ConvStem, adversarially trained on ImageNet (l_inf, eps = 4/255) by
                      Singh, Croce & Hein, "Revisiting Adversarial Training for ImageNet", NeurIPS 2023;
                      RobustBench ``Singh2023Revisiting_ViT-S-ConvStem``. DeiT-S blocks (dim 384, 12
                      blocks, 6 heads, MLP 1536) whose 16 x 16 patch convolution is replaced by four
                      stride-2 3 x 3 convolutions (48, 96, 192, 384 channels, each followed by a
                      channel LayerNorm and GELU) and a 1 x 1 convolution to 384. The phase 2 model.
- ``vit_s_patch``     the same blocks with the ordinary patch stem (timm ``deit_small_patch16_224``,
                      standard ImageNet training): the clean counterpart, so robust vs clean differs
                      in the weights (and the stem) only.
- ``vit_tiny_test``   2 blocks of width 32 with a ConvStem: random weights, CPU tests only.

Model contract (unchanged)
--------------------------
Input float32 (N, 256, 256, 3) in [0, 1]. ImageNet normalisation ((x - mean) / std, as RobustBench's
wrapper does) is the first layer inside the model, so attacks, budgets and defences stay in [0, 1]
pixel space. At 256 x 256 both stems give a 16 x 16 token grid (the networks were trained at 224, i.e.
14 x 14): the position embeddings are resized bicubically when the weights are loaded.

Layer names the rest of the code relies on
------------------------------------------
- ``vit_token_grid``  the patch tokens ENTERING the last block, reshaped to (N, 16, 16, dim): the CAM
                      target (``find_feature_layer`` returns it; the usual ViT Grad-CAM layer, the input
                      of the last block's norm1). It lies on the path to the output of both heads.
- ``vit_final_grid``  the patch tokens after the final LayerNorm, (N, 16, 16, dim): what ``vit_attn``'s
                      attention pool reads.
- ``vit_cls``         the class token after the final LayerNorm, (N, dim): input of ``vit_cls``'s head.
- ``vit_block_<i>``   transformer block i (0-based); ``freeze_blocks`` freezes the stem, the embeddings
                      and blocks 0 .. freeze_blocks - 1.

Weights
-------
Weights come from a torch ``state_dict`` saved as .npz by ``scripts/28_convert_vit_weights.py``
(timm key names: ``patch_embed.proj.stem.<i>.*`` or ``patch_embed.proj.*``, ``cls_token``,
``pos_embed``, ``blocks.<i>.*``, ``norm.*``, ``head.*``). :func:`load_vit_weights` checks that every
variable of the backbone is set and every key of the file is used (``head.*`` only by the ImageNet
classifier of the parity check). Never commit weight files.

Pitfalls
--------
- torch pads a stride-2 3 x 3 convolution with one pixel on every side; Keras ``padding="same"``
  pads only the bottom / right for even inputs. The stem therefore uses ZeroPadding2D(1) + "valid".
- GELU is the exact (erf) GELU and LayerNorm eps is 1e-6, as in timm and the ConvStem.
- The robust weights are robust at 224 x 224 for ImageNet classes. Robustness of the fine-tuned
  recognition model at 256 x 256 must be measured (24, 14), never assumed.
"""

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf

TOKEN_GRID_LAYER = "vit_token_grid"     # CAM target: patch tokens entering the last block, (N, 16, 16, dim)
FINAL_GRID_LAYER = "vit_final_grid"     # patch tokens after the final LayerNorm: what vit_attn pools
CLS_LAYER = "vit_cls"
VIT_ARCHS = ("vit_cls", "vit_attn")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LN_EPS = 1e-6

VIT_PRESETS = {
    "vit_s_convstem": {"dim": 384, "depth": 12, "heads": 6, "mlp_hidden": 1536, "stem": "conv", "stem_width": 48,
                       "patch": 16, "pretrain_grid": 14},
    "vit_s_patch": {"dim": 384, "depth": 12, "heads": 6, "mlp_hidden": 1536, "stem": "patch", "stem_width": None,
                    "patch": 16, "pretrain_grid": 14},
    "vit_tiny_test": {"dim": 32, "depth": 2, "heads": 2, "mlp_hidden": 64, "stem": "conv", "stem_width": 4,
                      "patch": 16, "pretrain_grid": 14},
}
VIT_DEFAULTS = {"preset": "vit_s_convstem", "weights": None, "freeze_blocks": 9, "allow_random_init": False}


def vit_settings(cfg):
    """The ``vit`` section of *cfg* with defaults filled in, plus the preset's architecture."""
    settings = dict(VIT_DEFAULTS)
    settings.update(cfg.get("vit") or {})
    if settings["preset"] not in VIT_PRESETS:
        raise ValueError(f"unknown vit preset {settings['preset']!r}; choose from {sorted(VIT_PRESETS)}")
    arch = VIT_PRESETS[settings["preset"]]
    if not 0 <= int(settings["freeze_blocks"]) <= arch["depth"]:
        raise ValueError(f"freeze_blocks must be in 0..{arch['depth']}, got {settings['freeze_blocks']}")
    return settings, arch


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

@tf.keras.utils.register_keras_serializable(package="vit")
class ImageNormalize(tf.keras.layers.Layer):
    """(x - mean) / std per channel; x in [0, 1]."""

    def __init__(self, mean=IMAGENET_MEAN, std=IMAGENET_STD, **kwargs):
        super().__init__(**kwargs)
        self.mean, self.std = [float(m) for m in mean], [float(s) for s in std]

    def call(self, x):
        return (x - tf.constant(self.mean, x.dtype)) / tf.constant(self.std, x.dtype)

    def get_config(self):
        return {**super().get_config(), "mean": self.mean, "std": self.std}


@tf.keras.utils.register_keras_serializable(package="vit")
class ClassTokenPosEmbed(tf.keras.layers.Layer):
    """Prepend the class token to (N, T, D) tokens and add the position embeddings (1, 1 + T, D)."""

    def build(self, input_shape):
        n_tokens, dim = int(input_shape[1]), int(input_shape[2])
        self.cls_token = self.add_weight(name="cls_token", shape=(1, 1, dim),
                                         initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02))
        self.pos_embed = self.add_weight(name="pos_embed", shape=(1, 1 + n_tokens, dim),
                                         initializer=tf.keras.initializers.TruncatedNormal(stddev=0.02))
        super().build(input_shape)

    def call(self, x):
        cls = tf.repeat(tf.cast(self.cls_token, x.dtype), tf.shape(x)[0], axis=0)
        return tf.concat([cls, x], axis=1) + tf.cast(self.pos_embed, x.dtype)


@tf.keras.utils.register_keras_serializable(package="vit")
class TransformerBlock(tf.keras.layers.Layer):
    """Pre-norm ViT block as in timm: x + Attn(LN(x)), then x + MLP(LN(x)); exact GELU, fused qkv.

    ``return_attention=True`` in ``call`` also returns the attention weights (N, heads, T, T) for
    attention rollout and the explanation code of phase 2.
    """

    def __init__(self, dim, heads, mlp_hidden, eps=LN_EPS, **kwargs):
        super().__init__(**kwargs)
        if dim % heads:
            raise ValueError(f"dim {dim} is not divisible by heads {heads}")
        self.dim, self.heads, self.mlp_hidden, self.eps = int(dim), int(heads), int(mlp_hidden), float(eps)
        self.head_dim = self.dim // self.heads
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=self.eps, name="norm1")
        self.qkv = tf.keras.layers.Dense(3 * self.dim, name="qkv")
        self.proj = tf.keras.layers.Dense(self.dim, name="proj")
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=self.eps, name="norm2")
        self.fc1 = tf.keras.layers.Dense(self.mlp_hidden, name="fc1")
        self.fc2 = tf.keras.layers.Dense(self.dim, name="fc2")

    def build(self, input_shape):
        tokens = tf.TensorShape(input_shape)
        for layer, shape in ((self.norm1, tokens), (self.qkv, tokens), (self.proj, tokens), (self.norm2, tokens),
                             (self.fc1, tokens), (self.fc2, tokens[:-1].concatenate([self.mlp_hidden]))):
            layer.build(shape)
        super().build(input_shape)

    def attention(self, x):
        """(output (N, T, D), weights (N, heads, T, T)) of the attention branch on normalised tokens."""
        n, t = tf.shape(x)[0], tf.shape(x)[1]
        qkv = tf.reshape(self.qkv(x), (n, t, 3, self.heads, self.head_dim))
        qkv = tf.transpose(qkv, (2, 0, 3, 1, 4))                    # 3, N, heads, T, head_dim
        q, k, v = qkv[0], qkv[1], qkv[2]
        weights = tf.nn.softmax(tf.matmul(q, k, transpose_b=True) * (self.head_dim ** -0.5), axis=-1)
        out = tf.reshape(tf.transpose(tf.matmul(weights, v), (0, 2, 1, 3)), (n, t, self.dim))
        return self.proj(out), weights

    def call(self, x, return_attention=False):
        attn_out, weights = self.attention(self.norm1(x))
        x = x + attn_out
        x = x + self.fc2(tf.nn.gelu(self.fc1(self.norm2(x)), approximate=False))
        return (x, weights) if return_attention else x

    def get_config(self):
        return {**super().get_config(), "dim": self.dim, "heads": self.heads, "mlp_hidden": self.mlp_hidden,
                "eps": self.eps}


@tf.keras.utils.register_keras_serializable(package="vit")
class TokenSplit(tf.keras.layers.Layer):
    """(N, 1 + T, D) -> class token (N, D) if ``which == "cls"``, else the patch tokens (N, T, D)."""

    def __init__(self, which="cls", **kwargs):
        super().__init__(**kwargs)
        if which not in ("cls", "patches"):
            raise ValueError(f"which must be 'cls' or 'patches', got {which!r}")
        self.which = which

    def call(self, x):
        return x[:, 0] if self.which == "cls" else x[:, 1:]

    def get_config(self):
        return {**super().get_config(), "which": self.which}


@tf.keras.utils.register_keras_serializable(package="vit")
class TokenJoin(tf.keras.layers.Layer):
    """[class token (N, D), token grid (N, H, W, D)] -> tokens (N, 1 + H*W, D): the inverse of the split."""

    def call(self, inputs):
        cls, grid = inputs
        n, dim = tf.shape(grid)[0], grid.shape[-1]
        return tf.concat([cls[:, None], tf.reshape(grid, (n, -1, dim))], axis=1)


VIT_CUSTOM_OBJECTS = {"ImageNormalize": ImageNormalize, "ClassTokenPosEmbed": ClassTokenPosEmbed,
                      "TransformerBlock": TransformerBlock, "TokenSplit": TokenSplit, "TokenJoin": TokenJoin}


# ---------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------

def _stem(x, arch):
    """Tokens (N, H/16, W/16, dim) from normalised pixels; layer names match the weight loader."""
    dim = arch["dim"]
    if arch["stem"] == "patch":
        return tf.keras.layers.Conv2D(dim, arch["patch"], strides=arch["patch"], padding="valid",
                                      name="vit_patch_proj")(x)
    width = arch["stem_width"]
    for i, channels in enumerate((width, 2 * width, 4 * width, 8 * width)):
        x = tf.keras.layers.ZeroPadding2D(1, name=f"vit_stem_pad{i}")(x)       # torch: padding=1 on every side
        x = tf.keras.layers.Conv2D(channels, 3, strides=2, padding="valid", name=f"vit_stem_conv{i}")(x)
        x = tf.keras.layers.LayerNormalization(epsilon=LN_EPS, name=f"vit_stem_ln{i}")(x)
        x = tf.keras.layers.Activation("gelu", name=f"vit_stem_act{i}")(x)
    return tf.keras.layers.Conv2D(dim, 1, name="vit_stem_proj")(x)


def vit_backbone(cfg, image=None):
    """(image input, class token (N, dim), final token grid (N, g, g, dim)) of the ViT in ``cfg["vit"]``.

    Frozen: the stem, the embeddings and the first ``freeze_blocks`` blocks. Weights are NOT loaded
    here (see :func:`load_vit_weights`; ``build_anatomy_model`` loads them after building the model).
    """
    settings, arch = vit_settings(cfg)
    shape = tuple(cfg["model"]["input_shape"])
    if shape[0] % arch["patch"] or shape[1] % arch["patch"]:
        raise ValueError(f"input {shape[:2]} is not a multiple of the patch size {arch['patch']}")
    grid = (shape[0] // arch["patch"], shape[1] // arch["patch"])
    image = tf.keras.Input(shape, name="image") if image is None else image
    x = ImageNormalize(name="vit_normalize")(image)
    x = _stem(x, arch)
    x = tf.keras.layers.Reshape((grid[0] * grid[1], arch["dim"]), name="vit_tokens")(x)
    x = ClassTokenPosEmbed(name="vit_embed")(x)
    blocks = [TransformerBlock(arch["dim"], arch["heads"], arch["mlp_hidden"], name=f"vit_block_{i}")
              for i in range(arch["depth"])]
    for block in blocks[:-1]:
        x = block(x)
    # the CAM target: patch tokens entering the last block (what the class token attends to last), as a grid;
    # split and rejoined (an identity) so that it lies on the path to the output of BOTH heads
    cls_mid = TokenSplit("cls", name="vit_cls_mid")(x)
    patches = TokenSplit("patches", name="vit_patch_tokens_mid")(x)
    token_grid = tf.keras.layers.Reshape(grid + (arch["dim"],), name=TOKEN_GRID_LAYER)(patches)
    x = TokenJoin(name="vit_rejoin")([cls_mid, token_grid])
    x = blocks[-1](x)
    x = tf.keras.layers.LayerNormalization(epsilon=LN_EPS, name="vit_norm")(x)
    cls = TokenSplit("cls", name=CLS_LAYER)(x)
    final = TokenSplit("patches", name="vit_patch_tokens")(x)
    final_grid = tf.keras.layers.Reshape(grid + (arch["dim"],), name=FINAL_GRID_LAYER)(final)
    return image, cls, final_grid


def freeze(model, freeze_blocks):
    """Freeze the stem, the embeddings and blocks 0 .. freeze_blocks - 1 of a ViT model (in place)."""
    for layer in model.layers:
        name = layer.name
        if name.startswith(("vit_stem_", "vit_patch_proj", "vit_normalize")) or name == "vit_embed":
            layer.trainable = False
        elif name.startswith("vit_block_"):
            layer.trainable = int(name[len("vit_block_"):]) >= int(freeze_blocks)
    return model


def is_vit(model):
    return any(layer.name == TOKEN_GRID_LAYER for layer in model.layers)


def build_vit_classifier(preset, n_classes=1000, image_size=224):
    """ImageNet classifier (no ArcFace) of *preset* at *image_size*: the model of the parity check in 28."""
    cfg = {"model": {"input_shape": [image_size, image_size, 3]}, "vit": {"preset": preset, "freeze_blocks": 0}}
    image, cls, _ = vit_backbone(cfg)
    logits = tf.keras.layers.Dense(n_classes, name="vit_head")(cls)
    return tf.keras.Model(image, logits, name=f"vit_classifier_{preset}")


# ---------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------

def _conv(w):
    """torch conv weight (out, in, kh, kw) -> keras (kh, kw, in, out)."""
    return np.transpose(np.asarray(w), (2, 3, 1, 0))


def _dense(w):
    """torch linear weight (out, in) -> keras kernel (in, out)."""
    return np.asarray(w).T


def resize_pos_embed(pos, grid):
    """(1, 1 + g0*g0, D) position embeddings -> (1, 1 + g[0]*g[1], D), bicubic on the patch part.

    timm uses torch's bicubic; TF's bicubic kernel differs slightly, so a resized model is close to,
    not identical with, timm at the new size (the parity check runs at the pretraining size).
    """
    pos = np.asarray(pos, np.float32)
    n = pos.shape[1] - 1
    g0 = int(round(np.sqrt(n)))
    if g0 * g0 != n:
        raise ValueError(f"position embeddings of {n} patches are not a square grid")
    if (g0, g0) == tuple(grid):
        return pos
    patch = pos[0, 1:].reshape(1, g0, g0, -1)
    patch = tf.image.resize(patch, grid, method="bicubic").numpy().reshape(1, grid[0] * grid[1], -1)
    return np.concatenate([pos[:, :1], patch], axis=1).astype(np.float32)


def _assignments(model, state):
    """[(variable owner, list of numpy arrays)] for every ViT layer of *model*, from timm keys."""
    out = []

    def get(key):
        if key not in state:
            raise KeyError(f"weights file has no {key!r}")
        used.add(key)
        return np.asarray(state[key], np.float32)

    used = set()
    names = {layer.name: layer for layer in model.layers}
    if "vit_patch_proj" in names:
        out.append((names["vit_patch_proj"], [_conv(get("patch_embed.proj.weight")), get("patch_embed.proj.bias")]))
    else:
        for i in range(4):                     # ConvStem: Conv(0, 3, 6, 9), LayerNorm(1, 4, 7, 10), 1x1 Conv(12)
            out.append((names[f"vit_stem_conv{i}"], [_conv(get(f"patch_embed.proj.stem.{3 * i}.weight")),
                                                     get(f"patch_embed.proj.stem.{3 * i}.bias")]))
            out.append((names[f"vit_stem_ln{i}"], [get(f"patch_embed.proj.stem.{3 * i + 1}.weight"),
                                                   get(f"patch_embed.proj.stem.{3 * i + 1}.bias")]))
        out.append((names["vit_stem_proj"], [_conv(get("patch_embed.proj.stem.12.weight")),
                                             get("patch_embed.proj.stem.12.bias")]))
    embed = names["vit_embed"]
    grid = names["vit_tokens"].input.shape[1:3]          # stem output (N, g, g, dim)
    out.append((embed, [get("cls_token"), resize_pos_embed(get("pos_embed"), tuple(int(g) for g in grid))]))
    i = 0
    while f"vit_block_{i}" in names:
        b, p = names[f"vit_block_{i}"], f"blocks.{i}."
        arrays = []
        for sub in (b.norm1, b.qkv, b.proj, b.norm2, b.fc1, b.fc2):
            key = p + {"norm1": "norm1", "qkv": "attn.qkv", "proj": "attn.proj", "norm2": "norm2",
                       "fc1": "mlp.fc1", "fc2": "mlp.fc2"}[sub.name]
            w = get(key + ".weight")
            arrays.append((sub, [_dense(w) if isinstance(sub, tf.keras.layers.Dense) else w, get(key + ".bias")]))
        out.extend(arrays)
        i += 1
    out.append((names["vit_norm"], [get("norm.weight"), get("norm.bias")]))
    if "vit_head" in names:
        out.append((names["vit_head"], [_dense(get("head.weight")), get("head.bias")]))
    return out, used


def load_vit_weights(model, path_or_state, strict=True):
    """Set every ViT variable of *model* from a timm-style state (dict or .npz path); returns a report.

    Checks every shape; with *strict*, stops if a key of the file other than ``head.*`` (used only by
    :func:`build_vit_classifier`) was not used. The ArcFace head and the recognition head stay as built.
    """
    if isinstance(path_or_state, (str, os.PathLike)):
        with np.load(path_or_state, allow_pickle=False) as z:
            state = {k: z[k] for k in z.files}
    else:
        state = dict(path_or_state)
    assignments, used = _assignments(model, state)
    n_values = 0
    for owner, arrays in assignments:
        current = owner.get_weights()
        if len(current) != len(arrays):
            raise ValueError(f"{owner.name}: {len(current)} variables, {len(arrays)} arrays")
        for c, a in zip(current, arrays):
            if tuple(c.shape) != tuple(a.shape):
                raise ValueError(f"{owner.name}: shape {tuple(a.shape)} in the file, {tuple(c.shape)} in the model")
        owner.set_weights(arrays)
        n_values += sum(int(a.size) for a in arrays)
    ignored = sorted(k for k in state if k not in used and not k.startswith("head."))
    if strict and ignored:
        raise ValueError(f"keys of the weights file not used: {ignored[:10]}{' ...' if len(ignored) > 10 else ''}")
    return {"layers_set": len(assignments), "values_set": n_values, "keys_used": len(used),
            "keys_ignored": ignored, "keys_in_file": len(state)}


def file_sha256(path, chunk=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Attention (for rollout and the phase 2 explanations)
# ---------------------------------------------------------------------------

def attention_weights(model, images, batch_size=16):
    """Attention weights of every block, (N, depth, heads, T, T) float32, T = 1 + number of patches.

    Recomputes the forward pass block by block (same weights), so it works on any saved ViT model.
    """
    names = {layer.name: layer for layer in model.layers}
    pre = tf.keras.Model(model.inputs[0], names["vit_embed"].output)
    blocks = []
    i = 0
    while f"vit_block_{i}" in names:
        blocks.append(names[f"vit_block_{i}"])
        i += 1
    x_all = np.asarray(images, np.float32)
    if x_all.ndim == 3:
        x_all = x_all[None]
    out = []
    for s in range(0, len(x_all), batch_size):
        x = pre(x_all[s:s + batch_size], training=False)
        maps = []
        for block in blocks:
            x, w = block(x, return_attention=True)
            maps.append(w)
        out.append(tf.stack(maps, axis=1).numpy())
    return np.concatenate(out).astype(np.float32)


def attention_rollout(weights, discard_ratio=0.0):
    """Attention rollout (Abnar & Zuidema 2020): class-token row of prod_l (0.5 I + 0.5 A_l), heads averaged.

    *weights* (N, depth, heads, T, T) from :func:`attention_weights`; returns (N, T - 1) over the
    patches (reshape to the token grid), each row summing to 1. A plausibility baseline, not a
    faithful attribution (it ignores the values and the MLPs): compare it with ASA, do not trust it.
    """
    a = np.asarray(weights, np.float64).mean(axis=2)                  # N, depth, T, T
    n, depth, t, _ = a.shape
    eye = np.eye(t)
    result = np.repeat(eye[None], n, axis=0)
    for layer in range(depth):
        al = a[:, layer]
        if discard_ratio > 0:
            flat = al.reshape(n, -1)
            k = int(flat.shape[1] * discard_ratio)
            if k:
                idx = np.argpartition(flat, k, axis=1)[:, :k]
                np.put_along_axis(flat, idx, 0.0, axis=1)
                al = flat.reshape(n, t, t)
        al = 0.5 * eye + 0.5 * al
        al = al / al.sum(axis=-1, keepdims=True)
        result = al @ result
    cls_row = result[:, 0, 1:]
    return (cls_row / cls_row.sum(axis=1, keepdims=True)).astype(np.float32)
