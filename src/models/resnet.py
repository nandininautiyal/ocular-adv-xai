"""
src/models/resnet.py

Phase 2 robust CNN: a ResNet-50 in tf.keras that matches torchvision's ``resnet50`` layer for layer (v1.5:
the stride of a down-sampling bottleneck sits on its 3 x 3 convolution), so that torchvision / RobustBench
weights load exactly (scripts/28_convert_vit_weights.py exports them; the parity step checks the logits).

Why: the robust ViT differs from the phase 1 Xception in two ways at once (architecture and adversarial
training). A robust ResNet-50 (RobustBench Salman2020Do_R50: adversarially trained on ImageNet, l_inf 4/255;
Salman et al., NeurIPS 2020) and its normally trained twin (torchvision IMAGENET1K_V1) complete the 2 x 2
design: robust or normal x CNN or ViT, each pair with one architecture.

Geometry: ImageNet normalisation inside the model (inputs in [0, 1], as every model here); at 256 x 256 the
last stage gives an 8 x 8 x 2048 grid, like Xception's block14, named ``rn_features`` (the CAM / Shapley Flow
feature layer). Padding is explicit (ZeroPadding2D + "valid"), as torch pads; the stem's max pool pads with
zeros where torch pads with -inf, which gives the same result after the ReLU (every window has a value >= 0).
ReLUs are ``Activation("relu")`` layers and BatchNorm runs in inference mode where frozen, so DeepLIFT's rules
(src/xai/deeplift.py) apply.

``rn_gap`` head (src/models/anatomy_model.py): global average pool -> Dense(dense_units, ReLU) -> Dropout ->
ArcFace, as the ``gap`` arch on Xception. ``freeze_stages`` (default 3) freezes the stem and layer1..3: the
last stage and the head train, as the ViTs train their last 3 of 12 blocks.
"""
import os

import numpy as np
import tensorflow as tf

from src.models.vit import ImageNormalize

FEATURE_LAYER = "rn_features"
RESNET_ARCHS = ("rn_gap",)
BN_EPS = 1e-5
RESNET_PRESETS = {
    "resnet50": {"blocks": (3, 4, 6, 3)},
    "resnet_tiny_test": {"blocks": (1, 1, 1, 1)},
}
RESNET_DEFAULTS = {"preset": "resnet50", "weights": None, "freeze_stages": 3, "allow_random_init": False}
WIDTHS = (64, 128, 256, 512)
EXPANSION = 4


def resnet_settings(cfg):
    """The ``resnet`` section of *cfg* with defaults filled in, plus the preset."""
    settings = dict(RESNET_DEFAULTS)
    settings.update(cfg.get("resnet") or {})
    if settings["preset"] not in RESNET_PRESETS:
        raise ValueError(f"unknown resnet preset {settings['preset']!r}; choose from {sorted(RESNET_PRESETS)}")
    if not 0 <= int(settings["freeze_stages"]) <= 4:
        raise ValueError(f"freeze_stages must be in 0..4, got {settings['freeze_stages']}")
    return settings, RESNET_PRESETS[settings["preset"]]


def _bn(name):
    return tf.keras.layers.BatchNormalization(epsilon=BN_EPS, momentum=0.9, name=name)


def _conv(filters, kernel, stride, name):
    return tf.keras.layers.Conv2D(filters, kernel, strides=stride, padding="valid", use_bias=False, name=name)


def _bottleneck(x, width, stride, downsample, name):
    out = _conv(width, 1, 1, f"{name}_conv1")(x)
    out = _bn(f"{name}_bn1")(out)
    out = tf.keras.layers.Activation("relu", name=f"{name}_relu1")(out)
    out = tf.keras.layers.ZeroPadding2D(1, name=f"{name}_pad2")(out)
    out = _conv(width, 3, stride, f"{name}_conv2")(out)
    out = _bn(f"{name}_bn2")(out)
    out = tf.keras.layers.Activation("relu", name=f"{name}_relu2")(out)
    out = _conv(width * EXPANSION, 1, 1, f"{name}_conv3")(out)
    out = _bn(f"{name}_bn3")(out)
    if downsample:
        x = _conv(width * EXPANSION, 1, stride, f"{name}_down_conv")(x)
        x = _bn(f"{name}_down_bn")(x)
    return tf.keras.layers.Add(name=f"{name}_add")([out, x])


def resnet_backbone(cfg, image=None):
    """(image input, feature grid) of the preset in ``cfg["resnet"]`` at ``cfg["model"]["input_shape"]``."""
    _, preset = resnet_settings(cfg)
    if image is None:
        image = tf.keras.Input(tuple(cfg["model"]["input_shape"]), name="image")
    x = ImageNormalize(name="rn_normalize")(image)
    x = tf.keras.layers.ZeroPadding2D(3, name="rn_pad1")(x)
    x = _conv(64, 7, 2, "rn_conv1")(x)
    x = _bn("rn_bn1")(x)
    x = tf.keras.layers.Activation("relu", name="rn_relu1")(x)
    x = tf.keras.layers.ZeroPadding2D(1, name="rn_pool_pad")(x)
    x = tf.keras.layers.MaxPooling2D(3, strides=2, padding="valid", name="rn_maxpool")(x)
    stages = len(preset["blocks"])
    for s, (n, width) in enumerate(zip(preset["blocks"], WIDTHS), start=1):
        for b in range(n):
            stride = 2 if (b == 0 and s > 1) else 1
            x = _bottleneck(x, width, stride, downsample=(b == 0), name=f"rn_layer{s}_{b}")
            last = s == stages and b == n - 1
            x = tf.keras.layers.Activation("relu", name=FEATURE_LAYER if last else f"rn_layer{s}_{b}_out")(x)
    return image, x


def freeze(model, freeze_stages):
    """Freeze the stem and layer1 .. layer<freeze_stages> (in place; frozen BatchNorm runs in inference mode)."""
    freeze_stages = int(freeze_stages)
    for layer in model.layers:
        name = layer.name
        if name in ("rn_conv1", "rn_bn1"):                 # the stem trains only if no stage is frozen
            layer.trainable = freeze_stages == 0
        elif name.startswith("rn_layer"):
            layer.trainable = int(name[len("rn_layer")]) > freeze_stages
    return model


def is_resnet(model):
    return any(layer.name == FEATURE_LAYER for layer in model.layers)


def build_resnet_classifier(preset, n_classes=1000, image_size=224):
    """ImageNet classifier (no ArcFace) of *preset*: the model of the parity check in 28."""
    cfg = {"model": {"input_shape": [image_size, image_size, 3]}, "resnet": {"preset": preset, "freeze_stages": 0}}
    image, grid = resnet_backbone(cfg)
    x = tf.keras.layers.GlobalAveragePooling2D(name="rn_avgpool")(grid)
    logits = tf.keras.layers.Dense(n_classes, name="rn_fc")(x)
    return tf.keras.Model(image, logits, name=f"resnet_classifier_{preset}")


# ---------------------------------------------------------------------------
# Weights (torchvision key names)
# ---------------------------------------------------------------------------

def _assignments(model, state):
    out, used = [], set()

    def get(key):
        if key not in state:
            raise KeyError(f"weights file has no {key!r}")
        used.add(key)
        return np.asarray(state[key], np.float32)

    def conv(layer, key):
        out.append((layer, [np.transpose(get(key + ".weight"), (2, 3, 1, 0))]))

    def bn(layer, key):
        out.append((layer, [get(key + ".weight"), get(key + ".bias"), get(key + ".running_mean"),
                            get(key + ".running_var")]))

    names = {layer.name: layer for layer in model.layers}
    conv(names["rn_conv1"], "conv1")
    bn(names["rn_bn1"], "bn1")
    s = 1
    while f"rn_layer{s}_0_conv1" in names:
        b = 0
        while f"rn_layer{s}_{b}_conv1" in names:
            p, t = f"rn_layer{s}_{b}", f"layer{s}.{b}"
            for i in (1, 2, 3):
                conv(names[f"{p}_conv{i}"], f"{t}.conv{i}")
                bn(names[f"{p}_bn{i}"], f"{t}.bn{i}")
            if f"{p}_down_conv" in names:
                conv(names[f"{p}_down_conv"], f"{t}.downsample.0")
                bn(names[f"{p}_down_bn"], f"{t}.downsample.1")
            b += 1
        s += 1
    if "rn_fc" in names:
        out.append((names["rn_fc"], [get("fc.weight").T, get("fc.bias")]))
    return out, used


def load_resnet_weights(model, path_or_state, strict=True):
    """Set every ResNet variable of *model* from a torchvision-style state (dict or .npz path); returns a report.
    Checks every shape; with *strict*, stops if a key other than ``fc.*`` and BatchNorm's
    ``num_batches_tracked`` was not used."""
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
    ignored = sorted(k for k in state if k not in used and not k.startswith("fc.")
                     and not k.endswith("num_batches_tracked"))
    if strict and ignored:
        raise ValueError(f"keys of the weights file not used: {ignored[:10]}{' ...' if len(ignored) > 10 else ''}")
    return {"layers_set": len(assignments), "values_set": n_values, "keys_used": len(used),
            "keys_ignored": ignored, "keys_in_file": len(state)}
