"""
src/xai/deeplift.py

DeepLIFT (Shrikumar, Greenside & Kundaje, ICML 2017) for the recognition models of this repo (the
Xception heads of phase 1, and the ResNets, ViTs and Swins of phase 2), on the margin-free ArcFace score.

What it computes
----------------
For an image x and a reference image x0, DeepLIFT gives each input pixel a contribution
C(x_i) = (x_i - x0_i) * m_i, where the multipliers m are the gradients of the score through a modified
network. The "Rescale" rule replaces the derivative of every ELEMENTWISE nonlinearity f (ReLU, GELU, tanh,
sigmoid...) by the secant slope (f(z) - f(z0)) / (z - z0) between the image's and the reference's
pre-activations. Linear operations (convolutions, dense layers, batch norm in inference mode, additions,
reshapes, the ImageNet normalisation) keep their own derivative. With only these operations the
contributions sum EXACTLY to score(x) - score(x0) ("summation-to-delta").

Max pooling uses the Rescale rule on the element each window selects (Captum's DeepLift max-pool rule),
which keeps summation-to-delta through the pool. Operations with no rule keep their ordinary gradient (as
in Captum's DeepLift): LayerNorm, softmax attention and the attention pooling heads. Through them summation-to-delta holds only approximately, so every
result reports the gap ``sum(contributions) - (score(x) - score(x0))``: report it next to any DeepLIFT
number.

The ArcFace head (L2 normalisation, cosine with the class weights), and for models with an attention pool
the pool and everything after it, is treated as one block, as DeepLIFT treats any block without a rule of
its own: its multiplier is the gradient of the score at the midpoint
of the image's and the reference's embeddings, rescaled so that the block's contributions sum exactly to
its change. The remaining gap therefore comes only from the backbone operations listed above.

The ViTs' LayerNorms and softmax attention keep their gradient. (The "conservative" propagation of Ali et
al., ICML 2022, which freezes attention weights and LayerNorm scales, conserves relevance in LRP, where
there is no reference image; with a reference the image and the reference have different weights, so it
would break summation-to-delta further. It is not used.)

Reference
---------
In this repo the reference is ASA's empty-coalition image of the same baseline (every part group hidden
by blur / mean / inpaint; pixels outside the groups kept: ``shapley.hide(image,
coalition_keep(masks, 0), method)``). DeepLIFT then splits the same difference ASA's Shapley values
split, v(full) - v(empty), in the same units, so part sums of the contributions are directly comparable
with phi (22 writes them as ``mass_deeplift_<group>``, oriented like phi).

Score
-----
The ASA "margin" score: margin-free logit of the target class minus the best other logit, where the
best other class j* is fixed at the image x (DeepLIFT needs one differentiable function for x and x0;
v(empty) of ASA takes the best other class at the reference, so the two deltas can differ slightly).

Implementation: the model's image -> embedding sub-model is cloned with every elementwise activation (and,
for ViTs, every TransformerBlock) replaced by a wrapper that runs on the batch [x; x0] and applies the
rule; everything else is the original layer (shared weights). Nothing is retrained or saved.
"""

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf

EPS_DELTA = 1e-6                 # |z - z0| below this: the secant slope is replaced by the derivative at z


def _split(xx):
    n = tf.shape(xx)[0] // 2
    return xx[:n], xx[n:]


def rescale(f, zz):
    """Rescale rule of DeepLIFT for an elementwise *f* on the paired batch zz = [z; z0].

    Returns [f(z0) + (z - z0) * stop_gradient(m); f(z0)] with m = (f(z) - f(z0)) / (z - z0): the forward
    value of the first half is f(z) exactly and its gradient with respect to z is the multiplier m."""
    z, z0 = _split(zz)
    y0 = f(z0)
    with tf.GradientTape() as tape:
        tape.watch(z)
        y = f(z)
    deriv = tape.gradient(y, z)                       # elementwise f: the derivative at z
    d = z - z0
    big = tf.abs(d) > EPS_DELTA
    m = tf.where(big, (y - y0) / tf.where(big, d, tf.ones_like(d)), deriv)
    return tf.concat([y0 + d * tf.stop_gradient(m), y0], axis=0)


def _activation_fn(layer):
    """The elementwise function of an Activation layer, or None if it is linear."""
    fn = layer.activation
    if fn in (tf.keras.activations.linear, None) or getattr(fn, "__name__", "") == "linear":
        return None
    return fn


class DLActivation(tf.keras.layers.Layer):
    """An Activation layer under the Rescale rule (paired batch)."""

    def __init__(self, fn, **kwargs):
        super().__init__(**kwargs)
        self.fn = fn

    def call(self, zz):
        return rescale(self.fn, zz)


class DLDense(tf.keras.layers.Layer):
    """A Dense layer with a nonlinear activation: the affine part of the original layer (its own weights),
    then the activation under the Rescale rule."""

    def __init__(self, inner, **kwargs):
        super().__init__(**kwargs)
        self.inner, self.fn = inner, inner.activation

    def call(self, xx):
        z = tf.matmul(xx, self.inner.kernel)
        if self.inner.use_bias:
            z = z + self.inner.bias
        return rescale(self.fn, z)


class DLMaxPool(tf.keras.layers.Layer):
    """MaxPooling2D under the Rescale rule applied to the element the pool selects in the image (the
    max-pool rule of Captum's DeepLift): output = pool(x0) + m * (x[sel] - x0[sel]), m = (pool(x) -
    pool(x0)) / (x[sel] - x0[sel]), sel = the argmax of each window in x. Forward values are exact and
    the contributions through the pool sum to its change (the plain gradient does not)."""

    def __init__(self, inner, **kwargs):
        super().__init__(**kwargs)
        self.inner = inner

    def call(self, xx):
        x, x0 = _split(xx)
        y0 = self.inner(x0)
        size, strides = list(self.inner.pool_size), list(self.inner.strides)
        y, argmax = tf.nn.max_pool_with_argmax(x, [1] + size + [1], [1] + strides + [1],
                                               self.inner.padding.upper(), include_batch_in_index=True)
        x0_sel = tf.reshape(tf.gather(tf.reshape(x0, [-1]), tf.reshape(argmax, [-1])), tf.shape(y))
        d = y - x0_sel                                    # x[sel] - x0[sel]; y = x[sel] carries the gradient
        big = tf.abs(d) > EPS_DELTA
        m = tf.where(big, (y - y0) / tf.where(big, d, tf.ones_like(d)), tf.ones_like(d))
        return tf.concat([y0 + (y - tf.stop_gradient(x0_sel)) * tf.stop_gradient(m), y0], axis=0)


class DLTransformerBlock(tf.keras.layers.Layer):
    """src/models/vit.TransformerBlock under DeepLIFT: the block's own forward pass (same weights), with its
    GELU by the Rescale rule; LayerNorm and softmax attention keep their gradient."""

    def __init__(self, block, **kwargs):
        super().__init__(**kwargs)
        self.block = block

    def call(self, xx):
        b = self.block
        attn, _ = b.attention(b.norm1(xx))
        xx = xx + attn
        return xx + b.fc2(rescale(lambda z: tf.nn.gelu(z, approximate=False), b.fc1(b.norm2(xx))))


class DLSwinBlock(tf.keras.layers.Layer):
    """src/models/swin.SwinBlock under DeepLIFT: the block's own forward pass (same weights), with its GELU by
    the Rescale rule; LayerNorm and the (shifted) window attention keep their gradient."""

    def __init__(self, block, **kwargs):
        super().__init__(**kwargs)
        self.block = block

    def call(self, xx):
        return self.block.forward(xx, lambda z: rescale(lambda u: tf.nn.gelu(u, approximate=False), z))


def _wrap(layer, report):
    """clone_function of :func:`deeplift_model`: the layer itself, or its DeepLIFT wrapper."""
    from src.models.swin import SwinBlock
    from src.models.vit import TransformerBlock
    if isinstance(layer, tf.keras.layers.InputLayer):
        return layer.__class__.from_config(layer.get_config())
    if isinstance(layer, TransformerBlock):
        report["transformer_blocks"] += 1
        return DLTransformerBlock(layer, name=f"dl_{layer.name}")
    if isinstance(layer, SwinBlock):
        report["transformer_blocks"] += 1
        return DLSwinBlock(layer, name=f"dl_{layer.name}")
    if isinstance(layer, tf.keras.layers.Activation):
        fn = _activation_fn(layer)
        if fn is None:
            return layer
        report["rescale"] += 1
        return DLActivation(fn, name=f"dl_{layer.name}")
    if isinstance(layer, tf.keras.layers.ReLU):
        report["rescale"] += 1
        return DLActivation(tf.nn.relu, name=f"dl_{layer.name}")
    if isinstance(layer, tf.keras.layers.MaxPooling2D) and layer.data_format == "channels_last":
        report["maxpool"] += 1
        return DLMaxPool(layer, name=f"dl_{layer.name}")
    if isinstance(layer, tf.keras.layers.Dense) and _activation_fn(layer) is not None:
        report["rescale"] += 1
        return DLDense(layer, name=f"dl_{layer.name}")
    if isinstance(layer, tf.keras.layers.LayerNormalization):
        report["gradient"].append(layer.name)
        return layer
    act = getattr(layer, "activation", None)
    if act is not None and _activation_fn(layer) is not None:
        report["gradient"].append(f"{layer.name} (activation inside {type(layer).__name__})")
    elif type(layer).__name__ in ("AttentionPool", "GlobalMaxPooling2D", "Softmax"):
        report["gradient"].append(layer.name)
    return layer


_CACHE = {}


def _head_start(model):
    """The tensor where the head block starts: the input of an attention pool if the model has one
    (its softmax weighting has no DeepLIFT rule), else None (the head block is the ArcFace head alone)."""
    for layer in model.layers:
        if type(layer).__name__ == "AttentionPool":
            return layer.input
    return None


def deeplift_model(model):
    """(paired image -> head-block input model, head function, ArcFace layer, report), cached per model.

    The head block is the ArcFace head (L2 normalisation, cosine), plus the attention pool and the layers
    after it for models with one; it is treated as one block (rescaled midpoint gradient). Everything
    before it is cloned with the DeepLIFT rules. report: counts of rescaled activations, max pools and
    TransformerBlocks (their GELUs), the layers that keep their gradient, and where the head block starts."""
    from src.models.arcface_inference import find_arcface_layer
    key = id(model)
    if key in _CACHE and _CACHE[key][0] is model:
        return _CACHE[key][1:]
    arcface = find_arcface_layer(model)
    start = _head_start(model)
    report = {"rescale": 0, "maxpool": 0, "transformer_blocks": 0, "gradient": [],
              "head_block": "attention pool + ArcFace head" if start is not None else "ArcFace head"}
    if start is None:
        trunk = tf.keras.Model(model.inputs[0], arcface.input[0])
        head = None
    else:
        trunk = tf.keras.Model(model.inputs[0], start)
        head = tf.keras.Model(start, arcface.input[0])
    paired = tf.keras.models.clone_model(trunk, clone_function=lambda layer: _wrap(layer, report))
    _CACHE[key] = (model, paired, head, arcface, report)
    return paired, head, arcface, report


def _score_fn(arcface, head, e, y, direction):
    """(score function of head-block inputs, fixed best other class): the margin of class y minus the best
    other class at the image's head-block input *e*, or the linear readout embedding . direction."""
    embed = (lambda z: z) if head is None else (lambda z: head(z, training=False))
    if direction is not None:
        d = tf.constant(np.asarray(direction, np.float32))
        return (lambda z: tf.linalg.matvec(embed(z), d)), tf.zeros_like(y)
    logits = _logits(arcface, embed(e))
    hot_y = tf.one_hot(y, int(logits.shape[1]))
    other = tf.stop_gradient(tf.argmax(tf.where(hot_y > 0, tf.fill(tf.shape(logits), -np.inf), logits), axis=1))
    hot_o = tf.one_hot(other, int(logits.shape[1]))

    def score(z):
        lg = _logits(arcface, embed(z))
        return tf.reduce_sum(lg * hot_y, axis=1) - tf.reduce_sum(lg * hot_o, axis=1)
    return score, other


def _logits(arcface, embedding):
    weights = tf.nn.l2_normalize(arcface.W, axis=0)
    return arcface.s * tf.matmul(tf.nn.l2_normalize(embedding, axis=1), weights)


def deeplift(model, images, references, class_idx=None, batch_size=8, direction=None):
    """DeepLIFT-Rescale contributions of every pixel to the margin score of *class_idx*.

    Parameters
    ----------
    images, references : (N, H, W, 3) float32 in [0, 1] (one reference per image)
    class_idx : (N,) target classes (the margin score)
    direction : optional (D,) vector: explain the linear readout embedding . direction instead of the
        margin (no ArcFace normalisation: on a network of ReLUs and linear layers the contributions then
        sum to the delta exactly; used by the tests)

    Returns
    -------
    dict with
      ``maps``   (N, H, W) float32: contributions summed over the colour channels
      ``score`` (N,) score(x), ``score_ref`` (N,) score(x0) (best other class fixed at x),
      ``delta``  score - score_ref, ``total`` (N,) sum of the contributions, ``gap`` total - delta,
      ``other_idx`` (N,) the fixed best other class
    """
    x_all = np.asarray(images, np.float32)
    r_all = np.asarray(references, np.float32)
    y_all = (np.zeros(len(x_all), np.int64) if direction is not None
             else np.asarray(class_idx, np.int64).reshape(-1))
    if x_all.shape != r_all.shape or len(y_all) != len(x_all):
        raise ValueError(f"images {x_all.shape}, references {r_all.shape} and {len(y_all)} classes do not match")
    paired, head, arcface, _ = deeplift_model(model)
    out = {k: [] for k in ("maps", "score", "score_ref", "other_idx")}
    for s in range(0, len(x_all), batch_size):
        x = tf.constant(x_all[s:s + batch_size])
        x0 = tf.constant(r_all[s:s + batch_size])
        y = tf.constant(y_all[s:s + batch_size])
        n = int(x.shape[0])
        with tf.GradientTape() as tape:
            tape.watch(x)
            emb = paired(tf.concat([x, x0], axis=0), training=False)
            e, e0 = emb[:n], emb[n:]
            score_fn, other = _score_fn(arcface, head, e, y, direction)
            # the head (L2 normalisation and cosine) as one block: its multiplier is the gradient at the
            # midpoint of the two embeddings, scaled so that the block's contributions sum to its change
            mid = tf.stop_gradient((e + e0) / 2.0)
            with tf.GradientTape() as inner:
                inner.watch(mid)
                g_mid = tf.reduce_sum(score_fn(mid))
            grad_mid = tf.stop_gradient(inner.gradient(g_mid, mid))
            score, score_ref = score_fn(e), score_fn(e0)
            axes = list(range(1, len(e.shape)))
            linear = tf.reduce_sum(grad_mid * (e - e0), axis=axes)
            ok = tf.abs(linear) > 1e-9
            c = tf.stop_gradient(tf.where(ok, (score - score_ref) / tf.where(ok, linear, tf.ones_like(linear)),
                                          tf.ones_like(linear)))
            surrogate = tf.stop_gradient(score_ref) + c * tf.reduce_sum(grad_mid * (e - tf.stop_gradient(e0)), axis=axes)
            total = tf.reduce_sum(surrogate)              # inside the tape, or there is no gradient
        grad = tape.gradient(total, x)
        out["maps"].append(tf.reduce_sum((x - x0) * grad, axis=-1).numpy())
        out["score"].append(score.numpy())
        out["score_ref"].append(score_ref.numpy())
        out["other_idx"].append(other.numpy())
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["maps"] = res["maps"].astype(np.float32)
    res["delta"] = (res["score"] - res["score_ref"]).astype(np.float64)
    res["total"] = res["maps"].reshape(len(res["maps"]), -1).sum(axis=1).astype(np.float64)
    res["gap"] = res["total"] - res["delta"]
    return res


def part_sums(attribution_map, masks):
    """Contributions summed over each part group (P,) and over the pixels in no group (the rest)."""
    a = np.asarray(attribution_map, np.float64)
    m = np.asarray(masks, bool)
    sums = np.array([a[g].sum() for g in m])
    return sums, float(a[~m.any(axis=0)].sum())
