"""
src/attacks/autoattack.py

The attacks of AutoAttack (Croce & Hein, ICML 2020) for the dual-input ArcFace models, in TensorFlow, on the
margin-free logits (src/models/arcface_inference.get_margin_free), L-inf:

  apgd      Auto-PGD: step size halved at fixed checkpoints when the loss stops rising (condition 1: fewer than
            rho of the steps since the last checkpoint raised the loss; condition 2: the step size was not halved
            at the last checkpoint and the best loss has not changed since), momentum alpha = 0.75, restart from
            the best point; losses 'ce' (cross-entropy), 'dlr' (difference of logits ratio, untargeted) and
            'dlr_t' (targeted DLR, needs a target class per image)
  apgd_t    APGD with the targeted DLR loss against each of the n_target highest other classes of the clean image
            in turn (AutoAttack's APGD-T); an image counts as broken by the first target that succeeds
  square    Square Attack (Andriushchenko et al., ECCV 2020), score-based (no gradients): random square updates
            of +-epsilon per channel, accepted when the margin loss falls; AutoAttack's black-box component

AutoAttack's fourth attack, FAB-T, is not implemented (it rarely breaks images that APGD-T leaves, Croce & Hein
2020, Table 2); results are reported as "APGD-CE + APGD-T + Square".

Contract: images (N, 256, 256, 3) float32 in [0, 1]; labels int (N,); epsilon on the [0, 1] scale. Every function
returns (adversarial images, success mask) where success means the model misclassifies the returned image;
images that are not broken come back as the point of highest loss found (APGD) or the last accepted point
(Square). The caller rounds to 8 bits (src/attacks/budget.quantise) and checks success again.
"""
import math
import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import tensorflow as tf

from src.models.arcface_inference import get_margin_free


def checkpoints(n_iter):
    """APGD's checkpoint iterations, in whole iterations as the authors' code computes them: the first after
    max(int(0.22 n), 1) steps, each next interval shorter by max(int(0.03 n), 1) but at least max(int(0.06 n), 1)
    (the paper's p_{j+1} = p_j + max(p_j - p_{j-1} - 0.03, 0.06); for n = 100: 22, 41, 57, 70, 80, 87, 93, 99)."""
    k = max(int(0.22 * n_iter), 1)
    decr, k_min = max(int(0.03 * n_iter), 1), max(int(0.06 * n_iter), 1)
    marks, at = [], 0
    while at + k <= n_iter:
        at += k
        marks.append(at)
        k = max(k - decr, k_min)
    return marks


def _sorted_logits(z):
    return tf.sort(z, axis=1, direction="DESCENDING")


def dlr_loss(z, y):
    """Untargeted DLR (per image; higher = closer to misclassification): -(z_y - max_{i!=y} z_i) / (z_1 - z_3)."""
    zs = _sorted_logits(z)
    zy = tf.gather(z, y, axis=1, batch_dims=1)
    other = tf.reduce_max(z - 1e9 * tf.one_hot(y, tf.shape(z)[1]), axis=1)
    return -(zy - other) / (zs[:, 0] - zs[:, 2] + 1e-12)


def dlr_t_loss(z, y, t):
    """Targeted DLR: -(z_y - z_t) / (z_1 - (z_3 + z_4) / 2)."""
    zs = _sorted_logits(z)
    zy = tf.gather(z, y, axis=1, batch_dims=1)
    zt = tf.gather(z, t, axis=1, batch_dims=1)
    return -(zy - zt) / (zs[:, 0] - 0.5 * (zs[:, 2] + zs[:, 3]) + 1e-12)


def ce_loss(z, y):
    return tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=z)


def _loss_fn(name):
    if name == "ce":
        return lambda z, y, t: ce_loss(z, y)
    if name == "dlr":
        return lambda z, y, t: dlr_loss(z, y)
    if name == "dlr_t":
        return dlr_t_loss
    raise ValueError(f"loss must be 'ce', 'dlr' or 'dlr_t', got {name!r}")


def _net(model):
    return get_margin_free(model)


def apgd(model, images, labels, epsilon, n_iter=100, loss="ce", targets=None, rho=0.75, alpha=0.75, seed=0,
         random_start=True, net=None):
    """Auto-PGD (L-inf). Returns (adv, success, info) with info = {'final_step': per-image step size,
    'best_loss': per-image best loss}."""
    if loss == "dlr_t" and targets is None:
        raise ValueError("loss 'dlr_t' needs targets")
    net = net or _net(model)
    fn = _loss_fn(loss)
    x0 = tf.convert_to_tensor(np.asarray(images, np.float32))
    y = tf.convert_to_tensor(np.asarray(labels, np.int32))
    t = tf.convert_to_tensor(np.asarray(targets if targets is not None else labels, np.int32))
    n = int(x0.shape[0])
    eps = float(epsilon)

    def project(x):
        return tf.clip_by_value(tf.clip_by_value(x, x0 - eps, x0 + eps), 0.0, 1.0)

    def loss_grad(x):
        with tf.GradientTape() as tape:
            tape.watch(x)
            z = net(x)
            l = fn(z, y, t)
            total = tf.reduce_sum(l)                     # inside the tape, or the gradient is None
        g = tape.gradient(total, x)
        return l.numpy(), g, tf.argmax(z, axis=1, output_type=tf.int32).numpy()

    marks = set(checkpoints(n_iter))
    if random_start:
        noise = tf.random.stateless_uniform(tf.shape(x0), seed=[seed, 1], minval=-eps, maxval=eps)
        x = project(x0 + noise)
    else:
        x = tf.identity(x0)
    yn = y.numpy()
    f, g, pred = loss_grad(x)
    success = pred != yn
    x_adv = np.where(success[:, None, None, None], x.numpy(), x0.numpy())
    x_best, f_best, g_best = x, f.copy(), g
    eta = np.full((n, 1, 1, 1), 2.0 * eps, np.float32)
    x_prev = x
    increases = np.zeros(n, np.int64)
    last_mark, reduced_last, f_best_last = 0, np.zeros(n, bool), f_best.copy()
    for k in range(n_iter):
        step = tf.constant(eta) * tf.sign(g)
        z = project(x + step)
        if k == 0:
            x_new = z
        else:
            x_new = project(x + alpha * (z - x) + (1.0 - alpha) * (x - x_prev))
        x_prev, x = x, x_new
        f_new, g, pred = loss_grad(x)
        broken = (pred != yn) & ~success
        if broken.any():
            x_adv[broken] = x.numpy()[broken]
        success |= pred != yn
        increases += f_new > f
        f = f_new
        better = f > f_best
        if better.any():
            m = tf.constant(better[:, None, None, None])
            x_best = tf.where(m, x, x_best)
            g_best = tf.where(m, g, g_best)
            f_best = np.where(better, f, f_best)
        if (k + 1) in marks:
            h = k + 1 - last_mark
            cond1 = increases < rho * h
            cond2 = ~reduced_last & (f_best_last >= f_best)
            reduce = cond1 | cond2
            if reduce.any():
                eta = np.where(reduce[:, None, None, None], eta / 2.0, eta).astype(np.float32)
                m = tf.constant(reduce[:, None, None, None])
                x = tf.where(m, x_best, x)
                x_prev = tf.where(m, x_best, x_prev)
                g = tf.where(m, g_best, g)
            reduced_last, f_best_last, increases, last_mark = reduce, f_best.copy(), np.zeros(n, np.int64), k + 1
    out = np.where(success[:, None, None, None], x_adv, x_best.numpy()).astype(np.float32)
    return out, success, {"final_step": eta.reshape(-1), "best_loss": f_best}


def top_other_classes(model, images, labels, k, net=None):
    """The k highest-scoring classes other than the label, per image (AutoAttack's APGD-T targets)."""
    net = net or _net(model)
    z = net(tf.convert_to_tensor(np.asarray(images, np.float32))).numpy()
    z[np.arange(len(labels)), np.asarray(labels)] = -np.inf
    return np.argsort(-z, axis=1)[:, :k]


def apgd_t(model, images, labels, epsilon, n_iter=100, n_target=9, seed=0, net=None):
    """APGD-T: targeted DLR against each of the n_target highest other classes in turn, on the images not yet
    broken. Returns (adv, success, first_target_index) with -1 where no target succeeded."""
    net = net or _net(model)
    x = np.asarray(images, np.float32).copy()
    y = np.asarray(labels, np.int32)
    n_classes = int(net(tf.convert_to_tensor(x[:1])).shape[1])
    k = min(n_target, n_classes - 1)
    if n_classes < 4:
        raise ValueError("APGD-T's DLR loss needs at least 4 classes")
    targets = top_other_classes(model, x, y, k, net=net)
    adv, success, first = x.copy(), np.zeros(len(x), bool), np.full(len(x), -1)
    for j in range(k):
        todo = np.flatnonzero(~success)
        if not len(todo):
            break
        a, s, _ = apgd(model, x[todo], y[todo], epsilon, n_iter=n_iter, loss="dlr_t", targets=targets[todo, j],
                       seed=seed + j, net=net)
        adv[todo] = np.where(s[:, None, None, None], a, adv[todo])
        first[todo[s]] = j
        success[todo[s]] = True
    return adv, success, first


def _p_selection(p_init, it, n_queries):
    """Square Attack's schedule of the square's share of the image (scaled to 10,000 queries)."""
    it = int(it / n_queries * 10000)
    for lo, hi, div in ((10, 50, 2), (50, 200, 4), (200, 500, 8), (500, 1000, 16), (1000, 2000, 32),
                        (2000, 4000, 64), (4000, 6000, 128), (6000, 8000, 256), (8000, 10000, 512)):
        if lo < it <= hi:
            return p_init / div
    return p_init


def square(model, images, labels, epsilon, n_queries=5000, p_init=0.8, seed=0, net=None):
    """Square Attack (L-inf, untargeted, margin loss). Returns (adv, success, queries used per image)."""
    net = net or _net(model)
    rng = np.random.default_rng(seed)
    x0 = np.asarray(images, np.float32)
    y = np.asarray(labels, np.int64)
    n, h, w, c = x0.shape
    eps = float(epsilon)

    def margin(x):
        z = net(tf.convert_to_tensor(x)).numpy()
        zy = z[np.arange(len(x)), y_of]
        z[np.arange(len(x)), y_of] = -np.inf
        return zy - z.max(axis=1)

    delta = eps * rng.choice([-1.0, 1.0], size=(n, 1, w, c)).astype(np.float32) * np.ones((1, h, 1, 1), np.float32)
    x_best = np.clip(x0 + delta, 0.0, 1.0)
    y_of = y
    m_best = margin(x_best)
    queries = np.ones(n, np.int64)
    for i in range(1, n_queries):
        active = np.flatnonzero(m_best >= 0)
        if not len(active):
            break
        p = _p_selection(p_init, i, n_queries)
        s = int(min(max(round(math.sqrt(p * h * w)), 1), h - 1))
        new_delta = (x_best[active] - x0[active]).copy()
        for j, a in enumerate(active):
            vh, vw = rng.integers(0, h - s + 1), rng.integers(0, w - s + 1)
            window_now = x_best[a, vh:vh + s, vw:vw + s]
            for _ in range(10):                          # a window that actually changes the image
                signs = rng.choice([-1.0, 1.0], size=(1, 1, c)).astype(np.float32)
                cand = np.clip(x0[a, vh:vh + s, vw:vw + s] + eps * signs, 0.0, 1.0)
                if np.abs(cand - window_now).sum() > 1e-7:
                    break
            new_delta[j, vh:vh + s, vw:vw + s] = eps * signs
        x_new = np.clip(x0[active] + np.clip(new_delta, -eps, eps), 0.0, 1.0)
        y_of = y[active]
        m_new = margin(x_new)
        y_of = y
        better = m_new < m_best[active]
        idx = active[better]
        x_best[idx] = x_new[better]
        m_best[idx] = m_new[better]
        queries[active] += 1
    return x_best.astype(np.float32), m_best < 0, queries
