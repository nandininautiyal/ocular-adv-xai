"""
src/xai/shapley_flow.py

Shapley Flow (Wang, Wiens and Lundberg, "Shapley Flow: A Graph-based Approach to Interpreting Model
Predictions", AISTATS 2021, arXiv:2010.14592) on a graph built from ASA's part players.

Shapley Flow gives credit to the *edges* of a causal graph rather than to its nodes. The graph runs
from source nodes to one sink (the explained output); every node holds a value, starting at the
background (x') and moving to the foreground (x). An edge carries its source's current value to its
target; a node recomputes its value from the values its incoming edges have carried so far (edges not
yet activated carry the parent's background). A history activates edges in a depth-first-search
order: sources are switched to their foreground one at a time in a random order, and each source's
change is pushed along every path down to the sink, the children of a node visited in a random order.
Each time the sink changes, the change is credited to every edge of the path that carried it. An
edge's Shapley Flow is its credit averaged over all such orderings. The credits on any cut of the
graph that separates the sources from the sink (a "boundary") sum to f(x) - f(x'), the same edge gets
the same credit on every boundary it is on, and on a graph whose sources feed the sink directly the
credits are the Shapley values. :func:`monte_carlo_flow` is a port of the authors' sampling algorithm
(``CreditFlow.run_bruteforce_sampling`` and ``dfs`` in github.com/nathanwang000/Shapley-Flow,
flow.py) on a small generic graph; it is used to test the exact computation below.

The graph used here (``ParTS -> REGIONS -> SCORE``):
  sources  the present part groups of ASA (iris, sclera, lid, brow, skin): background = the part
           hidden (blur / mean / inpaint), foreground = the part kept;
  middle   the cells of the model's final feature grid (Xception: the 8 x 8 block14 map; ViT: the
           16 x 16 patch tokens entering the last block), grouped into one node per part by the part
           that covers most of each cell's pixels ("region_<g>"; cells covered by no group form
           "rest"), plus the class token entering the last block ("cls") for ViTs. Each node's value
           is its cells' features on the coalition image of the parts its incoming edges have
           switched on. Every part points to every middle node: the receptive fields of these cells
           cover the whole image (Xception) or attention mixes every token (ViT), so the graph does
           not presume locality; an edge that carries no effect gets no credit (dummy axiom);
  sink     the score of the model's head on the feature grid and class token assembled from the
           middle nodes' current values (margin, as in ASA).

Credit of an edge part i -> region r: how much of part i's effect on the score reaches the score
through the features at region r. A part's outgoing credits sum to its ASA Shapley value (all of a
source's paths are pushed before the next source moves, so the state after each source is the forward
pass of a coalition image, and the source order is uniform); a region's incoming credits sum to the
credit of its edge to the score; both boundaries sum to v(all parts) - v(no part).

Exact computation. With two layers, the DFS from source i (the parts S before it already switched on)
switches the middle nodes from S to S + {i} one at a time in a uniformly random order, and the score's
change at each step is credited to the path i -> r -> score. Averaged over the order of the middle
nodes, that is the Shapley value of r in the game g_{S,i}(U) = score(regions in U at S + {i}, the others
at S); averaged over the source order, S has the Shapley weight |S|! (n - |S| - 1)! / n!. So

    flow(i -> r) = sum over S of weight(S) * Shapley_r(g_{S,i}),

which needs n 2^(n-1) 2^m head evaluations (n present parts, m middle nodes) on cached features of the
2^n coalition images: no sampling.
"""
import math
import weakref

import numpy as np

from src.xai.shapley import canonical_indices, coalition_images, exact_shapley, score_values

REST = "rest"
CLS = "cls"
CLS_MID_LAYER = "vit_cls_mid"


# ---------------------------------------------------------------------------
# Generic graph: a port of the authors' sampling algorithm (used to test the exact computation)
# ---------------------------------------------------------------------------

def monte_carlo_flow(parents, functions, background, foreground, sink, n_runs, seed=0):
    """Shapley Flow by sampling DFS orderings, as ``CreditFlow.run_bruteforce_sampling`` (flow.py).

    Parameters
    ----------
    parents : dict node -> list of parent nodes (sources have none); a DAG with one sink
    functions : dict non-source node -> callable(dict parent -> value) -> value
    background, foreground : dict source -> value
    sink : the output node (scalar values)
    n_runs : sampled orderings

    Returns
    -------
    credit : dict (parent, child) -> float, averaged over the runs
    """
    rng = np.random.default_rng(seed)
    nodes = _topological(parents)
    children = {v: [c for c in nodes if v in parents[c]] for v in nodes}
    sources = [v for v in nodes if not parents[v]]
    credit = {(p, c): 0.0 for c in nodes for p in parents[c]}

    def evaluate(values):                                       # all nodes from source values
        out = dict(values)
        for v in nodes:
            if parents[v]:
                out[v] = functions[v]({p: out[p] for p in parents[v]})
        return out

    base = evaluate(background)
    for _ in range(n_runs):
        val, last, from_node = dict(base), dict(base), {v: None for v in nodes}
        visible = {c: {p: base[p] for p in parents[c]} for c in nodes}

        def assign(node, amount):
            while from_node[node] is not None:
                credit[(from_node[node], node)] += amount
                node = from_node[node]

        def dfs(node):
            if node == sink:
                assign(node, val[node] - last[node])
                return
            for c in rng.permutation(children[node]):
                from_node[c] = node
                last[c] = val[c]
                visible[c][node] = val[node]
                val[c] = functions[c](dict(visible[c]))
                dfs(c)

        for s in rng.permutation(sources):
            last[s] = val[s]
            val[s] = foreground[s]
            from_node[s] = None
            dfs(s)
    return {k: v / n_runs for k, v in credit.items()}


def _topological(parents):
    order, seen = [], set()

    def visit(v):
        if v in seen:
            return
        for p in parents[v]:
            visit(p)
        seen.add(v)
        order.append(v)
    for v in parents:
        visit(v)
    return order


# ---------------------------------------------------------------------------
# Exact Shapley Flow on parts -> middle nodes -> score
# ---------------------------------------------------------------------------

def flow_states(present, n_middle):
    """Every state the DFS orderings visit, and how to read the games off them.

    Parameters
    ----------
    present : bool (P,) — the part groups that play (absent groups are null and get no edges)
    n_middle : int — middle nodes

    Returns
    -------
    states : int (K, n_middle) — the coalition (bitmask over the P groups) each middle node sees
    plan : list of (i, S, weight, rows) — part i, the coalition S before it, the Shapley weight of S and
        rows (2^n_middle,): the state of g_{S,i}(U) for every subset U of the middle nodes (bit r = node r
        at S + {i})
    """
    present = np.asarray(present, bool)
    players = [int(p) for p in np.flatnonzero(present)]
    n = len(players)
    index, plan, rows_of = {}, [], []

    def row(state):
        key = tuple(state)
        if key not in index:
            index[key] = len(index)
            rows_of.append(key)
        return index[key]

    subsets = np.arange(1 << n_middle)
    for i in players:
        others = [p for p in players if p != i]
        for k in range(1 << len(others)):
            s = sum(1 << others[j] for j in range(len(others)) if (k >> j) & 1)
            size = bin(k).count("1")
            weight = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
            rows = np.array([row([s | (1 << i) if (u >> r) & 1 else s for r in range(n_middle)])
                             for u in subsets])
            plan.append((i, s, weight, rows))
    if not plan:                                                 # no present part: the empty state only
        row([0] * n_middle)
    return np.array(rows_of, dtype=np.int64).reshape(-1, n_middle), plan


def exact_flow(state_values, plan, n_groups, n_middle):
    """Shapley Flow credits from the score of every state (:func:`flow_states`).

    Returns
    -------
    credit : float64 (n_groups, n_middle) — flow(part p -> middle node r); 0 for absent parts
    """
    v = np.asarray(state_values, np.float64)
    credit = np.zeros((n_groups, n_middle))
    for i, _, weight, rows in plan:
        credit[i] += weight * exact_shapley(v[rows])
    return credit


def uniform_values(states, state_values, n_groups):
    """v(S) of the plain coalition game, from the states where every middle node sees S (all 2^P entries
    filled for the canonical coalitions; NaN for coalitions with an absent group set)."""
    out = np.full(1 << n_groups, np.nan)
    for row, state in enumerate(states):
        if (state == state[0]).all():
            out[state[0]] = state_values[row]
    return out


# ---------------------------------------------------------------------------
# On a model: trunk (image -> features) and head (features -> logits)
# ---------------------------------------------------------------------------

def cell_owners(masks, grid_hw):
    """Part that covers most pixels of each feature-grid cell (-1: no group covers any pixel).

    masks : bool (P, H, W); grid_hw : (gh, gw). Cell (i, j) covers the pixel rows round(i H / gh) ..
    round((i + 1) H / gh) - 1 (columns alike): the exact blocks when H, W are multiples of the grid (Xception,
    ResNet 8 x 8, ViT 16 x 16), blocks of 36-37 pixels for the Swin's 7 x 7 grid on 256 x 256 (its input is
    resized to 224, where each cell is exactly 32 x 32). Ties go to the lower index. Returns int (gh * gw,),
    row-major."""
    masks = np.asarray(masks, bool)
    p, h, w = masks.shape
    gh, gw = grid_hw
    if gh > h or gw > w:
        raise ValueError(f"feature grid {gh} x {gw} is finer than the image {h} x {w}")
    if h % gh == 0 and w % gw == 0:
        counts = masks.reshape(p, gh, h // gh, gw, w // gw).sum(axis=(2, 4)).reshape(p, -1)
    else:
        rows = np.round(np.linspace(0, h, gh + 1)).astype(int)
        cols = np.round(np.linspace(0, w, gw + 1)).astype(int)
        counts = np.add.reduceat(np.add.reduceat(masks.astype(np.int64), rows[:-1], axis=1), cols[:-1], axis=2)
        counts = counts.reshape(p, -1)
    owner = counts.argmax(axis=0)
    return np.where(counts.max(axis=0) > 0, owner, -1)


def middle_nodes(owners, names, has_cls):
    """(node names, node index of every cell) for the cells' owners: one node per part that owns a cell
    (part order), "rest" for unowned cells, then "cls"."""
    nodes = [names[p] for p in range(len(names)) if (owners == p).any()]
    if (owners < 0).any():
        nodes.append(REST)
    position = {name: k for k, name in enumerate(nodes)}
    cell_node = np.array([position[REST] if o < 0 else position[names[o]] for o in owners], dtype=np.int64)
    if has_cls:
        nodes.append(CLS)
    return nodes, cell_node


class FlowModel:
    """trunk: image -> feature grid (N, gh, gw, D) [and class token (N, D)]; head: those -> margin-free
    logits, the exact computation of the model after them (sub-models of the same layers)."""

    def __init__(self, model):
        import tensorflow as tf
        from src.models.arcface_inference import find_arcface_layer, find_feature_layer
        from src.models.vit import TOKEN_GRID_LAYER

        names = {layer.name for layer in model.layers}
        if TOKEN_GRID_LAYER in names and CLS_MID_LAYER in names:
            tensors = [model.get_layer(TOKEN_GRID_LAYER).output, model.get_layer(CLS_MID_LAYER).output]
        else:
            tensors = [model.get_layer(find_feature_layer(model)).output]
        self.has_cls = len(tensors) == 2
        self.layer = (TOKEN_GRID_LAYER if self.has_cls else find_feature_layer(model))
        arcface = find_arcface_layer(model)
        self._arcface = arcface
        self.trunk = tf.keras.Model(model.inputs[0], tensors)
        try:
            self.head = tf.keras.Model(tensors, arcface.input[0])
        except Exception as err:                                 # noqa: BLE001 (any Keras graph error)
            raise ValueError(f"the head after {self.layer} needs more than the feature tensors: {err}")
        self.grid_hw = tuple(int(d) for d in tensors[0].shape[1:3])

    def features(self, images, batch_size=64):
        """(grids (N, gh, gw, D), cls (N, D) or None) as float32 numpy arrays."""
        import tensorflow as tf
        grids, cls = [], []
        for k in range(0, len(images), batch_size):
            out = self.trunk(tf.constant(images[k:k + batch_size]), training=False)
            out = out if isinstance(out, (list, tuple)) else [out]
            grids.append(out[0].numpy())
            if self.has_cls:
                cls.append(out[1].numpy())
        return np.concatenate(grids), (np.concatenate(cls) if self.has_cls else None)

    def logits(self, grids, cls=None):
        import tensorflow as tf
        inputs = [tf.constant(grids)] + ([tf.constant(cls)] if self.has_cls else [])
        emb = self.head(inputs if self.has_cls else inputs[0], training=False)
        weights = tf.nn.l2_normalize(self._arcface.W, axis=0)
        return (self._arcface.s * tf.matmul(tf.nn.l2_normalize(emb, axis=1), weights)).numpy()


_MODELS = weakref.WeakKeyDictionary()


def flow_model(model):
    """Cached :class:`FlowModel` of *model*."""
    if model not in _MODELS:
        _MODELS[model] = FlowModel(model)
    return _MODELS[model]


def shapley_flow(model, image, masks, names, targets, method="blur", score="margin", cache=None,
                 batch_size=64, head_batch_size=256, workers=1):
    """Exact Shapley Flow of one image on the parts -> regions -> score graph (module docstring).

    Parameters
    ----------
    model : the dual-input ArcFace model
    image : float32 (H, W, 3) in [0, 1]
    masks : bool (P, H, W) — ASA's group masks (src/xai/shapley.group_masks)
    names : the P group names
    targets : dict name -> class index (the score's target class)
    method : hiding baseline of the parts' background
    score : "margin" or "logit"

    Returns
    -------
    dict with nodes (middle node names), cells (cells per middle node), credit (target -> (P, m)
    float64), values (target -> v(S) of the plain coalition game, 2^P, NaN off the canonical
    coalitions), n_images (coalition images through the trunk), n_states (head evaluations)
    """
    fm = flow_model(model)
    masks = np.asarray(masks, bool)
    present = masks.reshape(len(masks), -1).any(axis=1)
    owners = cell_owners(masks, fm.grid_hw)
    nodes, cell_node = middle_nodes(owners, list(names), fm.has_cls)
    n_cells = len(owners)
    canonical = np.unique(canonical_indices(len(masks), present))
    cache = {} if cache is None else cache                       # blur / mean fills, filled on first use
    imgs = coalition_images(image, masks, method, cache, canonical, workers)
    grids, cls = fm.features(imgs, batch_size)
    position = np.full(1 << len(masks), -1, dtype=np.int64)
    position[canonical] = np.arange(len(canonical))
    flat = grids.reshape(len(canonical), n_cells, -1)

    states, plan = flow_states(present, len(nodes))
    logits = []
    cell_cols = cell_node                                        # middle node of every cell
    for k in range(0, len(states), head_batch_size):
        block = states[k:k + head_batch_size]
        rows = position[block[:, cell_cols]]                     # (B, cells): coalition row per cell
        g = flat[rows, np.arange(n_cells)[None, :]].reshape((len(block),) + grids.shape[1:])
        c = cls[position[block[:, -1]]] if fm.has_cls else None
        logits.append(fm.logits(g, c))
    logits = np.concatenate(logits)
    out = {"nodes": nodes, "cells": [int((cell_node == j).sum()) for j in range(len(nodes))],
           "credit": {}, "values": {}, "n_images": int(len(canonical)), "n_states": int(len(states))}
    if fm.has_cls:
        out["cells"][-1] = 0
    for name, target in targets.items():
        values = score_values(logits, score, target=int(target))
        out["credit"][name] = exact_flow(values, plan, len(masks), len(nodes))
        out["values"][name] = uniform_values(states, values, len(masks))
    return out
