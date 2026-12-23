"""
src/xai/sam_masks.py

Eye-part masks from two promptable foundation segmenters, for comparison with the learned
(DeepLabV3) masks of ``src/xai/seg_masks.py`` against the blind hand labels (script 31, scored by 18).

* **SAM 2.1** (Ravi et al., 2024; ``facebook/sam2.1-hiera-large``), prompted per class from the learned
  mask: the class's box, a positive point inside each of its largest pieces and negative points inside
  the other classes that lie in the box. SAM draws the boundary; DeepLabV3 only says roughly where the
  part is. This asks whether a foundation model refines the masks that ASA uses.
* **SAM 3** (Carion et al., 2025; ``facebook/sam3``), text prompts only ("iris", "sclera", "eyelid",
  "eyebrow", "caruncle"): no input from DeepLabV3, an independent segmenter.

Both give one binary mask per class on the native crop (240 x 160); :func:`combine` paints them into one
label map by priority (iris over caruncle over sclera over lid over brow; the rest is skin), and script 31
resizes it to model-input geometry and writes a mask file (``seg_masks.save_mask_file``).

The models come from the Hugging Face hub through ``transformers`` (>= 4.57 for SAM 3) and run where the
images are: no image is sent to any service. ``facebook/sam3`` is gated on the hub (accept its licence,
then give a token). torch only, never TensorFlow in the same process.
"""
import numpy as np
from scipy import ndimage

SAM2_MODEL = "facebook/sam2.1-hiera-large"
SAM3_MODEL = "facebook/sam3"
DEFAULT_PRIORITY = ("iris", "caruncle", "sclera", "lid", "brow")     # first wins where masks overlap; rest = skin
DEFAULT_PHRASES = {"iris": ("iris",), "sclera": ("sclera",), "lid": ("eyelid",), "brow": ("eyebrow",),
                   "caruncle": ("caruncle",)}
BACKGROUND = "skin"


def parse_phrases(spec):
    """``"iris=iris;sclera=sclera|white of the eye;lid=eyelid"`` -> {class: (phrase, ...)}."""
    out = {}
    for part in filter(None, (p.strip() for p in str(spec).split(";"))):
        cls, sep, phrases = part.partition("=")
        if not sep or not cls.strip() or not phrases.strip():
            raise ValueError(f"phrase spec {part!r}: expected CLASS=phrase[|phrase...]")
        out[cls.strip()] = tuple(p.strip() for p in phrases.split("|") if p.strip())
    return out


def parse_priority(spec):
    return tuple(c.strip() for c in str(spec).split(",") if c.strip())


def interior_point(mask):
    """(x, y) of the pixel deepest inside *mask* (largest distance to its edge): a safe click for SAM."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        raise ValueError("empty mask")
    depth = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(depth)), depth.shape)
    return int(x), int(y)


def _pieces(mask, min_area):
    """Connected pieces of *mask* (8-connectivity) with at least *min_area* pixels, largest first."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    if n == 0:
        return []
    areas = ndimage.sum_labels(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    order = np.argsort(-areas, kind="stable")
    return [lab == (k + 1) for k in order if areas[k] >= min_area]


def class_prompts(labels, class_names, classes=DEFAULT_PRIORITY, min_area=20, max_points=2, max_negatives=3,
                  margin=2):
    """SAM prompts for each class present in a native-geometry label map.

    Parameters
    ----------
    labels : uint8 (H, W) label map (ids into *class_names*; 255 = unknown, ignored)
    classes : the classes to prompt (skin is never prompted: it is what no mask covers)
    min_area : pieces smaller than this (native pixels) are ignored; a class without a big enough piece
        gets no prompt (and so no mask)
    max_points : positive clicks, one inside each of the largest pieces (sclera usually has two)
    max_negatives : negative clicks, inside other prompted classes whose deepest point lies in the box
    margin : pixels added around the box (clipped to the image)

    Returns
    -------
    dict class -> {"box": [x0, y0, x1, y1], "points": [[x, y], ...], "labels": [1, ..., 0, ...]}
    """
    labels = np.asarray(labels)
    h, w = labels.shape
    pieces, points = {}, {}
    for cls in classes:
        if cls not in class_names:
            raise ValueError(f"class {cls!r} is not one of {list(class_names)}")
        found = _pieces(labels == class_names.index(cls), min_area)
        if found:
            pieces[cls] = found
            points[cls] = [interior_point(p) for p in found[:max_points]]
    prompts = {}
    for cls, found in pieces.items():
        ys, xs = np.nonzero(np.logical_or.reduce(found))
        box = [max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin),
               min(w - 1, int(xs.max()) + margin), min(h - 1, int(ys.max()) + margin)]
        negatives = []
        for other in pieces:
            if other == cls:
                continue
            x, y = points[other][0]
            if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                negatives.append([x, y])
        negatives = negatives[:max_negatives]
        prompts[cls] = {"box": box, "points": [list(p) for p in points[cls]] + negatives,
                        "labels": [1] * len(points[cls]) + [0] * len(negatives)}
    return prompts


def combine(class_masks, shape, class_names, priority=DEFAULT_PRIORITY, background=BACKGROUND):
    """One label map from per-class binary masks: *background* everywhere, then the classes painted from the
    lowest to the highest priority (so the first class of *priority* wins where masks overlap)."""
    out = np.full(shape, class_names.index(background), np.uint8)
    for cls in reversed(priority):
        if cls in class_masks:
            m = np.asarray(class_masks[cls], bool)
            if m.shape != tuple(shape):
                raise ValueError(f"{cls}: mask {m.shape}, image {tuple(shape)}")
            out[m] = class_names.index(cls)
    return out


def _device(device):
    import torch
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class Sam2Prompted:
    """SAM 2.1 on one image per call, one forward pass per prompted class (box + clicks, one mask each)."""

    def __init__(self, model, processor, device="auto", multimask=False):
        self.device = _device(device)
        self.model, self.processor, self.multimask = model.to(self.device).eval(), processor, multimask

    def segment(self, image, prompts):
        """image: RGB uint8 (H, W, 3); prompts: from :func:`class_prompts`.
        Returns ({class: bool (H, W)}, {class: SAM's predicted IoU of the chosen mask})."""
        import torch
        from PIL import Image
        pil = Image.fromarray(np.asarray(image, np.uint8))
        masks, scores = {}, {}
        for cls, p in prompts.items():
            inputs = self.processor(images=pil, input_boxes=[[p["box"]]], input_points=[[p["points"]]],
                                    input_labels=[[p["labels"]]], return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**inputs, multimask_output=self.multimask)
            pred = self.processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
            iou = out.iou_scores.float().cpu().numpy().reshape(-1)
            k = int(np.argmax(iou)) if self.multimask else 0
            masks[cls] = pred[0, k].numpy().astype(bool)
            scores[cls] = float(iou[k])
        return masks, scores


class Sam3Text:
    """SAM 3 with text prompts: per class the union of the instances scoring at least *threshold*,
    over the class's phrases."""

    def __init__(self, model, processor, device="auto", threshold=0.5, mask_threshold=0.5):
        self.device = _device(device)
        self.model, self.processor = model.to(self.device).eval(), processor
        self.threshold, self.mask_threshold = threshold, mask_threshold

    def segment(self, image, phrases):
        """image: RGB uint8 (H, W, 3); phrases: {class: (phrase, ...)}.
        Returns ({class: bool (H, W)}, {class: best instance score, NaN if none passed})."""
        import torch
        from PIL import Image
        pil = Image.fromarray(np.asarray(image, np.uint8))
        h, w = np.asarray(image).shape[:2]
        masks, scores = {}, {}
        for cls, texts in phrases.items():
            union, best = np.zeros((h, w), bool), float("nan")
            for text in texts:
                inputs = self.processor(images=pil, text=text, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    out = self.model(**inputs)
                res = self.processor.post_process_instance_segmentation(
                    out, threshold=self.threshold, mask_threshold=self.mask_threshold,
                    target_sizes=inputs.get("original_sizes").tolist())[0]
                inst = np.asarray(res["masks"].cpu().numpy() if hasattr(res["masks"], "cpu") else res["masks"])
                sc = np.asarray(res["scores"].float().cpu().numpy() if hasattr(res["scores"], "cpu")
                                else res["scores"], np.float64).reshape(-1)
                if len(sc):
                    union |= inst.reshape(len(sc), h, w).astype(bool).any(axis=0)
                    best = float(np.nanmax([best, sc.max()]))
            if union.any():
                masks[cls] = union
            scores[cls] = best
        return masks, scores


def load_sam2(model_id=SAM2_MODEL, device="auto", token=None, multimask=False):
    from transformers import Sam2Model, Sam2Processor
    model = Sam2Model.from_pretrained(model_id, token=token)
    return Sam2Prompted(model, Sam2Processor.from_pretrained(model_id, token=token), device, multimask)


def load_sam3(model_id=SAM3_MODEL, device="auto", token=None, threshold=0.5, mask_threshold=0.5):
    from transformers import Sam3Model, Sam3Processor
    model = Sam3Model.from_pretrained(model_id, token=token)
    return Sam3Text(model, Sam3Processor.from_pretrained(model_id, token=token), device, threshold, mask_threshold)
