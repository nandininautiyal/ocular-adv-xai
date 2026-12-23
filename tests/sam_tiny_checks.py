"""Real (tiny, random-weight) SAM 2.1 / SAM 3 checks for tests/test_sam_masks.py, run in a fresh process because
torch and TensorFlow cannot share one (the tests' conftest imports TensorFlow). Usage: sam_tiny_checks.py CHECK."""
import os
import sys
import tempfile

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(__file__))
import transformers  # noqa: E402

from src.xai import sam_masks as samm  # noqa: E402
from src.xai import seg_masks as sm  # noqa: E402

CLASSES = list(sm.CLASS_NAMES)


def tiny_sam2():
    import torch
    torch.manual_seed(0)
    model = transformers.Sam2Model(transformers.Sam2Config())
    return samm.Sam2Prompted(model, transformers.Sam2Processor(image_processor=transformers.Sam2ImageProcessor()), "cpu")


def tiny_sam3(threshold=0.0):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    torch.manual_seed(0)
    cfg = transformers.Sam3Config(
        vision_config={"backbone_config": {"model_type": "sam3_vit_model", "hidden_size": 32, "intermediate_size": 64,
                                           "num_hidden_layers": 2, "num_attention_heads": 2, "image_size": 112,
                                           "patch_size": 14, "window_size": 4, "global_attn_indexes": [1],
                                           "pretrain_image_size": 112},
                       "fpn_hidden_size": 32, "backbone_feature_sizes": [[32, 32], [16, 16], [8, 8]]},
        text_config={"model_type": "clip_text_model", "vocab_size": 100, "hidden_size": 32, "intermediate_size": 64,
                     "projection_dim": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
                     "max_position_embeddings": 32, "bos_token_id": 2, "eos_token_id": 3, "pad_token_id": 0},
        geometry_encoder_config={"hidden_size": 32, "num_layers": 1, "num_attention_heads": 2, "intermediate_size": 64},
        detr_encoder_config={"hidden_size": 32, "num_layers": 1, "num_attention_heads": 2, "intermediate_size": 64},
        detr_decoder_config={"hidden_size": 32, "num_layers": 1, "num_attention_heads": 2, "intermediate_size": 64,
                             "num_queries": 8},
        mask_decoder_config={"hidden_size": 32, "num_attention_heads": 2})
    words = ["<pad>", "<unk>", "<s>", "</s>", "iris", "sclera", "eyelid", "eyebrow", "caruncle"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>")
    proc = transformers.Sam3Processor(image_processor=transformers.Sam3ImageProcessor(size={"height": 112, "width": 112}),
                                      tokenizer=tokenizer)
    return samm.Sam3Text(transformers.Sam3Model(cfg), proc, "cpu", threshold=threshold)


def _image(seed=0):
    return np.random.default_rng(seed).integers(0, 256, (160, 240, 3), dtype=np.uint8)


def eye(h=160, w=240, shift=0):
    lab = np.zeros((h, w), np.uint8)
    lab[15:35, 40:200] = CLASSES.index("brow")
    lab[55:70, 30:210] = CLASSES.index("lid")
    lab[75:115, 50 + shift:190 + shift] = CLASSES.index("sclera")
    lab[70:120, 100 + shift:140 + shift] = CLASSES.index("iris")
    lab[85:100, 35 + shift:50 + shift] = CLASSES.index("caruncle")
    return lab


def check_sam2():
    seg = tiny_sam2()
    prompts = samm.class_prompts(eye(), CLASSES)
    masks, scores = seg.segment(_image(), prompts)
    assert set(masks) == set(prompts)
    assert all(m.shape == (160, 240) and m.dtype == bool for m in masks.values())
    assert all(np.isfinite(s) for s in scores.values())
    seg.multimask = True
    masks3, _ = seg.segment(_image(), {"iris": prompts["iris"]})
    assert masks3["iris"].shape == (160, 240)


def check_sam3():
    seg = tiny_sam3(threshold=0.0)                            # random weights: keep every instance
    masks, scores = seg.segment(_image(), {"iris": ("iris",), "sclera": ("sclera", "eyelid")})
    assert set(scores) == {"iris", "sclera"} and masks
    assert all(m.shape == (160, 240) and m.dtype == bool for m in masks.values())
    seg.threshold = 1.1                                       # nothing passes: no mask
    masks, _ = seg.segment(_image(), {"iris": ("iris",)})
    assert masks == {}


def check_script31():
    import importlib.util
    from PIL import Image
    spec = importlib.util.spec_from_file_location("sam_31", os.path.join(REPO, "scripts", "31_sam_masks.py"))
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    with tempfile.TemporaryDirectory() as tmp:
        images, labels = os.path.join(tmp, "images"), os.path.join(tmp, "labels")
        os.makedirs(images)
        os.makedirs(labels)
        relpaths, learned = [], []
        for k in range(2):
            r = f"iPhone_office_short/Phase1_left_eye/{100 + k}/{100 + k}_{k}_l_c.png"
            Image.fromarray(_image(k)).save(os.path.join(images, sm.label_filename(r)))
            sm.write_label_png(os.path.join(labels, sm.label_filename(r)), eye(shift=k), colour=True)
            relpaths.append(r)
            learned.append(sm.to_model_geometry(eye(shift=k + 6)))
        sm.save_mask_file(os.path.join(tmp, "learned.npz"), relpaths, np.stack(learned))
        for method, extra, seg in (("sam2", ["--prompt-masks", os.path.join(tmp, "learned.npz")], tiny_sam2()),
                                   ("sam3", ["--threshold", "0"], tiny_sam3())):
            out = os.path.join(tmp, f"{method}.npz")
            script.main(["--method", method, "--labels-dir", labels, "--images-dir", images, "--out", out] + extra,
                        segmenter=seg)
            f = sm.load_mask_file(out)
            assert f["labels"].shape == (2, 256, 256) and f["meta"]["method"] == method
            assert f["meta"]["transformers"] == transformers.__version__


if __name__ == "__main__":
    check = sys.argv[1]
    {"sam2": check_sam2, "sam3": check_sam3, "script31": check_script31}[check]()
    print(f"OK {check}")
