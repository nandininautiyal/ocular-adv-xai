"""
src/models/vit_convert.py

PyTorch side of the ViT, ResNet and Swin ports (no TensorFlow here): build the torch reference model of a preset
of ``src/models/vit.py``, ``src/models/resnet.py`` or ``src/models/swin.py``, fetch the real weights (RobustBench,
timm or torchvision), and export the ``state_dict`` as .npz for :func:`src.models.vit.load_vit_weights` (timm
keys), :func:`src.models.resnet.load_resnet_weights` (torchvision keys) or :func:`src.models.swin.load_swin_weights`
(timm keys).

``ConvBlock`` is copied from RobustBench (robustbench/model_zoo/architectures/convstem_models.py,
MIT licence, Copyright (c) 2020 Francesco Croce, Maksym Andriushchenko, Vikash Sehwag), which in turn
follows Singh, Croce & Hein (NeurIPS 2023), so that the tests can build the exact reference
architecture without installing RobustBench. Only the real weights need RobustBench.
"""

import numpy as np

SOURCES = {
    "robust": "robustbench:Singh2023Revisiting_ViT-S-ConvStem",   # preset vit_s_convstem
    "clean": "timm:deit_small_patch16_224",                       # preset vit_s_patch
    "robust_r50": "robustbench:Salman2020Do_R50",                  # preset resnet50 (l_inf 4/255, NeurIPS 2020)
    "clean_r50": "torchvision:resnet50",                           # preset resnet50 (IMAGENET1K_V1)
    "robust_swin": "robustbench:Liu2023Comprehensive_Swin-B",       # preset swin_b (ARES, l_inf 4/255)
    "clean_swin": "timm:swin_base_patch4_window7_224.ms_in1k",      # preset swin_b (ImageNet-1k only, as the robust)
}
PRESET_OF_SOURCE = {SOURCES["robust"]: "vit_s_convstem", SOURCES["clean"]: "vit_s_patch",
                    SOURCES["robust_r50"]: "resnet50", SOURCES["clean_r50"]: "resnet50",
                    SOURCES["robust_swin"]: "swin_b", SOURCES["clean_swin"]: "swin_b"}
RESNET_PRESETS = ("resnet50", "resnet_tiny_test")
SWIN_PRESETS = ("swin_b", "swin_tiny_test")


def family(preset):
    """"rn" for the ResNet presets of src/models/resnet.py, "swin" for src/models/swin.py, else "vit" (also the
    file prefix of 28)."""
    if preset in RESNET_PRESETS:
        return "rn"
    return "swin" if preset in SWIN_PRESETS else "vit"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _torch():
    try:
        import torch
        import timm  # noqa: F401
    except ImportError as e:                      # pragma: no cover
        raise SystemExit(f"PyTorch and timm are needed here ({e}); Kaggle has both preinstalled") from e
    return torch


def conv_block_class():
    """RobustBench's ConvBlock (ViT ConvStem), built lazily so importing this module needs no torch."""
    torch = _torch()
    nn, F = torch.nn, torch.nn.functional

    class LayerNorm(nn.Module):
        """Channels-first LayerNorm of the ConvStem (from ConvNeXt)."""

        def __init__(self, normalized_shape, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(normalized_shape))
            self.bias = nn.Parameter(torch.zeros(normalized_shape))
            self.eps = eps

        def forward(self, x):
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            return self.weight[:, None, None] * x + self.bias[:, None, None]

    class ConvBlock(nn.Module):
        def __init__(self, siz=48, end_siz=8, fin_dim=384):
            super().__init__()
            p = siz
            fin_dim = p * end_siz if fin_dim != 432 else 432
            self.stem = nn.Sequential(
                nn.Conv2d(3, p, kernel_size=3, stride=2, padding=1), LayerNorm(p), nn.GELU(),
                nn.Conv2d(p, p * 2, kernel_size=3, stride=2, padding=1), LayerNorm(p * 2), nn.GELU(),
                nn.Conv2d(p * 2, p * 4, kernel_size=3, stride=2, padding=1), LayerNorm(p * 4), nn.GELU(),
                nn.Conv2d(p * 4, p * 8, kernel_size=3, stride=2, padding=1), LayerNorm(p * 8), nn.GELU(),
                nn.Conv2d(p * 8, fin_dim, kernel_size=1, stride=1, padding=0))

        def forward(self, x):
            return self.stem(x)

    return ConvBlock


def torch_reference(preset, pretrained_timm=False):
    """torch model (WITHOUT input normalisation) of a vit.py preset, random weights unless *pretrained_timm*.

    Same module names as the RobustBench / timm models, so its ``state_dict`` keys are the keys
    ``load_vit_weights`` expects.
    """
    torch = _torch()
    if preset in SWIN_PRESETS:
        from timm.models.swin_transformer import SwinTransformer
        cfg = {"swin_b": dict(embed_dim=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32)),
               "swin_tiny_test": dict(embed_dim=32, depths=(2, 2, 2, 2), num_heads=(1, 2, 4, 8))}[preset]
        torch.manual_seed(0)
        model = SwinTransformer(img_size=224, patch_size=4, window_size=7,
                                num_classes=1000 if preset == "swin_b" else 10, **cfg)
        with torch.no_grad():                             # timm starts the bias tables near zero: make them count
            for name, param in model.named_parameters():
                if name.endswith("relative_position_bias_table"):
                    param.normal_(0, 0.5)
        return model.eval()
    if preset in RESNET_PRESETS:
        from torchvision.models import resnet50
        from torchvision.models.resnet import Bottleneck, ResNet
        torch.manual_seed(0)
        model = resnet50() if preset == "resnet50" else ResNet(Bottleneck, [1, 1, 1, 1])
        return model.eval()
    import timm
    from src.models.vit import VIT_PRESETS                 # plain dict; importing vit.py loads TensorFlow
    arch = VIT_PRESETS[preset]
    if preset in ("vit_s_convstem", "vit_s_patch"):
        model = timm.create_model("deit_small_patch16_224", pretrained=pretrained_timm and preset == "vit_s_patch")
    else:
        from timm.models.vision_transformer import VisionTransformer
        model = VisionTransformer(img_size=224, patch_size=arch["patch"], embed_dim=arch["dim"], depth=arch["depth"],
                                  num_heads=arch["heads"], mlp_ratio=arch["mlp_hidden"] / arch["dim"],
                                  num_classes=10)
    if arch["stem"] == "conv":
        model.patch_embed.proj = conv_block_class()(arch["stem_width"], end_siz=arch["dim"] // arch["stem_width"])
    torch.manual_seed(0)
    return model.eval()


def normalised(model):
    """``model`` behind ImageNet normalisation (what RobustBench returns; timm models get it here)."""
    torch = _torch()

    class Normalised(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
            self.model = inner

        def forward(self, x):
            return self.model((x - self.mean) / self.std)

    return Normalised(model).eval()


def fetch(source, model_dir="./rb_models"):
    """(torch model that takes [0, 1] NCHW images, preset) of a source in SOURCES.

    RobustBench downloads the checkpoint from Google Drive into *model_dir* (Kaggle: Internet on).
    """
    _torch()
    kind, name = source.split(":", 1)
    if kind == "robustbench":
        try:
            from robustbench.utils import load_model
        except ImportError as e:
            raise SystemExit("pip install git+https://github.com/RobustBench/robustbench.git") from e
        model = load_model(model_name=name, dataset="imagenet", threat_model="Linf", model_dir=model_dir).eval()
    elif kind == "timm":
        import timm
        model = normalised(timm.create_model(name, pretrained=True))
    elif kind == "torchvision":
        import torchvision
        model = normalised(getattr(torchvision.models, name)(weights="IMAGENET1K_V1").eval())
    else:
        raise ValueError(f"unknown source {source!r}")
    return model, PRESET_OF_SOURCE.get(source)


def export_state(model):
    """timm-style numpy state of a (possibly normalisation-wrapped) torch ViT; checks the normaliser.

    Strips the wrapper prefixes (``model.`` of RobustBench / :func:`normalised`, ``module.`` of
    DataParallel). A normaliser's buffers are checked against ImageNet's mean and std (vit.py hard-codes
    them) and dropped.
    """
    state = {}
    for key, value in model.state_dict().items():
        arr = value.detach().cpu().float().numpy()
        for prefix in ("module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key.split(".")[0] in ("normalize", "mean", "std") or key.startswith("normalize."):
            name = key.split(".")[-1]
            expected = IMAGENET_MEAN if name == "mean" else IMAGENET_STD
            if not np.allclose(arr.reshape(-1), expected, atol=1e-6):
                raise ValueError(f"normaliser {key} = {arr.reshape(-1)}, vit.py assumes ImageNet {expected}")
            continue
        if key.endswith("num_batches_tracked"):        # BatchNorm counter, not a weight
            continue
        state[key] = arr
    return state
