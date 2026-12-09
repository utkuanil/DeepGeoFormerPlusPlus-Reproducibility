"""PyTorch/timm reference implementation of the reported architecture.

This is a transparent RECONSTRUCTION from the manuscript, not recovered
historical experiment code and not a guarantee of identical model weights.
Requires timm; nothing is fetched unless pretrained=True is requested.
"""
from __future__ import annotations

import torch
from torch import nn

CLASSES = ("biotite", "bornite", "chrysocolla", "malachite", "muscovite", "pyrite", "quartz")

# Checkpoint for NEW REFERENCE RUNS ONLY, not an archival record of historical experiments.
REFERENCE_VIT_TIMM_ID = "vit_base_patch16_224.augreg_in21k_ft_in1k"

# Timm names are implementation/version dependent; verify the resolved name
# in your environment with `python -c 'import timm; print(timm.list_models())'`.
BASELINE_CANDIDATES = {
    "ResNet50": ["resnet50"],
    "DenseNet121": ["densenet121"],
    "InceptionV3": ["inception_v3"],
    "Xception": ["xception", "legacy_xception"],
    "MobileNetV2": ["mobilenetv2_100"],
    "EfficientNetB3": ["efficientnet_b3"],
    "ViT-B/16": [REFERENCE_VIT_TIMM_ID],
    "DeiT-Small": ["deit_small_patch16_224"],
    "DeiT-Base": ["deit_base_patch16_224"],
    "MobileViT-S": ["mobilevit_s"],
    "Swin-Tiny": ["swin_tiny_patch4_window7_224"],
    "EfficientNetV2-S": ["tf_efficientnetv2_s", "efficientnetv2_rw_s"],
    "ConvNeXt-Tiny": ["convnext_tiny"],
    "CoAtNet-0": ["coatnet_0_rw_224", "coatnet_0_224"],
    "MaxViT-Tiny": ["maxvit_tiny_tf_224"],
}


def _make_timm(candidates, image_size: int, pretrained: bool, num_classes: int):
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError("Install timm first: pip install -r requirements.txt") from exc
    installed = set(timm.list_models(pretrained=False))
    # Tagged timm checkpoint identifiers share a base model registration.
    # Never silently switch to another pretrained checkpoint variant.
    selected = next((name for name in candidates if name.split(".", 1)[0] in installed), None)
    if selected is None:
        raise ValueError(f"None of {candidates!r} are available with this timm version")
    kwargs = dict(pretrained=pretrained, num_classes=num_classes)
    # ViT and hierarchical token backbones normally require explicit image size.
    if selected.startswith(("vit_", "deit_")):
        kwargs['img_size'] = image_size
    return timm.create_model(selected, **kwargs), selected


class DeepGeoFormerReference(nn.Module):
    """EfficientNetB3 (1536) + ViT-B/16 (768) -> 2304 -> 512 -> 7.

    fusion: attention | se | concat | probability_average
    """
    def __init__(self, fusion: str = "attention", image_size: int = 256, pretrained: bool = True):
        super().__init__()
        if fusion not in {"attention", "se", "concat", "probability_average"}:
            raise ValueError(fusion)
        self.fusion = fusion
        self.cnn, self.cnn_name = _make_timm(["efficientnet_b3"], image_size, pretrained, 0)
        self.vit, self.vit_name = _make_timm([REFERENCE_VIT_TIMM_ID], image_size, pretrained, 0)
        expected_grid = image_size // 16
        expected_pos_tokens = expected_grid**2 + 1  # CLS token retained
        actual_pos_tokens = int(self.vit.pos_embed.shape[1])
        if image_size % 16 or actual_pos_tokens != expected_pos_tokens:
            raise RuntimeError(
                f"ViT positional embeddings not adapted as expected: "
                f"expected {expected_pos_tokens}, got {actual_pos_tokens}"
            )
        cnn_dim = self.cnn.num_features
        vit_dim = self.vit.num_features
        if (cnn_dim, vit_dim) != (1536, 768):
            raise RuntimeError(f"Expected backbone feature sizes (1536,768), received {(cnn_dim,vit_dim)}")
        self.project = nn.Sequential(nn.Linear(2304, 512), nn.ReLU(inplace=True))
        self.weight_layer = nn.Linear(512, 512)
        self.classifier = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.ReLU(inplace=True), nn.Dropout(0.2),
            nn.Linear(128, len(CLASSES)),
        )
        self.cnn_head = nn.Linear(1536, len(CLASSES))
        self.vit_head = nn.Linear(768, len(CLASSES))

    def freeze_backbones(self, freeze: bool):
        for backbone in (self.cnn, self.vit):
            for p in backbone.parameters():
                p.requires_grad = not freeze
            if freeze:
                backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and not any(p.requires_grad for p in self.cnn.parameters()):
            self.cnn.eval()
        if mode and not any(p.requires_grad for p in self.vit.parameters()):
            self.vit.eval()
        return self

    def forward(self, x):
        cnn_f = self.cnn(x)
        vit_f = self.vit(x)
        if cnn_f.ndim > 2:
            cnn_f = cnn_f.mean(tuple(range(2, cnn_f.ndim)))
        if vit_f.ndim > 2:
            vit_f = vit_f.mean(tuple(range(1, vit_f.ndim - 1)))
        if self.fusion == 'probability_average':
            # Average probabilities then return log-probabilities for NLLLoss.
            a = torch.softmax(self.cnn_head(cnn_f), dim=1)
            b = torch.softmax(self.vit_head(vit_f), dim=1)
            return torch.log(((a+b)/2).clamp_min(1e-12))
        features = self.project(torch.cat([cnn_f, vit_f], dim=1))
        if self.fusion == "attention":
            features = features * torch.softmax(self.weight_layer(features), dim=1)
        elif self.fusion == "se":
            features = features * torch.sigmoid(self.weight_layer(features))
        return self.classifier(features)


def make_model(name: str, image_size: int = 256, pretrained: bool = True, fusion: str = 'attention'):
    if name == 'DeepGeoFormer++':
        model = DeepGeoFormerReference(fusion=fusion, image_size=image_size, pretrained=pretrained)
        return model, {'model': name, 'cnn_timm_id': model.cnn_name, 'vit_timm_id': model.vit_name, 'fusion': fusion}
    if name not in BASELINE_CANDIDATES:
        raise ValueError(f"Unknown model {name!r}. Available models: {list(BASELINE_CANDIDATES)} + DeepGeoFormer++")
    model, selected = _make_timm(BASELINE_CANDIDATES[name], image_size, pretrained, len(CLASSES))
    return model, {'model': name, 'timm_id': selected}
