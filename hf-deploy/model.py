"""
model.py
────────
EfficientNetV2-M backbone + custom classification head for Egyptian artifact
recognition.

Exports:
    build_model(num_classes, pretrained=True) → nn.Module
    freeze_backbone(model)
    unfreeze_backbone(model)
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_ckpt
from torchvision.models import efficientnet_v2_m, EfficientNet_V2_M_Weights


# ─────────────────────────────────────────────────────────────────────────────
# Custom Classification Head
# ─────────────────────────────────────────────────────────────────────────────

class ArtifactHead(nn.Module):
    """
    Three-layer MLP classification head.

    Architecture:
        in_features → Linear(512) → BN → ReLU → Dropout(0.4)
                    → Linear(256) → BN → ReLU → Dropout(0.3)
                    → Linear(num_classes)

    Note: Softmax is NOT applied here — it is applied at inference time
    (CrossEntropyLoss expects raw logits during training).
    """

    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.classifier = nn.Sequential(
            # Layer 1
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            # Layer 2
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            # Output
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


# ─────────────────────────────────────────────────────────────────────────────
# Model factory
# ─────────────────────────────────────────────────────────────────────────────

class EgyptianArtifactModel(nn.Module):
    """
    EfficientNetV2-M backbone with a custom artifact classification head.

    The backbone's global average pooling layer and all feature-extraction
    layers are kept intact; only the final classifier is replaced.
    """

    def __init__(self, num_classes: int, pretrained: bool = True):
        super().__init__()
        self._use_checkpointing = False

        weights = EfficientNet_V2_M_Weights.IMAGENET1K_V1 if pretrained else None
        base = efficientnet_v2_m(weights=weights)

        self.features = base.features
        self.avgpool  = base.avgpool

        in_features = base.classifier[-1].in_features   # 1280 for V2-M
        self.head    = ArtifactHead(in_features, num_classes)

    def enable_grad_checkpointing(self) -> None:
        """Enable gradient checkpointing on backbone blocks to save ~50% VRAM."""
        self._use_checkpointing = True
        print("✓ Gradient checkpointing enabled on backbone blocks")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._use_checkpointing and self.training:
            for block in self.features:
                x = grad_ckpt(block, x, use_reentrant=False)
        else:
            x = self.features(x)          # (B, C, H', W')
        x = self.avgpool(x)               # (B, C, 1, 1)
        x = torch.flatten(x, 1)           # (B, C)
        x = self.head(x)                  # (B, num_classes)
        return x

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass followed by softmax — use at inference time."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# Backbone freeze / unfreeze helpers
# ─────────────────────────────────────────────────────────────────────────────

def freeze_backbone(model: EgyptianArtifactModel) -> None:
    """Freeze all feature-extraction layers; only the head remains trainable."""
    for param in model.features.parameters():
        param.requires_grad = False
    # Confirm head is trainable
    for param in model.head.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"[freeze] Trainable params: {trainable:,} / {total:,}")


def unfreeze_backbone(model: EgyptianArtifactModel) -> None:
    """Unfreeze all parameters for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"[unfreeze] Trainable params: {trainable:,} / {total:,}")


# ─────────────────────────────────────────────────────────────────────────────
# Public factory
# ─────────────────────────────────────────────────────────────────────────────

def build_model(num_classes: int, pretrained: bool = True) -> EgyptianArtifactModel:
    """
    Instantiate the EgyptianArtifactModel.

    Parameters
    ----------
    num_classes : int
        Number of artifact classes (22 for the Egyptian dataset).
    pretrained : bool
        Whether to load ImageNet-pretrained weights for the backbone.

    Returns
    -------
    EgyptianArtifactModel
    """
    model = EgyptianArtifactModel(num_classes=num_classes, pretrained=pretrained)
    total = sum(p.numel() for p in model.parameters())
    print(f"Built EgyptianArtifactModel | Classes: {num_classes} | Params: {total:,}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model = build_model(num_classes=22)
    x     = torch.randn(2, 3, 384, 384)
    out   = model(x)
    print(f"Input : {x.shape}")
    print(f"Output: {out.shape}")   # Expected: torch.Size([2, 22])
    probs = model.predict_proba(x)
    print(f"Probs :\n{probs}")
