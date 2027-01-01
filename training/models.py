"""Teacher (LoRA-tuned ViT) and student (small network on RGB + high-pass residual).

Both take RGB in 0..1, so normalisation ships inside the exported model.
"""
import math
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

LOCAL = {  # pretrained files fetched once into training/weights
    "mobilenetv4_conv_medium": "mnv4_medium.safetensors",
    "mobilenetv4_conv_small": "mnv4_small.safetensors",
    "vit_small_patch16_dinov3.lvd1689m": "dinov3_small.safetensors",
    "vit_base_patch16_dinov3.lvd1689m": "dinov3_base.safetensors",
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def backbone(arch, pretrained, **kw):
    file = Path(__file__).parent / "weights" / LOCAL.get(arch, "-")
    if pretrained and file.exists():
        kw["pretrained_cfg_overlay"] = {"file": str(file)}
    return timm.create_model(arch, pretrained=pretrained, num_classes=0, **kw)


class Normalize(nn.Module):
    def __init__(self, mean=MEAN, std=STD):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        return (x - self.mean) / self.std


class ResidualInput(Normalize):
    """Append x - blur(x): generator and upsampling traces live mostly in high frequencies."""

    def __init__(self):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0])
        self.register_buffer("blur", (k[:, None] * k / 16).expand(3, 1, 3, 3).clone(), persistent=False)

    def forward(self, x):
        low = F.conv2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), self.blur, groups=3)
        return torch.cat([super().forward(x), ((x - low) * 10).clamp(-3, 3)], 1)


class Student(nn.Module):
    def __init__(self, arch="mobilenetv4_conv_medium", pretrained=False, teacher_dim=0, drop=0.2):
        super().__init__()
        self.pre = ResidualInput()
        self.net = backbone(arch, pretrained, in_chans=6)
        self.net.eval()
        if pretrained and "dinov3" in arch:
            # timm spreads the pretrained RGB filters over all six channels. These networks are tuned gently,
            # so they start from exactly what they know about RGB, and learn the residual from zero.
            first = next(m for m in self.net.modules() if isinstance(m, nn.Conv2d))
            with torch.no_grad():
                first.weight[:, :3] *= 2
                first.weight[:, 3:] = 0
        with torch.no_grad():
            dim = self.net(torch.zeros(1, 6, 224, 224)).shape[1]
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(dim, 1)
        self.proj = nn.Linear(dim, teacher_dim) if teacher_dim else None

    def forward(self, x):
        f = self.net(self.pre(x))
        return self.head(self.drop(f)).squeeze(1), f


class LoRA(nn.Module):
    def __init__(self, base, rank, alpha=16):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scale


class Teacher(nn.Module):
    """Frozen foundation ViT; only LoRA adapters, norms of the last layer and the head train."""

    def __init__(self, arch="vit_large_patch16_dinov3.lvd1689m", pretrained=True, rank=8, size=224):
        super().__init__()
        self.net = backbone(arch, pretrained, img_size=size)
        cfg = self.net.pretrained_cfg
        self.pre = Normalize(cfg.get("mean", MEAN), cfg.get("std", STD))
        self.net.requires_grad_(False)
        targets = [(n, m) for n, m in self.net.named_modules()
                   if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in ("qkv", "q_proj", "v_proj")]
        if not targets:
            raise ValueError(f"no attention projections found in {arch}")
        for name, layer in targets:
            parent, leaf = name.rsplit(".", 1)
            setattr(self.net.get_submodule(parent), leaf, LoRA(layer, rank))
        self.dim = self.net.num_features
        self.head = nn.Linear(self.dim, 1)

    def forward(self, x):
        f = self.net(self.pre(x))
        return self.head(f).squeeze(1), f

    def small_state(self):
        return {k: v for k, v in self.state_dict().items()
                if k.startswith("head.") or k.endswith((".a", ".b"))}


def consistency_loss(logit, n):
    """The edited half of the batch must give the same answer as the untouched half."""
    mild, hard = logit[:n].detach(), logit[n:]
    return F.binary_cross_entropy_with_logits(hard, torch.sigmoid(mild)) - \
        F.binary_cross_entropy_with_logits(mild, torch.sigmoid(mild))


def distill_loss(student, logit, feat, y, t_logit=None, t_feat=None, alpha=0.7, temp=2.0, beta=0.5):
    """(1-alpha) BCE on labels + alpha soft BCE against the teacher + beta (1 - cosine) on features.

    Where the teacher is wrong about an image, only the label counts, so its mistakes are not copied.
    """
    hard = F.binary_cross_entropy_with_logits(logit, y * 0.95 + 0.025, reduction="none")
    if t_logit is None:
        return hard.mean()
    soft = F.binary_cross_entropy_with_logits(logit / temp, torch.sigmoid(t_logit / temp), reduction="none")
    taught = (1 - alpha) * hard + alpha * temp ** 2 * soft
    if student.proj is not None:
        taught = taught + beta * (1 - F.cosine_similarity(student.proj(feat), t_feat, dim=1))
    return torch.where((t_logit > 0) == (y > 0.5), taught, hard).mean()


class Exported(nn.Module):
    """Calibrated probability that a crop is AI-generated."""

    def __init__(self, student, temperature=1.0):
        super().__init__()
        self.student, self.temperature = student, float(temperature)

    def forward(self, x):
        return torch.sigmoid(self.student(x)[0] / self.temperature)
