"""Standalone pure-PyTorch MAE-DFER (ACM MM 2023) inference module for Task 5.

Strictly isolated under `ie_demo_pilot/task5_visual_model_comparison/` so production
`affective/*` modules remain untouched until Task 5 review is approved.

Verified 1:1 against `sunlicai/MAE-DFER/modeling_finetune.py`, `kinetics.py`,
`functional.py`, `volume_transforms.py`, `preprocess/dfew.py`, and `logs/dfew.out`:
  - Architecture: `vit_base_dim512_no_depth_patch16_160`, depth=16, local_global
    attention (`lg_region_size=(2, 5, 10)`, `lg_first_attn_type='self'`,
    `lg_third_attn_type='cross'`, `lg_classify_token_type='region'`,
    `use_mean_pooling=True`, `num_classes=7`).
  - Input: 16 RGB frames resized bilinearly to 160x160, scaled to [0, 1],
    normalized with ImageNet mean/std -> tensor shape `(1, 3, 16, 160, 160)`.
  - Official 7-class order (DFEW / FERV39k):
    0: Happy -> joy, 1: Sad -> sadness, 2: Neutral -> neutral, 3: Angry -> anger,
    4: Surprise -> surprise, 5: Disgust -> disgust, 6: Fear -> fear.
"""

from __future__ import annotations

import hashlib
import time
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from affective.models import AffectLabel

DEFAULT_MAE_DFER_CKPT = Path(
    "/Users/appleg/.gemini/antigravity/brain/db74da2c-78c9-42d5-bac4-614933a5fa33/scratch/mae_dfer_ckpts/dfew_fold1.pth"
)

MAE_DFER_CLASSES: tuple[str, ...] = (
    "Happy",     # 0
    "Sad",       # 1
    "Neutral",   # 2
    "Angry",     # 3
    "Surprise",  # 4
    "Disgust",   # 5
    "Fear",      # 6
)

MAE_DFER_7_MAP: Mapping[str, AffectLabel] = {
    "Happy": AffectLabel.JOY,
    "Sad": AffectLabel.SADNESS,
    "Neutral": AffectLabel.NEUTRAL,
    "Angry": AffectLabel.ANGER,
    "Surprise": AffectLabel.SURPRISE,
    "Disgust": AffectLabel.DISGUST,
    "Fear": AffectLabel.FEAR,
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_2tuple(x: int | tuple[int, int]) -> tuple[int, int]:
    return x if isinstance(x, tuple) else (x, x)


class Mlp(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int | None = None,
        out_features: int | None = None,
        act_layer=nn.GELU,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class GeneralAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        context_dim: int | None = None,
        num_heads: int = 8,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        attn_head_dim: int | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = attn_head_dim if attn_head_dim is not None else (dim // num_heads)
        all_head_dim = head_dim * self.num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.q = nn.Linear(dim, all_head_dim, bias=False)
        self.kv = nn.Linear(dim if context_dim is None else context_dim, all_head_dim * 2, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(all_head_dim))
            self.v_bias = nn.Parameter(torch.zeros(all_head_dim))
        else:
            self.q_bias = None
            self.v_bias = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(all_head_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        B, T1, _ = x.shape
        q_bias, kv_bias = self.q_bias, None
        if self.q_bias is not None:
            kv_bias = torch.cat((torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        q = F.linear(input=x, weight=self.q.weight, bias=q_bias)
        q = q.reshape(B, T1, self.num_heads, -1).transpose(1, 2)
        kv = F.linear(input=x if context is None else context, weight=self.kv.weight, bias=kv_bias)
        _, T2, _ = kv.shape
        kv = kv.reshape(B, T2, 2, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, T1, -1)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class LGBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        qk_scale: float | None = None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        norm_layer=nn.LayerNorm,
        attn_head_dim: int | None = None,
        first_attn_type: str = "self",
        third_attn_type: str = "cross",
    ):
        super().__init__()
        self.first_attn_type = first_attn_type
        self.third_attn_type = third_attn_type

        self.first_attn_norm0 = norm_layer(dim)
        if self.first_attn_type == "cross":
            self.first_attn_norm1 = norm_layer(dim)
        self.first_attn = GeneralAttention(
            dim=dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, attn_head_dim=attn_head_dim,
        )

        self.second_attn_norm0 = norm_layer(dim)
        self.second_attn = GeneralAttention(
            dim=dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, attn_head_dim=attn_head_dim,
        )

        self.third_attn_norm0 = norm_layer(dim)
        if self.third_attn_type == "cross":
            self.third_attn_norm1 = norm_layer(dim)
        self.third_attn = GeneralAttention(
            dim=dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, attn_head_dim=attn_head_dim,
        )

        self.drop_path = nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=nn.GELU, drop=drop)

    def forward(self, x: torch.Tensor, b: int) -> torch.Tensor:
        bn, s_total, c = x.shape
        n = bn // b

        if self.first_attn_type == "self":
            x = x + self.drop_path(self.first_attn(self.first_attn_norm0(x)))
        else:
            x0 = x[:, :1] + self.drop_path(
                self.first_attn(self.first_attn_norm0(x[:, :1]), context=self.first_attn_norm1(x[:, 1:]))
            )
            x = torch.cat([x0, x[:, 1:]], dim=1)

        messenger_tokens = x[:, 0].reshape(b, n, c)
        messenger_tokens = messenger_tokens + self.drop_path(
            self.second_attn(self.second_attn_norm0(messenger_tokens))
        )
        x0_updated = messenger_tokens.reshape(bn, 1, c)

        if self.third_attn_type == "self":
            x = torch.cat([x0_updated, x[:, 1:]], dim=1)
            x = x + self.drop_path(self.third_attn(self.third_attn_norm0(x)))
        else:
            s_local = s_total - 1
            local_tokens = x[:, 1:].reshape(b, n * s_local, c)
            local_tokens = local_tokens + self.drop_path(
                self.third_attn(
                    self.third_attn_norm0(local_tokens),
                    context=self.third_attn_norm1(messenger_tokens),
                )
            )
            x_local_updated = local_tokens.reshape(bn, s_local, c)
            x = torch.cat([x0_updated, x_local_updated], dim=1)

        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    def __init__(
        self,
        img_size: int = 160,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 512,
        num_frames: int = 16,
        tubelet_size: int = 2,
    ):
        super().__init__()
        img_size_2 = _to_2tuple(img_size)
        patch_size_2 = _to_2tuple(patch_size)
        self.tubelet_size = int(tubelet_size)
        self.img_size = img_size_2
        self.patch_size = patch_size_2
        self.num_patches = (
            (img_size_2[1] // patch_size_2[1])
            * (img_size_2[0] // patch_size_2[0])
            * (num_frames // self.tubelet_size)
        )
        self.input_token_size = (
            num_frames // self.tubelet_size,
            img_size_2[0] // patch_size_2[0],
            img_size_2[1] // patch_size_2[1],
        )
        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(self.tubelet_size, patch_size_2[0], patch_size_2[1]),
            stride=(self.tubelet_size, patch_size_2[0], patch_size_2[1]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, _, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], (
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        )
        return self.proj(x).flatten(2).transpose(1, 2)


def get_sinusoid_encoding_table(n_position: int, d_hid: int) -> torch.Tensor:
    def get_position_angle_vec(position: int) -> list[float]:
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)], dtype=np.float64)
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.tensor(sinusoid_table, dtype=torch.float32).unsqueeze(0)


def partition_regions_pure_torch(
    x: torch.Tensor, nt: int, t: int, nh: int, h: int, nw: int, w: int
) -> torch.Tensor:
    """Exact pure-PyTorch equivalent of `rearrange(x, 'b (nt t nh h nw w) c -> b (nt nh nw) (t h w) c')`."""
    b, _, c = x.shape
    x = x.reshape(b, nt, t, nh, h, nw, w, c)
    x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
    return x.reshape(b, nt * nh * nw, t * h * w, c)


class MAEDFERModel(nn.Module):
    def __init__(
        self,
        img_size: int = 160,
        patch_size: int = 16,
        in_chans: int = 3,
        num_classes: int = 7,
        embed_dim: int = 512,
        depth: int = 16,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        all_frames: int = 16,
        tubelet_size: int = 2,
        use_mean_pooling: bool = True,
        lg_region_size: tuple[int, int, int] = (2, 5, 10),
        lg_first_attn_type: str = "self",
        lg_third_attn_type: str = "cross",
        lg_classify_token_type: str = "region",
    ):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.tubelet_size = tubelet_size
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans,
            embed_dim=embed_dim, num_frames=all_frames, tubelet_size=tubelet_size,
        )
        self.pos_embed = get_sinusoid_encoding_table(self.patch_embed.num_patches, embed_dim)
        self.pos_drop = nn.Dropout(p=0.0)

        self.blocks = nn.ModuleList([
            LGBlock(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                norm_layer=norm_layer, first_attn_type=lg_first_attn_type, third_attn_type=lg_third_attn_type,
            )
            for _ in range(depth)
        ])

        self.lg_region_size = lg_region_size
        self.lg_num_region_size = [i // j for i, j in zip(self.patch_embed.input_token_size, lg_region_size)]
        num_regions = self.lg_num_region_size[0] * self.lg_num_region_size[1] * self.lg_num_region_size[2]
        self.lg_region_tokens = nn.Parameter(torch.zeros(num_regions, embed_dim))
        self.lg_classify_token_type = lg_classify_token_type

        self.norm = nn.Identity() if use_mean_pooling else norm_layer(embed_dim)
        self.fc_norm = norm_layer(embed_dim) if use_mean_pooling else None
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        B = x.size(0)
        x = x + self.pos_embed.expand(B, -1, -1).to(device=x.device, dtype=x.dtype)
        x = self.pos_drop(x)

        nt, t = self.lg_num_region_size[0], self.lg_region_size[0]
        nh, h = self.lg_num_region_size[1], self.lg_region_size[1]
        nw, w = self.lg_num_region_size[2], self.lg_region_size[2]
        n_regions = nt * nh * nw

        x = partition_regions_pure_torch(x, nt=nt, t=t, nh=nh, h=h, nw=nw, w=w)
        region_tokens = self.lg_region_tokens.unsqueeze(0).unsqueeze(2).expand(B, -1, 1, -1)
        x = torch.cat([region_tokens, x], dim=2)
        s_total = x.size(2)
        x = x.reshape(B * n_regions, s_total, self.embed_dim)

        for blk in self.blocks:
            x = blk(x, B)

        x = x.reshape(B, n_regions, s_total, self.embed_dim)
        if self.lg_classify_token_type == "region":
            x = x[:, :, 0]
        elif self.lg_classify_token_type == "org":
            x = x[:, :, 1:].reshape(B, n_regions * (s_total - 1), self.embed_dim)
        else:
            x = x.reshape(B, n_regions * s_total, self.embed_dim)

        x = self.norm(x)
        if self.fc_norm is not None:
            return self.fc_norm(x.mean(1))
        return x[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def preprocess_bgr_crops_to_mae_dfer(bgr_crops: Sequence[np.ndarray], img_size: int = 160) -> torch.Tensor:
    """Convert 16 OpenCV BGR face crops into `(1, 3, 16, 160, 160)` RGB ImageNet-normalized float32 tensor."""
    if len(bgr_crops) != 16:
        raise ValueError(f"MAE-DFER requires exactly 16 frames, got {len(bgr_crops)}")
    frames_rgb = []
    for crop in bgr_crops:
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        frames_rgb.append(arr)
    clip = np.stack(frames_rgb, axis=0).transpose(3, 0, 1, 2)
    return torch.from_numpy(np.ascontiguousarray(clip)).unsqueeze(0)


def fill_missing_face_crops_nearest(
    crops_or_none: Sequence[np.ndarray | None],
) -> tuple[list[np.ndarray] | None, list[int], dict[int, int]]:
    """Fill missing face crops using nearest valid frame index (tie-break: earlier frame).

    Returns:
        (filled_crops_or_None, missing_slot_indices, fill_map_slot_to_source_slot)
    """
    valid_slots = [i for i, c in enumerate(crops_or_none) if c is not None]
    missing_slots = [i for i, c in enumerate(crops_or_none) if c is None]
    if not valid_slots:
        return None, missing_slots, {}
    fill_map: dict[int, int] = {}
    filled: list[np.ndarray] = []
    for i, c in enumerate(crops_or_none):
        if c is not None:
            filled.append(c)
        else:
            best_src = min(valid_slots, key=lambda v: (abs(v - i), v))
            fill_map[i] = best_src
            src_crop = crops_or_none[best_src]
            assert src_crop is not None
            filled.append(src_crop)
    return filled, missing_slots, fill_map


class MAEDFERPredictor:
    """MPS fp32 (strictly verified) inference wrapper for MAE-DFER DFEW Fold 1."""

    def __init__(
        self,
        ckpt_path: Path = DEFAULT_MAE_DFER_CKPT,
        device: str = "mps",
        require_mps: bool = True,
    ) -> None:
        self.ckpt_path = Path(ckpt_path)
        if not self.ckpt_path.is_file():
            raise FileNotFoundError(f"MAE-DFER checkpoint not found: {self.ckpt_path}")

        if device == "mps":
            if not torch.backends.mps.is_available():
                if require_mps:
                    raise RuntimeError("MPS requested (require_mps=True) but torch.backends.mps.is_available() is False")
                device = "cpu"
        self.device_str = device
        self.device = torch.device(device)

        t0 = time.perf_counter()
        raw_ckpt = torch.load(str(self.ckpt_path), map_location="cpu", weights_only=False)
        state_dict = raw_ckpt["model"] if isinstance(raw_ckpt, dict) and "model" in raw_ckpt else raw_ckpt
        cleaned_sd = {
            (k[len("module."):] if k.startswith("module.") else k): v
            for k, v in state_dict.items()
        }
        self.model = MAEDFERModel()
        incompat = self.model.load_state_dict(cleaned_sd, strict=True)
        assert not incompat.missing_keys and not incompat.unexpected_keys
        self.model.to(device=self.device, dtype=torch.float32)
        self.model.eval()
        self.load_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.total_params = sum(p.numel() for p in self.model.parameters())
        self.state_dict_tensor_count = len(cleaned_sd)

    def warmup(self, steps: int = 2) -> None:
        dummy = torch.zeros((1, 3, 16, 160, 160), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            for _ in range(steps):
                _ = self.model(dummy)
                if self.device_str == "mps":
                    torch.mps.synchronize()

    def predict_from_bgr_crops(self, bgr_crops: Sequence[np.ndarray]) -> dict[str, Any]:
        """Run preprocessing + pure model forward (timed separately) on 16 BGR face crops."""
        t_prep0 = time.perf_counter()
        inp = preprocess_bgr_crops_to_mae_dfer(bgr_crops, img_size=160)
        preprocess_ms = (time.perf_counter() - t_prep0) * 1000.0

        x = inp.to(device=self.device, dtype=torch.float32)
        if self.device_str == "mps":
            torch.mps.synchronize()
        t_fwd0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(x)
            if self.device_str == "mps":
                torch.mps.synchronize()
        forward_ms = (time.perf_counter() - t_fwd0) * 1000.0

        logits_cpu = logits.detach().to(device="cpu", dtype=torch.float32)[0]
        if not torch.isfinite(logits_cpu).all().item():
            raise ValueError(f"Non-finite MAE-DFER logits: {logits_cpu.tolist()}")

        probs = F.softmax(logits_cpu, dim=-1).numpy()
        raw_scores = {cls: float(probs[i]) for i, cls in enumerate(MAE_DFER_CLASSES)}
        mapped_scores = {MAE_DFER_7_MAP[cls]: float(probs[i]) for i, cls in enumerate(MAE_DFER_CLASSES)}

        return {
            "logits": [float(v) for v in logits_cpu.tolist()],
            "raw_scores": raw_scores,
            "mapped_scores": mapped_scores,
            "preprocess_ms": round(preprocess_ms, 3),
            "model_forward_ms": round(forward_ms, 3),
        }
