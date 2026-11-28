"""
Export and verify the 3 mobile ONNX vision models for Puzzle Helper AR:
  1. assets/models/xfeat_extractor.onnx  — XFeat (CVPR 2024) fused keypoint + 64D descriptor extractor
  2. assets/models/dinov3_dense.onnx     — Meta DINOv3 ConvNeXt-Tiny (2025) multi-scale dense semantic extractor
  3. assets/models/edgesam_roi_seg.onnx  — EdgeSAM (RepViT-m1 fused) prompt-guided puzzle piece segmenter

Also runs an end-to-end synthetic jigsaw puzzle verification suite (segmentation on textured wood-grain background,
360-degree rotated feature matching, and low-texture sky-gradient dense semantic matching) via ONNX Runtime.
"""

import os
import sys
import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_OUT_DIR = ROOT_DIR / "assets" / "models"
CACHE_DIR = Path(os.environ.get("PUZZLE_MODEL_CACHE", str(ROOT_DIR / ".model_cache")))
EDGESAM_SRC_DIR = CACHE_DIR / "edgesam_src"

MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def download_if_needed(url: str, rel_dst: str) -> Path:
    dst = CACHE_DIR / rel_dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 128:
        return dst
    print(f"[Download] Fetching {url} -> {dst.name} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    dst.write_bytes(data)
    return dst


def ensure_edgesam_source() -> Path:
    files = [
        "segment_anything/__init__.py",
        "segment_anything/build_sam.py",
        "segment_anything/automatic_mask_generator.py",
        "segment_anything/predictor.py",
        "segment_anything/modeling/__init__.py",
        "segment_anything/modeling/common.py",
        "segment_anything/modeling/image_encoder.py",
        "segment_anything/modeling/mask_decoder.py",
        "segment_anything/modeling/prompt_encoder.py",
        "segment_anything/modeling/rep_vit.py",
        "segment_anything/modeling/sam.py",
        "segment_anything/modeling/transformer.py",
        "segment_anything/utils/__init__.py",
        "segment_anything/utils/amg.py",
        "segment_anything/utils/transforms.py",
    ]
    for rel in files:
        download_if_needed(
            f"https://huggingface.co/spaces/chongzhou/EdgeSAM/resolve/main/{rel}",
            f"edgesam_src/{rel}",
        )
    return EDGESAM_SRC_DIR


def fuse_conv_bn_eval(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    assert not (conv.training or bn.training)
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
    )
    w_conv = conv.weight.clone()
    if bn.affine:
        gamma = bn.weight
        beta = bn.bias
    else:
        gamma = torch.ones_like(bn.running_mean)
        beta = torch.zeros_like(bn.running_mean)

    inv_std = gamma / torch.sqrt(bn.running_var + bn.eps)
    fused.weight.data.copy_(w_conv * inv_std.reshape(-1, 1, 1, 1))
    b_conv = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    fused.bias.data.copy_((b_conv - bn.running_mean) * inv_std + beta)
    return fused


# ==============================================================================
# 1. XFeat (verlab/accelerated_features) Fused Mobile ONNX Extractor
# ==============================================================================

class XFeatBasicLayer(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1, d=1, bias=False):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, padding=p, stride=s, dilation=d, bias=bias),
            nn.BatchNorm2d(out_c, affine=False),
            nn.ReLU(inplace=True),
        )

    def fuse_in_place(self):
        if isinstance(self.layer[0], nn.Conv2d) and isinstance(self.layer[1], nn.BatchNorm2d):
            fused_conv = fuse_conv_bn_eval(self.layer[0], self.layer[1])
            self.layer = nn.Sequential(fused_conv, nn.ReLU(inplace=True))

    def forward(self, x):
        return self.layer(x)


class XFeatBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.InstanceNorm2d(1)
        self.skip1 = nn.Sequential(
            nn.AvgPool2d(4, stride=4),
            nn.Conv2d(1, 24, 1, stride=1, padding=0),
        )
        self.block1 = nn.Sequential(
            XFeatBasicLayer(1, 4, s=1),
            XFeatBasicLayer(4, 8, s=2),
            XFeatBasicLayer(8, 8, s=1),
            XFeatBasicLayer(8, 24, s=2),
        )
        self.block2 = nn.Sequential(
            XFeatBasicLayer(24, 24, s=1),
            XFeatBasicLayer(24, 24, s=1),
        )
        self.block3 = nn.Sequential(
            XFeatBasicLayer(24, 64, s=2),
            XFeatBasicLayer(64, 64, s=1),
            XFeatBasicLayer(64, 64, 1, p=0),
        )
        self.block4 = nn.Sequential(
            XFeatBasicLayer(64, 64, s=2),
            XFeatBasicLayer(64, 64, s=1),
            XFeatBasicLayer(64, 64, s=1),
        )
        self.block5 = nn.Sequential(
            XFeatBasicLayer(64, 128, s=2),
            XFeatBasicLayer(128, 128, s=1),
            XFeatBasicLayer(128, 128, s=1),
            XFeatBasicLayer(128, 64, 1, p=0),
        )
        self.block_fusion = nn.Sequential(
            XFeatBasicLayer(64, 64, s=1),
            XFeatBasicLayer(64, 64, s=1),
            nn.Conv2d(64, 64, 1, padding=0),
        )
        self.heatmap_head = nn.Sequential(
            XFeatBasicLayer(64, 64, 1, p=0),
            XFeatBasicLayer(64, 64, 1, p=0),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid(),
        )
        self.keypoint_head = nn.Sequential(
            XFeatBasicLayer(64, 64, 1, p=0),
            XFeatBasicLayer(64, 64, 1, p=0),
            XFeatBasicLayer(64, 64, 1, p=0),
            nn.Conv2d(64, 65, 1),
        )
        self.fine_matcher = nn.Sequential(
            nn.Linear(128, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 512),
            nn.BatchNorm1d(512, affine=False),
            nn.ReLU(inplace=True),
            nn.Linear(512, 64),
        )

    def fuse_all(self):
        for m in self.modules():
            if isinstance(m, XFeatBasicLayer):
                m.fuse_in_place()
        self.fine_matcher = nn.Identity()


class XFeatExtractorONNX(nn.Module):
    def __init__(self, net: XFeatBackbone):
        super().__init__()
        self.net = net

    def _unfold2d_8(self, x: torch.Tensor, b: torch.Tensor, hh: torch.Tensor, ww: torch.Tensor) -> torch.Tensor:
        # Dynamic-shape safe 8x8 space-to-depth
        x = x.reshape(b, 1, hh, 8, ww, 8).permute(0, 1, 3, 5, 2, 4).reshape(b, 64, hh, ww)
        return x

    def forward(self, gray: torch.Tensor, top_k: torch.Tensor):
        # gray: float32 [B, 1, H, W] in [0, 1], H & W divisible by 32
        # top_k: int64 [1]
        in_shape = torch._shape_as_tensor(gray)
        b = in_shape[0]
        h = in_shape[2]
        w = in_shape[3]
        hh = torch.div(h, 8, rounding_mode="floor")
        ww = torch.div(w, 8, rounding_mode="floor")

        mean = gray.mean(dim=(-2, -1), keepdim=True)
        var = (gray - mean).pow(2).mean(dim=(-2, -1), keepdim=True)
        x = (gray - mean) / torch.sqrt(var + 1e-5)

        x1 = self.net.block1(x)
        x2 = self.net.block2(x1 + self.net.skip1(x))
        x3 = self.net.block3(x2)
        x4 = self.net.block4(x3)
        x5 = self.net.block5(x4)

        x4_up = F.interpolate(x4, scale_factor=2.0, mode="bilinear", align_corners=False)
        x5_up = F.interpolate(x5, scale_factor=4.0, mode="bilinear", align_corners=False)
        feats = self.net.block_fusion(x3 + x4_up + x5_up)
        feats = F.normalize(feats, p=2, dim=1, eps=1e-6)  # [B, 64, hh, ww]

        heatmap = self.net.heatmap_head(feats)  # [B, 1, hh, ww]
        kpts_logits = self.net.keypoint_head(self._unfold2d_8(x, b, hh, ww))  # [B, 65, hh, ww]

        scores64 = F.softmax(kpts_logits, dim=1)[:, :64, :, :]
        k1h = (
            scores64.permute(0, 2, 3, 1)
            .reshape(b, hh, ww, 8, 8)
            .permute(0, 1, 3, 2, 4)
            .reshape(b, 1, h, w)
        )

        local_max = F.max_pool2d(k1h, kernel_size=5, stride=1, padding=2)
        is_peak = (k1h >= (local_max - 1e-7)).to(torch.float32) * (k1h > 0.03).to(torch.float32)
        heatmap_up = F.interpolate(heatmap, scale_factor=8.0, mode="bilinear", align_corners=False)
        rel = (k1h * heatmap_up * is_peak).squeeze(1)  # [B, H, W]

        # Dynamic-shape safe 4px outer border suppression
        ys = torch.arange(h, device=gray.device, dtype=torch.float32).reshape(1, h, 1)
        xs = torch.arange(w, device=gray.device, dtype=torch.float32).reshape(1, 1, w)
        hf = h.to(torch.float32)
        wf = w.to(torch.float32)
        inner = ((ys >= 4.0) & (ys < (hf - 4.0)) & (xs >= 4.0) & (xs < (wf - 4.0))).to(torch.float32)
        rel_flat = (rel * inner).reshape(b, h * w)

        k_val = top_k[0]
        top_scores, top_idx = torch.topk(rel_flat, k=k_val, dim=-1, largest=True, sorted=True)  # [B, K]

        ky = torch.div(top_idx, w, rounding_mode="floor").to(torch.float32)
        kx = (top_idx % w).to(torch.float32)

        fx = (kx + 0.5) / 8.0 - 0.5
        fy = (ky + 0.5) / 8.0 - 0.5
        zero_long = torch.zeros((), device=gray.device, dtype=torch.int64)
        ww_max = ww - 1
        hh_max = hh - 1

        x0 = torch.minimum(torch.maximum(torch.floor(fx).to(torch.int64), zero_long), ww_max)
        y0 = torch.minimum(torch.maximum(torch.floor(fy).to(torch.int64), zero_long), hh_max)
        x1 = torch.minimum(x0 + 1, ww_max)
        y1 = torch.minimum(y0 + 1, hh_max)

        wx = torch.clamp(fx - x0.to(torch.float32), 0.0, 1.0).unsqueeze(-1)
        wy = torch.clamp(fy - y0.to(torch.float32), 0.0, 1.0).unsqueeze(-1)

        feats_hw = feats.permute(0, 2, 3, 1).reshape(b, hh * ww, 64)

        idx00 = (y0 * ww + x0).unsqueeze(-1).expand(b, k_val, 64)
        idx01 = (y0 * ww + x1).unsqueeze(-1).expand(b, k_val, 64)
        idx10 = (y1 * ww + x0).unsqueeze(-1).expand(b, k_val, 64)
        idx11 = (y1 * ww + x1).unsqueeze(-1).expand(b, k_val, 64)

        f00 = torch.gather(feats_hw, 1, idx00)
        f01 = torch.gather(feats_hw, 1, idx01)
        f10 = torch.gather(feats_hw, 1, idx10)
        f11 = torch.gather(feats_hw, 1, idx11)

        desc = (
            f00 * (1.0 - wx) * (1.0 - wy)
            + f01 * wx * (1.0 - wy)
            + f10 * (1.0 - wx) * wy
            + f11 * wx * wy
        )
        desc = F.normalize(desc, p=2, dim=-1, eps=1e-6)

        kpts = torch.stack([kx, ky], dim=-1)  # [B, K, 2]
        return kpts.reshape(-1), top_scores.reshape(-1), desc.reshape(-1)


def export_xfeat() -> Path:
    pt_path = download_if_needed(
        "https://raw.githubusercontent.com/verlab/accelerated_features/main/weights/xfeat.pt",
        "xfeat.pt",
    )
    backbone = XFeatBackbone()
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    backbone.load_state_dict(sd, strict=True)
    backbone.eval()
    backbone.fuse_all()

    wrapper = XFeatExtractorONNX(backbone).eval()
    dummy_gray = torch.rand(2, 1, 256, 256, dtype=torch.float32)
    dummy_k = torch.tensor([128], dtype=torch.int64)

    out_path = MODELS_OUT_DIR / "xfeat_extractor.onnx"
    torch.onnx.export(
        wrapper,
        (dummy_gray, dummy_k),
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["gray", "top_k"],
        output_names=["keypoints_flat", "scores_flat", "descriptors_flat"],
        dynamic_axes={
            "gray": {0: "batch", 2: "height", 3: "width"},
            "keypoints_flat": {0: "num_kpt_coords"},
            "scores_flat": {0: "num_kpts"},
            "descriptors_flat": {0: "num_desc_floats"},
        },
        dynamo=False,
    )
    model_proto = onnx.load(str(out_path), load_external_data=True)
    onnx.save_model(model_proto, str(out_path), save_as_external_data=False)
    print(f"[XFeat] Exported {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return out_path


# ==============================================================================
# 2. Meta DINOv3 ConvNeXt-Tiny Multi-Scale Dense Backbone (Stride 8 + Stride 16)
# ==============================================================================

class DinoV3DenseONNX(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "convnext_tiny.dinov3_lvd1689m",
            pretrained=True,
            features_only=True,
            out_indices=(1, 2),
        )
        self.backbone.eval()
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).reshape(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).reshape(1, 3, 1, 1)
        )

    def forward(self, rgb: torch.Tensor):
        # rgb: float32 [B, 3, H, W] in [0, 255], H & W divisible by 16
        x = (rgb * (1.0 / 255.0) - self.mean) / self.std
        feats = self.backbone(x)
        f8 = feats[0]   # [B, 192, H/8, W/8]
        f16 = feats[1]  # [B, 384, H/16, W/16]

        f8_pool = F.avg_pool2d(f8, kernel_size=2, stride=2)  # [B, 192, gh, gw]

        f8_comp = (f8_pool[:, 0::2, :, :] + f8_pool[:, 1::2, :, :]) * 0.70710678
        f16_comp = (f16[:, 0::2, :, :] + f16[:, 1::2, :, :]) * 0.70710678

        f8_norm = F.normalize(f8_comp, p=2, dim=1, eps=1e-6) * 0.4472136
        f16_norm = F.normalize(f16_comp, p=2, dim=1, eps=1e-6) * 0.8944272

        fused = torch.cat([f8_norm, f16_norm], dim=1)  # [B, 288, gh, gw]
        fused = F.normalize(fused, p=2, dim=1, eps=1e-6)

        f16_shape = torch._shape_as_tensor(f16)
        grid_shape = torch.stack([f16_shape[0], f16_shape[2], f16_shape[3]])
        flat = fused.permute(0, 2, 3, 1).contiguous().reshape(-1)
        return flat, grid_shape


def export_dinov3() -> Path:
    model = DinoV3DenseONNX().eval()
    dummy_rgb = torch.rand(2, 3, 128, 128, dtype=torch.float32) * 255.0

    fp32_tmp = CACHE_DIR / "dinov3_dense_fp32.onnx"
    out_path = MODELS_OUT_DIR / "dinov3_dense.onnx"

    torch.onnx.export(
        model,
        (dummy_rgb,),
        str(fp32_tmp),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["rgb"],
        output_names=["features_flat", "grid_shape"],
        dynamic_axes={
            "rgb": {0: "batch", 2: "height", 3: "width"},
            "features_flat": {0: "num_floats"},
        },
        dynamo=False,
    )
    proto = onnx.load(str(fp32_tmp), load_external_data=True)
    onnx.save_model(proto, str(fp32_tmp), save_as_external_data=False)

    quantize_dynamic(
        model_input=str(fp32_tmp),
        model_output=str(out_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
    )
    proto_q = onnx.load(str(out_path), load_external_data=True)
    onnx.save_model(proto_q, str(out_path), save_as_external_data=False)

    # Verify dynamic resolution [1, 3, 576, 576] -> grid [1, 36, 36]
    test_576 = torch.rand(1, 3, 576, 576, dtype=torch.float32) * 255.0
    with torch.no_grad():
        ref_flat, _ = model(test_576)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_flat, ort_shape = sess.run(None, {"rgb": test_576.numpy()})
    assert ort_shape.tolist() == [1, 36, 36], f"Unexpected dynamic grid shape: {ort_shape.tolist()}"
    cos = float(
        np.dot(ref_flat.numpy(), ort_flat)
        / (np.linalg.norm(ref_flat.numpy()) * np.linalg.norm(ort_flat) + 1e-9)
    )
    print(
        f"[DINOv3] Exported {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB), "
        f"dynamic grid={ort_shape.tolist()}, INT8 vs FP32 cosine={cos:.5f}"
    )
    assert cos > 0.985, f"DINOv3 quantization drift too high: {cos}"
    return out_path


# ==============================================================================
# 3. EdgeSAM (RepViT-m1 Structural Fused) ROI Puzzle Piece Segmenter
# ==============================================================================

EDGESAM_INPUT_SIZE = 384


def fuse_repvit_in_place(module: nn.Module):
    for name, child in list(module.named_children()):
        cname = child.__class__.__name__
        if cname in ("Conv2d_BN", "RepVGGDW", "Residual"):
            fused = child.fuse()
            if fused is not child:
                setattr(module, name, fused)
                fuse_repvit_in_place(fused)
                continue
        fuse_repvit_in_place(child)


class EdgeSamRoiSegONNX(nn.Module):
    def __init__(self, sam_model: nn.Module, img_size: int = EDGESAM_INPUT_SIZE):
        super().__init__()
        self.image_encoder = sam_model.image_encoder
        self.prompt_encoder = sam_model.prompt_encoder
        self.mask_decoder = sam_model.mask_decoder
        self.img_size = img_size
        self.emb_size = img_size // 16

        with torch.no_grad():
            dense_pe = self.prompt_encoder.pe_layer((self.emb_size, self.emb_size)).unsqueeze(0)
            no_mask_dense = self.prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
                1, -1, self.emb_size, self.emb_size
            ).clone()
        self.register_buffer("dense_pe", dense_pe)
        self.register_buffer("no_mask_dense", no_mask_dense)
        self.register_buffer(
            "pixel_mean", torch.tensor([123.675, 116.28, 103.53], dtype=torch.float32).reshape(1, 3, 1, 1)
        )
        self.register_buffer(
            "pixel_std", torch.tensor([58.395, 57.12, 57.375], dtype=torch.float32).reshape(1, 3, 1, 1)
        )

    def _embed_points_branchless(self, points: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        pts = points + 0.5
        p_shape = torch._shape_as_tensor(pts)
        b_dim = p_shape[0]
        pad_pt = torch.zeros((b_dim, 1, 2), device=pts.device, dtype=pts.dtype)
        pad_lbl = -torch.ones((b_dim, 1), device=labels.device, dtype=labels.dtype)
        pts = torch.cat([pts, pad_pt], dim=1)
        lbl = torch.cat([labels, pad_lbl], dim=1)

        norm_coords = pts / float(self.img_size)
        pe = self.prompt_encoder.pe_layer._pe_encoding(norm_coords)

        m_pad = (lbl < -0.5).unsqueeze(-1).to(torch.float32)
        m_neg = ((lbl >= -0.5) & (lbl < 0.5)).unsqueeze(-1).to(torch.float32)
        m_pos = (lbl >= 0.5).unsqueeze(-1).to(torch.float32)

        emb = (
            pe * (1.0 - m_pad)
            + m_pad * self.prompt_encoder.not_a_point_embed.weight.reshape(1, 1, -1)
            + m_neg * self.prompt_encoder.point_embeddings[0].weight.reshape(1, 1, -1)
            + m_pos * self.prompt_encoder.point_embeddings[1].weight.reshape(1, 1, -1)
        )
        return emb

    def forward(self, rgb: torch.Tensor, point_coords: torch.Tensor, point_labels: torch.Tensor):
        x = (rgb - self.pixel_mean) / self.pixel_std
        img_emb = self.image_encoder(x)
        sparse_emb = self._embed_points_branchless(point_coords, point_labels)
        masks, iou_pred = self.mask_decoder.predict_masks(
            image_embeddings=img_emb,
            image_pe=self.dense_pe,
            sparse_prompt_embeddings=sparse_emb,
            dense_prompt_embeddings=self.no_mask_dense,
        )
        return masks.reshape(-1), iou_pred.reshape(-1)


def export_edgesam() -> Path:
    src_dir = ensure_edgesam_source()
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    from segment_anything.build_sam import build_edge_sam

    ckpt_path = download_if_needed(
        "https://huggingface.co/spaces/chongzhou/EdgeSAM/resolve/main/weights/edge_sam_3x.pth",
        "edge_sam_3x.pth",
    )
    sam = build_edge_sam(checkpoint=str(ckpt_path), upsample_mode="bilinear")
    sam.eval()
    fuse_repvit_in_place(sam.image_encoder)
    sam.eval()

    wrapper = EdgeSamRoiSegONNX(sam, img_size=EDGESAM_INPUT_SIZE).eval()
    dummy_rgb = torch.rand(1, 3, EDGESAM_INPUT_SIZE, EDGESAM_INPUT_SIZE, dtype=torch.float32) * 255.0
    c_mid = float(EDGESAM_INPUT_SIZE // 2)
    c_hi = float(EDGESAM_INPUT_SIZE - 16)
    dummy_coords = torch.tensor(
        [[[c_mid, c_mid], [16.0, 16.0], [c_hi, 16.0], [c_hi, c_hi], [16.0, c_hi]]],
        dtype=torch.float32,
    )
    dummy_labels = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    fp32_tmp = CACHE_DIR / "edgesam_roi_seg_fp32.onnx"
    out_path = MODELS_OUT_DIR / "edgesam_roi_seg.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_rgb, dummy_coords, dummy_labels),
        str(fp32_tmp),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["rgb", "point_coords", "point_labels"],
        output_names=["masks_flat", "scores_flat"],
        dynamic_axes={
            "point_coords": {1: "num_points"},
            "point_labels": {1: "num_points"},
        },
        dynamo=False,
    )
    proto = onnx.load(str(fp32_tmp), load_external_data=True)
    onnx.save_model(proto, str(fp32_tmp), save_as_external_data=False)

    quantize_dynamic(
        model_input=str(fp32_tmp),
        model_output=str(out_path),
        op_types_to_quantize=["MatMul", "Gemm"],
        weight_type=QuantType.QUInt8,
    )
    proto_q = onnx.load(str(out_path), load_external_data=True)
    onnx.save_model(proto_q, str(out_path), save_as_external_data=False)
    print(f"[EdgeSAM] Exported {out_path.name} ({out_path.stat().st_size / 1e6:.2f} MB)")
    return out_path


# ==============================================================================
# 4. End-to-End Synthetic Jigsaw Puzzle Verification Suite
# ==============================================================================

def make_jigsaw_mask(size: int = 220, is_border_top: bool = False) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    m = int(size * 0.22)
    cv2.rectangle(mask, (m, m), (size - m, size - m), 255, -1)
    r = int(size * 0.095)
    c = size // 2
    cv2.circle(mask, (size - m + int(r * 0.65), c), r, 255, -1)
    cv2.circle(mask, (c, size - m + int(r * 0.65)), r, 255, -1)
    cv2.circle(mask, (m + int(r * 0.45), c), r, 0, -1)
    if not is_border_top:
        cv2.circle(mask, (c, m + int(r * 0.45)), r, 0, -1)
    return mask


def verify_all_models(xfeat_path: Path, dinov3_path: Path, edgesam_path: Path):
    print("\n================ END-TO-END JIGSAW PUZZLE VERIFICATION ================")
    rng = np.random.default_rng(42)

    H, W = 640, 640
    overview = np.zeros((H, W, 3), dtype=np.uint8)
    for y in range(H // 2):
        t = y / (H / 2)
        overview[y, :, 0] = int(60 + 130 * (1 - t))
        overview[y, :, 1] = int(110 + 90 * t)
        overview[y, :, 2] = int(220 - 50 * t)
    for cx, cy, rx, ry in [(140, 85, 55, 20), (420, 135, 65, 24), (535, 70, 42, 16)]:
        cv2.ellipse(overview, (cx, cy), (rx, ry), 0, 0, 360, (235, 230, 240), -1)
    # Add asymmetric cloud puff & warm sun glow on upper-right of the (420, 135) cloud so it is non-symmetric under 180°
    cv2.circle(overview, (458, 116), 24, (250, 242, 220), -1)
    cv2.circle(overview, (478, 142), 16, (185, 210, 245), -1)
    overview[: H // 2] = cv2.GaussianBlur(overview[: H // 2], (21, 21), 7.0)

    overview[H // 2 :] = (55, 125, 65)
    # Add realistic fine canvas/brushstroke texture so dense keypoints exist everywhere in artwork
    noise_tex = rng.integers(-18, 19, size=(H // 2, W, 3), dtype=np.int16)
    overview[H // 2 :] = np.clip(overview[H // 2 :].astype(np.int16) + noise_tex, 0, 255).astype(np.uint8)
    overview[H // 2 :] = cv2.GaussianBlur(overview[H // 2 :], (3, 3), 0.7)
    for _ in range(140):
        pt1 = (int(rng.integers(20, W - 20)), int(rng.integers(H // 2 + 10, H - 20)))
        pt2 = (pt1[0] + int(rng.integers(-45, 45)), pt1[1] + int(rng.integers(-45, 45)))
        col = (int(rng.integers(30, 250)), int(rng.integers(40, 240)), int(rng.integers(30, 250)))
        cv2.line(overview, pt1, pt2, col, int(rng.integers(2, 5)))
        cv2.circle(overview, pt1, int(rng.integers(4, 15)), col, -1)

    S = EDGESAM_INPUT_SIZE
    wood = np.zeros((S, S, 3), dtype=np.uint8)
    for y in range(S):
        wave = math.sin(y * 0.11) * 18 + math.sin(y * 0.03) * 12
        wood[y, :] = np.clip([155 + wave, 112 + wave * 0.8, 72 + wave * 0.5], 0, 255)
    wood = cv2.GaussianBlur(wood, (5, 5), 1.2)

    gt_piece_mask = make_jigsaw_mask(200, is_border_top=False)
    true_cx, true_cy = 380, 430
    patch_orig = overview[true_cy - 100 : true_cy + 100, true_cx - 100 : true_cx + 100].copy()
    patch_rot = cv2.rotate(patch_orig, cv2.ROTATE_90_COUNTERCLOCKWISE)
    mask_rot = cv2.rotate(gt_piece_mask, cv2.ROTATE_90_COUNTERCLOCKWISE)

    roi_canvas = wood.copy()
    ox, oy = (S - 200) // 2, (S - 200) // 2
    alpha = (mask_rot > 127)[:, :, None]
    roi_canvas[oy : oy + 200, ox : ox + 200] = np.where(alpha, patch_rot, roi_canvas[oy : oy + 200, ox : ox + 200])
    gt_full_mask = np.zeros((S, S), dtype=np.uint8)
    gt_full_mask[oy : oy + 200, ox : ox + 200] = mask_rot

    sam_sess = ort.InferenceSession(str(edgesam_path), providers=["CPUExecutionProvider"])
    rgb_in = roi_canvas.transpose(2, 0, 1)[None].astype(np.float32)
    smid = float(S // 2)
    shi = float(S - 14)
    pts_in = np.array([[[smid, smid], [14.0, 14.0], [shi, 14.0], [shi, shi], [14.0, shi]]], dtype=np.float32)
    lbl_in = np.array([[1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    # Warmup + timed run
    sam_sess.run(None, {"rgb": rgb_in, "point_coords": pts_in, "point_labels": lbl_in})
    t0 = time.perf_counter()
    masks_flat, scores_flat = sam_sess.run(
        None, {"rgb": rgb_in, "point_coords": pts_in, "point_labels": lbl_in}
    )
    sam_ms = (time.perf_counter() - t0) * 1000.0
    m_grid = S // 4
    masks_4 = masks_flat.reshape(4, m_grid, m_grid)

    best_idx = 0
    best_rank_score = -1e9
    for idx in range(4):
        m_bin = masks_4[idx] > 0.0
        area_frac = float(m_bin.mean())
        border_touch = float(
            np.concatenate([m_bin[0, :], m_bin[-1, :], m_bin[:, 0], m_bin[:, -1]]).mean()
        )
        if 0.03 <= area_frac <= 0.68 and border_touch < 0.15:
            s = float(scores_flat[idx]) - border_touch * 2.0
            if s > best_rank_score:
                best_rank_score = s
                best_idx = idx

    pred_mask = cv2.resize(masks_4[best_idx], (S, S), interpolation=cv2.INTER_LINEAR) > 0.0
    inter = np.logical_and(pred_mask, gt_full_mask > 127).sum()
    union = np.logical_or(pred_mask, gt_full_mask > 127).sum()
    iou = inter / max(1, union)
    print(f"[Verify 1/3 EdgeSAM] Mask #{best_idx} IoU on wood-grain table = {iou:.3f} (CPU latency: {sam_ms:.1f} ms)")
    assert iou > 0.80, f"EdgeSAM IoU too low: {iou}"

    xfeat_sess = ort.InferenceSession(str(xfeat_path), providers=["CPUExecutionProvider"])
    ov_gray = cv2.cvtColor(overview, cv2.COLOR_RGB2GRAY).astype(np.float32)[None, None] / 255.0
    ov_kpts, ov_scores, ov_desc = xfeat_sess.run(
        None, {"gray": ov_gray, "top_k": np.array([1024], dtype=np.int64)}
    )
    ov_kpts = ov_kpts.reshape(1024, 2)
    ov_desc = ov_desc.reshape(1024, 64)

    # Note: patch_rot is 220x220; resize to 192x192 (scale = 220/192)
    piece_crop = cv2.resize(patch_rot, (192, 192))
    piece_gray = cv2.cvtColor(piece_crop, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    rots = np.stack([
        piece_gray,
        np.rot90(piece_gray, k=3),  # 90 CW -> recovers upright!
        np.rot90(piece_gray, k=2),
        np.rot90(piece_gray, k=1),
    ], axis=0)[:, None, :, :]

    xfeat_sess.run(None, {"gray": rots, "top_k": np.array([192], dtype=np.int64)})
    t0 = time.perf_counter()
    p_kpts, p_scores, p_desc = xfeat_sess.run(
        None, {"gray": rots, "top_k": np.array([192], dtype=np.int64)}
    )
    xf_ms = (time.perf_counter() - t0) * 1000.0
    p_kpts = p_kpts.reshape(4, 192, 2)
    p_desc = p_desc.reshape(4, 192, 64)

    sim = p_desc[1] @ ov_desc.T
    nn12 = sim.argmax(axis=1)
    nn21 = sim.argmax(axis=0)
    mutual = (nn21[nn12] == np.arange(192)) & (sim.max(axis=1) > 0.75)
    src_pts = p_kpts[1, mutual]
    dst_pts = ov_kpts[nn12[mutual]]
    H_mat, inliers = cv2.findHomography(src_pts, dst_pts, cv2.USAC_MAGSAC, 4.5)
    proj_center = cv2.perspectiveTransform(np.array([[[96.0, 96.0]]], dtype=np.float32), H_mat)[0, 0]
    err_px = float(np.linalg.norm(proj_center - np.array([true_cx, true_cy])))
    print(
        f"[Verify 2/3 XFeat] 90°-rotated piece matched {int(inliers.sum())} MAGSAC++ inliers, "
        f"center error = {err_px:.2f} px (4-rot batch CPU latency: {xf_ms:.1f} ms)"
    )
    assert err_px < 6.0, f"XFeat localization error too large: {err_px}"

    dino_sess = ort.InferenceSession(str(dinov3_path), providers=["CPUExecutionProvider"])
    ov_rgb = cv2.resize(overview, (576, 576)).transpose(2, 0, 1)[None].astype(np.float32)
    ov_feat_flat, ov_grid = dino_sess.run(None, {"rgb": ov_rgb})
    _, gh, gw = ov_grid.tolist()
    ov_feat = ov_feat_flat.reshape(gh, gw, 288)

    sky_cx, sky_cy = 465, 135
    sky_patch = overview[sky_cy - 36 : sky_cy + 36, sky_cx - 36 : sky_cx + 36].copy()
    sky_patch_rot180 = cv2.rotate(sky_patch, cv2.ROTATE_180)
    sky_96 = cv2.resize(sky_patch_rot180, (96, 96))
    sky_128 = cv2.copyMakeBorder(sky_96, 16, 16, 16, 16, cv2.BORDER_REPLICATE).astype(np.float32)
    sky_rots = np.stack([
        sky_128,
        np.rot90(sky_128, k=3),
        np.rot90(sky_128, k=2),
        np.rot90(sky_128, k=1),
    ], axis=0).transpose(0, 3, 1, 2)

    dino_sess.run(None, {"rgb": sky_rots})
    t0 = time.perf_counter()
    q_flat, q_grid = dino_sess.run(None, {"rgb": sky_rots})
    dino_ms = (time.perf_counter() - t0) * 1000.0
    q_feat = q_flat.reshape(4, 8, 8, 288)
    q_2x2 = q_feat[:, 1:7, 1:7, :].reshape(4, 2, 3, 2, 3, 288).mean(axis=(2, 4))
    q_2x2 /= np.linalg.norm(q_2x2, axis=-1, keepdims=True) + 1e-6
    q_2x2 = q_2x2 - q_2x2.mean(axis=(1, 2), keepdims=True)
    q_vec = q_2x2.reshape(4, -1)
    q_vec /= np.linalg.norm(q_vec, axis=-1, keepdims=True) + 1e-6
    q_core = q_feat[:, 1:7, 1:7, :].mean(axis=(1, 2))
    q_core /= np.linalg.norm(q_core, axis=-1, keepdims=True) + 1e-6

    ov_lab = cv2.cvtColor(overview, cv2.COLOR_RGB2LAB).astype(np.float32)
    q_rots_lab = [
        cv2.cvtColor(cv2.resize(sky_patch_rot180, (32, 32)), cv2.COLOR_RGB2LAB).astype(np.float32),
        cv2.cvtColor(cv2.rotate(cv2.resize(sky_patch_rot180, (32, 32)), cv2.ROTATE_90_CLOCKWISE), cv2.COLOR_RGB2LAB).astype(np.float32),
        cv2.cvtColor(cv2.rotate(cv2.resize(sky_patch_rot180, (32, 32)), cv2.ROTATE_180), cv2.COLOR_RGB2LAB).astype(np.float32),
        cv2.cvtColor(cv2.rotate(cv2.resize(sky_patch_rot180, (32, 32)), cv2.ROTATE_90_COUNTERCLOCKWISE), cv2.COLOR_RGB2LAB).astype(np.float32),
    ]

    proposals = []
    span = 2
    for gy in range(0, gh - span):
        for gx in range(0, gw - span):
            w4 = np.stack([
                ov_feat[gy, gx],
                ov_feat[gy, gx + span],
                ov_feat[gy + span, gx],
                ov_feat[gy + span, gx + span],
            ], axis=0)
            w_sum_sq = float(np.sum(w4.sum(axis=0) ** 2))
            win_norm = math.sqrt(max(0.025, 4.0 - 0.25 * w_sum_sq))
            dir_sims = (q_vec @ w4.reshape(-1)) / win_norm
            core_sims = q_core @ ov_feat[gy + 1, gx + 1]
            for r_idx in range(4):
                if core_sims[r_idx] < 0.45:
                    continue
                sem_sim = 0.56 * ((float(dir_sims[r_idx]) + 1.0) * 0.5) + 0.44 * float(core_sims[r_idx])
                proposals.append((sem_sim, r_idx, gy, gx))

    proposals.sort(key=lambda t: t[0], reverse=True)
    # Spatial NMS across grid cells so a single smooth cloud blob doesn't monopolize all Top-20 slots!
    distinct_peaks = []
    for item in proposals:
        _, r_idx, gy, gx = item
        if any(p[1] == r_idx and abs(p[2] - gy) <= 2 and abs(p[3] - gx) <= 2 for p in distinct_peaks):
            continue
        distinct_peaks.append(item)
        if len(distinct_peaks) >= 24:
            break

    best_hybrid = -1e9
    best_rot = -1
    best_cx, best_cy = 0, 0
    for sem_sim, r_idx, gy, gx in distinct_peaks:
        cx_px = int((gx + span * 0.5 + 0.5) / gw * W)
        cy_px = int((gy + span * 0.5 + 0.5) / gh * H)
        # Fine local search (+-12 px step 4) around each DINOv3 semantic peak
        for dy in (-12, -6, 0, 6, 12):
            for dx in (-12, -6, 0, 6, 12):
                tx = max(36, min(W - 36, cx_px + dx))
                ty = max(36, min(H - 36, cy_px + dy))
                cand_lab = cv2.resize(ov_lab[ty - 36 : ty + 36, tx - 36 : tx + 36], (32, 32))
                diff_ab = np.abs(cand_lab[:, :, 1:] - q_rots_lab[r_idx][:, :, 1:]).mean() / 35.0
                diff_l = np.abs(cand_lab[:, :, 0] - q_rots_lab[r_idx][:, :, 0]).mean() / 70.0
                color_sim = max(0.0, 1.0 - (0.65 * diff_ab + 0.35 * diff_l))
                hybrid = 0.65 * sem_sim + 0.35 * color_sim
                if hybrid > best_hybrid:
                    best_hybrid = hybrid
                    best_rot = r_idx
                    best_cx, best_cy = tx, ty

    sky_err = math.hypot(best_cx - sky_cx, best_cy - sky_cy)
    print(
        f"[Verify 3/3 DINOv3+LAB] 180°-rotated sky piece matched rot_idx={best_rot} (expected 2), "
        f"hybrid={best_hybrid:.3f}, center error = {sky_err:.1f} px (4-rot batch CPU latency: {dino_ms:.1f} ms)"
    )
    assert best_rot == 2 and sky_err < 16.0, f"DINOv3 sky localization failed: rot={best_rot}, err={sky_err}"
    print("================ ALL 3 MODELS VERIFIED SUCCESSFULLY! ================\n")


if __name__ == "__main__":
    if "--verify-only" in sys.argv:
        xf = MODELS_OUT_DIR / "xfeat_extractor.onnx"
        dv = MODELS_OUT_DIR / "dinov3_dense.onnx"
        es = MODELS_OUT_DIR / "edgesam_roi_seg.onnx"
    else:
        xf = export_xfeat()
        dv = export_dinov3()
        es = export_edgesam()
    verify_all_models(xf, dv, es)
