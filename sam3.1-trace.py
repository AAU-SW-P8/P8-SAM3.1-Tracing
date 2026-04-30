#!/usr/bin/env python3

"""
SAM3 to CoreML Conversion Script

Converts the SAM3 model into CoreML (.mlpackage) format, split into
independent sub-models that can be composed at inference time:

  1. ImageEncoder    - ViT backbone + FPN neck  (image -> visual features)
  2. TextEncoder     - Text transformer         (token_ids -> text features)
  3. MainTransformer - Encoder + Decoder + Segmentation head
                       (visual feats + text feats -> boxes, masks, scores)

Usage:
    python scripts/export_coreml.py \
        --checkpoint path/to/sam3.pt \
        --output-dir coreml_models/ \
        --components all \
        [--half]

Requirements:
    pip install coremltools torch torchvision
"""


import argparse
import os
import sys
from functools import wraps
from pathlib import Path
from typing import List

import coremltools as ct
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_ckpt

# Ensure the repo root is on sys.path so `import sam3` works
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Local imports
from sam3 import build_sam3_image_model
import sam3.model.act_ckpt_utils as ckpt_mod
import sam3.model.decoder as dec_mod
from sam3.model.decoder import TransformerDecoder
import sam3.model.encoder as enc_mod
import sam3.model.geometry_encoders as geo_mod
import sam3.model.maskformer_segmentation as seg_mod
import sam3.model.model_misc as misc_mod
from sam3.model.model_misc import DotProductScoring
import sam3.model.sam3_image as img_mod
import sam3.model.text_encoder_ve as te_mod
import sam3.model.vitdet as vitdet_mod
from sam3.model.vitdet import Attention
import sam3.model.vl_combiner as vl_mod
import sam3.perflib.fused as fused_mod


# Wrapper modules - thin nn.Modules with simple tensor-in / tensor-out signatures that torch.jit.trace can handle.
# Image Encoder Wrapper
class ImageEncoderWrapper(nn.Module):
    """Wraps the ViT backbone + FPN neck for tracing.

    Input:  image - float32 tensor (1, 3, 1008, 1008), normalized to [-1, 1]

    Outputs:
        fpn_feat0 - (1, 256, 288, 288) - highest-res FPN level (4x stride)
        fpn_feat1 - (1, 256, 144, 144) - mid-res FPN level     (2x stride)
        fpn_feat2 - (1, 256,  72,  72) - lowest-res FPN level   (1x stride)
        vis_pos   - (1, 256,  72,  72) - positional encoding for fpn_feat2

    All 3 FPN levels are needed by the pixel decoder in the segmentation head.
    """

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, image: torch.Tensor):
        out = self.backbone.forward_image(image)
        fpn_feats = out["backbone_fpn"]
        vis_pos = out["vision_pos_enc"][-1]
        return fpn_feats[0], fpn_feats[1], fpn_feats[2], vis_pos

# Text Encoder Wrapper
class TextEncoderWrapper(nn.Module):
    """Wraps the text encoder for tracing.

    Input:  token_ids      - long tensor (1, seq_len)
    Output: text_features  - float32 tensor (seq_len, 1, 256)
            text_mask      - bool tensor (1, seq_len) — True where padded
    """

    def __init__(self, text_encoder):
        super().__init__()
        self.encoder = text_encoder.encoder
        self.resizer = text_encoder.resizer

    def forward(self, token_ids: torch.Tensor):
        text_mask = (token_ids == 0)

        _, text_memory = self.encoder(token_ids)
        text_memory = text_memory.transpose(0, 1)
        text_features = self.resizer(text_memory)

        return text_features, text_mask

# Detector Wrapper
class DetectorWrapper(nn.Module):
    """Wraps the encoder + decoder + segmentation head pipeline.

    Inputs:
        fpn_feat0     - (1, 256, 288, 288) from ImageEncoderWrapper (high-res)
        fpn_feat1     - (1, 256, 144, 144) from ImageEncoderWrapper (mid-res)
        fpn_feat2     - (1, 256,  72,  72) from ImageEncoderWrapper (low-res)
        vis_pos       - (1, 256,  72,  72) from ImageEncoderWrapper
        text_features - (seq_len, 1, 256)  from TextEncoderWrapper
        text_mask     - (1, seq_len) bool   from TextEncoderWrapper

    Outputs:
        pred_boxes    - (1, num_queries, 4) in cxcywh normalized format
        pred_scores   - (1, num_queries) detection confidence after sigmoid
        pred_masks    - (1, num_queries, mask_h, mask_w) mask logits
    """

    def __init__(self, model):
        super().__init__()
        self.transformer = model.transformer
        self.geometry_encoder = model.geometry_encoder
        self.segmentation_head = model.segmentation_head
        self.dot_prod_scoring = model.dot_prod_scoring
        self.use_dot_prod_scoring = model.use_dot_prod_scoring
        self.num_feature_levels = model.num_feature_levels
        self.hidden_dim = model.hidden_dim

    def forward(
        self,
        fpn_feat0: torch.Tensor,
        fpn_feat1: torch.Tensor,
        fpn_feat2: torch.Tensor,
        vis_pos: torch.Tensor,
        text_features: torch.Tensor,
        text_mask: torch.Tensor,
    ):
        bs = fpn_feat2.shape[0]

        # The encoder/decoder only uses the last (lowest-res) FPN level
        H, W = fpn_feat2.shape[2], fpn_feat2.shape[3]
        img_feats = [fpn_feat2.flatten(2).permute(2, 0, 1)]
        img_pos_embeds = [vis_pos.flatten(2).permute(2, 0, 1)]
        vis_feat_sizes = [(H, W)]

        # Use a dummy geometric prompt for text-only grounding
        geo_feats = torch.zeros(0, bs, self.hidden_dim, device=fpn_feat2.device)
        geo_masks = torch.zeros(bs, 0, device=fpn_feat2.device, dtype=torch.bool)

        # Compose the prompt: text + geometry
        prompt = torch.cat([text_features, geo_feats], dim=0)
        prompt_mask = torch.cat([text_mask, geo_masks], dim=1)
        prompt_pos_embed = torch.zeros_like(prompt)

        # Encoder
        memory_out = self.transformer.encoder(
            src=img_feats.copy(),
            src_key_padding_mask=None,
            src_pos=img_pos_embeds.copy(),
            prompt=prompt,
            prompt_pos=prompt_pos_embed,
            prompt_key_padding_mask=prompt_mask,
            feat_sizes=vis_feat_sizes,
        )

        memory = memory_out["memory"]
        pos_embed = memory_out["pos_embed"]
        padding_mask = memory_out["padding_mask"]
        level_start_index = memory_out["level_start_index"]
        spatial_shapes = memory_out["spatial_shapes"]
        valid_ratios = memory_out["valid_ratios"]

        # Decoder
        query_embed = self.transformer.decoder.query_embed.weight
        tgt = query_embed.unsqueeze(1).repeat(1, bs, 1)

        hs, reference_boxes, dec_presence_out, _ = self.transformer.decoder(
            tgt=tgt,
            memory=memory,
            memory_key_padding_mask=padding_mask,
            pos=pos_embed,
            reference_boxes=None,
            level_start_index=level_start_index,
            spatial_shapes=spatial_shapes,
            valid_ratios=valid_ratios,
            tgt_mask=None,
            memory_text=prompt,
            text_attention_mask=prompt_mask,
            apply_dac=False,
        )

        hs_bf = hs.transpose(1, 2)
        ref_boxes_bf = reference_boxes.transpose(1, 2)

        hs_last = hs_bf[-1]
        pred_boxes = ref_boxes_bf[-1].sigmoid()

        # Scoring
        if self.use_dot_prod_scoring:
            pred_logits = self.dot_prod_scoring(
                hs_bf, prompt, prompt_mask 
            )
            pred_logits = pred_logits[-1]
        else:
            pred_logits = self.class_embed(hs_last)

        # Combine with presence score if available
        if dec_presence_out is not None:
            presence = dec_presence_out[-1].transpose(0, 1).sigmoid()
            pred_scores = (pred_logits.sigmoid() * presence).squeeze(-1)
        else:
            pred_scores = pred_logits.sigmoid().squeeze(-1)

        # Segmentation
        backbone_fpn = [fpn_feat0, fpn_feat1, fpn_feat2]
        img_ids = torch.zeros(bs, dtype=torch.long, device=fpn_feat2.device)

        seg_out = self.segmentation_head(
            backbone_feats=backbone_fpn,
            obj_queries=hs_bf,
            image_ids=img_ids,
            encoder_hidden_states=memory,
            prompt=prompt,
            prompt_mask=prompt_mask,
        )
        pred_masks = seg_out["pred_masks"]

        return pred_boxes, pred_scores, pred_masks


# Patch to neutralize fused CUDA ops that break tracing
def _addmm_act_fallback(activation, linear, mat1):
    """Pure-PyTorch replacement for the fused addmm_act CUDA kernel."""
    out = F.linear(mat1, linear.weight, linear.bias)
    if activation in (F.relu, nn.ReLU):
        return F.relu(out)
    if activation in (F.gelu, nn.GELU):
        return F.gelu(out)
    return out

# Patch to disable torch.utils.checkpoint.checkpoint
def _patch_activation_checkpoint():
    """Disable torch.utils.checkpoint.checkpoint."""

    def _checkpoint_passthrough(fn, *args, use_reentrant=False, **kwargs):
        return fn(*args, **kwargs)

    torch_ckpt.checkpoint = _checkpoint_passthrough

    vitdet_mod.checkpoint.checkpoint = _checkpoint_passthrough
    seg_mod.checkpoint.checkpoint = _checkpoint_passthrough
    te_mod.checkpoint = _checkpoint_passthrough

    def _passthrough_wrapper(module):
        @wraps(module)
        def wrapper(*args, act_ckpt_enable=False, use_reentrant=False, **kwargs):
            return module(*args, **kwargs)

        return wrapper

    ckpt_mod.activation_ckpt_wrapper = _passthrough_wrapper

    for mod in [dec_mod, enc_mod, geo_mod, img_mod, vl_mod]:
        mod.activation_ckpt_wrapper = _passthrough_wrapper

# Patch to neutralize fused CUDA ops that break tracing
def _patch_fused_ops():
    """Replace the custom addmm_act everywhere it was imported."""
    fused_mod.addmm_act = _addmm_act_fallback
    vitdet_mod.addmm_act = _addmm_act_fallback

# Patch to replace bitwise_not with CoreML-compatible equivalents
def _patch_bitwise_not():
    """Replace ~mask (bitwise_not) with CoreML-compatible equivalents."""

    def _mean_pool_text_patched(self, prompt, prompt_mask):
        is_valid = (1 - prompt_mask.float()).permute(1, 0)[..., None]
        num_valid = torch.clamp(torch.sum(is_valid, dim=0), min=1.0)
        pooled_prompt = (prompt * is_valid).sum(dim=0) / num_valid
        return pooled_prompt

    DotProductScoring.mean_pool_text = _mean_pool_text_patched

    def _get_valid_ratio_patched(mask):
        _, H, W = mask.shape
        valid_H = torch.sum((1 - mask[:, :, 0].float()), 1)
        valid_W = torch.sum((1 - mask[:, 0, :].float()), 1)
        valid_ratio_h = valid_H / H
        valid_ratio_w = valid_W / W
        valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
        return valid_ratio

    misc_mod.get_valid_ratio = _get_valid_ratio_patched

    def _pool_text_feat_patched(prompt, prompt_mask, pool_with_mask):
        if not pool_with_mask:
            return prompt.mean(dim=0)
        assert prompt_mask.dim() == 2
        is_valid = (1 - prompt_mask.float()).permute(1, 0)[..., None]
        num_valid = torch.clamp(torch.sum(is_valid, dim=0), min=1.0)
        pooled_text = (prompt * is_valid).sum(dim=0) / num_valid
        return pooled_text

    enc_mod.pool_text_feat = _pool_text_feat_patched

# Patch to convert RoPE to real-valued
def _convert_rope_to_real(model):
    """Convert ViT attention blocks from complex-number RoPE to real-valued RoPE."""

    converted = 0
    for name, module in model.named_modules():
        if isinstance(module, Attention) and module.use_rope and not module.use_rope_real:
            freqs_cis = module.freqs_cis  # complex64 buffer
            module.register_buffer("freqs_cis_real", freqs_cis.real.clone())
            module.register_buffer("freqs_cis_imag", freqs_cis.imag.clone())
            module.use_rope_real = True
            converted += 1
    print(f"  Converted {converted} attention blocks from complex RoPE to real RoPE.")

# Clear decoder coordinate caches helper
def _clear_decoder_coord_caches(model):
    """Reset the TransformerDecoder's boxRPB coordinate caches."""

    cleared = 0
    for name, module in model.named_modules():
        if isinstance(module, TransformerDecoder):
            if hasattr(module, "compilable_cord_cache"):
                module.compilable_cord_cache = None
                module.compilable_stored_size = None
            if hasattr(module, "coord_cache"):
                module.coord_cache = {}
            cleared += 1
    if cleared:
        print(f"  Cleared coordinate caches in {cleared} TransformerDecoder(s).")


# Build model helper
def _build_model(checkpoint_path: str, device: str = "cpu"):
    """Build the SAM3 image model on CPU for export."""

    load_from_hf = checkpoint_path is None
    model = build_sam3_image_model(
        device=device,
        eval_mode=True,
        checkpoint_path=checkpoint_path,
        load_from_HF=load_from_hf,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
    )
    model.eval()

    # Switch ViT RoPE from complex to real-valued ops for CoreML compatibility
    _convert_rope_to_real(model)

    # Clear decoder coordinate caches
    _clear_decoder_coord_caches(model)

    return model

# Trace module helper
def _trace_module(module: nn.Module, example_inputs: tuple, name: str):
    """Trace a module and return the traced version."""
    print(f"  Tracing {name}...")
    with torch.no_grad():
        module(*example_inputs) # warmup: populate any lazy caches so the tracer sees a stable graph
        traced = torch.jit.trace(module, example_inputs, strict=False)
    print(f"  Traced {name} successfully.")
    return traced

# Convert to CoreML helper
def _convert_to_coreml(
    traced_model,
    example_inputs: list,
    input_names: List[str],
    output_names: List[str],
    name: str,
    output_dir: str,
    compute_precision: str = "float32",
):
    """Convert a traced model to CoreML and save it."""
    print(f"  Converting {name} to CoreML...")

    ct_inputs = []
    for inp, inp_name in zip(example_inputs, input_names):
        if inp.dtype in (torch.long, torch.int64, torch.int32):
            ct_inputs.append(
                ct.TensorType(name=inp_name, shape=inp.shape, dtype=int)
            )
        else:
            ct_inputs.append(ct.TensorType(name=inp_name, shape=inp.shape))

    precision = ct.precision.FLOAT16 if compute_precision == "float16" else ct.precision.FLOAT32

    mlmodel = ct.convert(
        traced_model,
        inputs=ct_inputs,
        convert_to="mlprogram",
        compute_precision=precision,
        minimum_deployment_target=ct.target.iOS17,
    )

    # Rename outputs
    spec = mlmodel.get_spec()
    for i, out_name in enumerate(output_names):
        if i < len(spec.description.output):
            spec.description.output[i].name = out_name

    out_path = os.path.join(output_dir, f"SAM3_{name}.mlpackage")
    mlmodel.save(out_path)
    print(f"  Saved {out_path}")
    return out_path


# Main export functions
# Export image encoder
def export_image_encoder(model, output_dir: str, compute_precision: str):
    """Export the image encoder (ViT + FPN neck)."""
    print("\nExporting ImageEncoder...")

    wrapper = ImageEncoderWrapper(model.backbone)
    wrapper.eval()

    dummy_image = torch.randn(1, 3, 1008, 1008)
    traced = _trace_module(wrapper, (dummy_image,), "ImageEncoder")

    return _convert_to_coreml(
        traced,
        example_inputs=[dummy_image],
        input_names=["image"],
        output_names=["fpn_feat0", "fpn_feat1", "fpn_feat2", "vis_pos"],
        name="ImageEncoder",
        output_dir=output_dir,
        compute_precision=compute_precision,
    )

# Export text encoder
def export_text_encoder(model, output_dir: str, compute_precision: str):
    """Export the text encoder."""
    print("\nExporting TextEncoder...")

    wrapper = TextEncoderWrapper(model.backbone.language_backbone)
    wrapper.eval()

    context_length = model.backbone.language_backbone.context_length
    dummy_tokens = torch.zeros(1, context_length, dtype=torch.long)
    dummy_tokens[0, 0] = 49406  # <|startoftext|>
    dummy_tokens[0, 1] = 1234
    dummy_tokens[0, 2] = 49407  # <|endoftext|>

    traced = _trace_module(wrapper, (dummy_tokens,), "TextEncoder")

    return _convert_to_coreml(
        traced,
        example_inputs=[dummy_tokens],
        input_names=["token_ids"],
        output_names=["text_features", "text_mask"],
        name="TextEncoder",
        output_dir=output_dir,
        compute_precision=compute_precision,
    )

# Export detector
def export_detector(model, output_dir: str, compute_precision: str):
    """Export the main transformer (encoder + decoder + segmentation)."""
    print("\nExporting Detector (Encoder + Decoder + SegHead)...")

    wrapper = DetectorWrapper(model)
    wrapper.eval()

    # FPN level sizes from 1008/14=72 base, with scale_factors [4x, 2x, 1x]
    context_length = model.backbone.language_backbone.context_length

    dummy_fpn_feat0 = torch.randn(1, 256, 288, 288)  # 4x stride
    dummy_fpn_feat1 = torch.randn(1, 256, 144, 144)  # 2x stride
    dummy_fpn_feat2 = torch.randn(1, 256, 72, 72)    # 1x stride
    dummy_vis_pos = torch.randn(1, 256, 72, 72)
    dummy_text_features = torch.randn(context_length, 1, 256)
    dummy_text_mask = torch.zeros(1, context_length, dtype=torch.bool)
    dummy_text_mask[0, 3:] = True  # Mask out padding

    traced = _trace_module(
        wrapper,
        (dummy_fpn_feat0, dummy_fpn_feat1, dummy_fpn_feat2,
         dummy_vis_pos, dummy_text_features, dummy_text_mask),
        "Detector",
    )

    return _convert_to_coreml(
        traced,
        example_inputs=[
            dummy_fpn_feat0,
            dummy_fpn_feat1,
            dummy_fpn_feat2,
            dummy_vis_pos,
            dummy_text_features,
            dummy_text_mask,
        ],
        input_names=[
            "fpn_feat0", "fpn_feat1", "fpn_feat2",
            "vis_pos", "text_features", "text_mask",
        ],
        output_names=["pred_boxes", "pred_scores", "pred_masks"],
        name="Detector",
        output_dir=output_dir,
        compute_precision=compute_precision,
    )


# CLI
def main():
    parser = argparse.ArgumentParser(
        description="Convert SAM3 model to CoreML (.mlpackage)"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to sam3.pt checkpoint. If omitted, downloads from HuggingFace.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="coreml_models",
        help="Directory to save the .mlpackage files",
    )
    parser.add_argument(
        "--components",
        type=str,
        default="all",
        choices=["all", "image_encoder", "text_encoder", "detector"],
        help="Which component(s) to export",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Use float16 compute precision in CoreML (smaller, faster on ANE)",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    compute_precision = "float16" if args.half else "float32"

    # Patch ops unsupported by CoreML before importing the model
    _patch_activation_checkpoint()
    _patch_fused_ops()
    _patch_bitwise_not()

    print("Building SAM3 model on CPU...")
    model = _build_model(args.checkpoint, device="cpu")
    print("Model built successfully.\n")

    exported = []

    if args.components in ("all", "image_encoder"):
        exported.append(export_image_encoder(model, args.output_dir, compute_precision))

    if args.components in ("all", "text_encoder"):
        exported.append(export_text_encoder(model, args.output_dir, compute_precision))

    if args.components in ("all", "detector"):
        exported.append(export_detector(model, args.output_dir, compute_precision))

    print("\n" + "=" * 60)
    print("Export complete! Saved models:")
    for p in exported:
        print(f"  {p}")
    print("=" * 60)


if __name__ == "__main__":
    main()