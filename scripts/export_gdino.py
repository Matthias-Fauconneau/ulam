#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "torch",
#   "transformers",
#   "onnx",
#   "onnxscript",
#   "onnxconverter-common",
#   "Pillow",
# ]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///

import functools
import os
import sys
import onnx
import torch
from PIL import Image
from onnx import TensorProto
from onnxconverter_common import float16
from onnxscript import BOOL, script
from onnxscript import opset18 as op
from torch.export import Dim
from transformers import (
    AutoConfig,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
)
import transformers.models.mm_grounding_dino.modeling_mm_grounding_dino as gdino_mod

@script()
def _is_all_true(x: BOOL) -> BOOL:
    as_int = op.Cast(x, to=7)
    reduced = op.ReduceMin(as_int, keepdims=0)
    return op.Cast(reduced, to=9)

@script()
def _is_any_true(x: BOOL) -> BOOL:
    as_int = op.Cast(x, to=7)
    reduced = op.ReduceMax(as_int, keepdims=0)
    return op.Cast(reduced, to=9)

def _exportable_special_masks(
    input_ids: torch.Tensor, special_tokens: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, seq_len = input_ids.shape
    device = input_ids.device

    special_mask = (input_ids.unsqueeze(-1) == special_tokens.view(1, 1, -1)).any(dim=-1)
    indices = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)

    neg_one = torch.full_like(indices, -1)
    cand_prev = torch.where(special_mask, indices, neg_one)
    tri_le = indices.unsqueeze(2) >= indices.unsqueeze(1)
    prev_special = torch.where(tri_le, cand_prev.unsqueeze(1), neg_one.unsqueeze(1)).max(dim=2).values
    prev_special = torch.cat([neg_one[:, :1], prev_special[:, :-1]], dim=1)

    seq_fill = torch.full_like(indices, seq_len)
    cand_next = torch.where(special_mask, indices, seq_fill)
    tri_ge = indices.unsqueeze(1) >= indices.unsqueeze(2)
    next_special = torch.where(tri_ge, cand_next.unsqueeze(1), seq_fill.unsqueeze(1)).min(dim=2).values

    valid_block = (next_special != 0) & (next_special != seq_len - 1) & (next_special != seq_len)

    next_i = next_special.unsqueeze(2)
    next_j = next_special.unsqueeze(1)
    attention_mask = (next_i == next_j) & valid_block.unsqueeze(1)

    identity = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0).expand(batch_size, -1, -1)
    attention_mask = identity | attention_mask

    position_ids = indices - prev_special - 1
    position_ids = torch.where(valid_block, position_ids, torch.zeros_like(position_ids))
    position_ids = torch.clamp(position_ids, min=0).to(torch.long)

    return attention_mask, position_ids

def _exportable_get_reference_points(spatial_shapes_list, valid_ratios, device):
    reference_points_list = []
    for level, (height, width) in enumerate(spatial_shapes_list):
        y = (torch.arange(height, dtype=valid_ratios.dtype, device=device) + 0.5)[:, None]
        x = (torch.arange(width, dtype=valid_ratios.dtype, device=device) + 0.5)[None, :]
        ref_y = (y + x * 0.0).reshape(-1)[None] / (valid_ratios[:, None, level, 1] * height)
        ref_x = (x + y * 0.0).reshape(-1)[None] / (valid_ratios[:, None, level, 0] * width)
        ref = torch.stack((ref_x, ref_y), -1)
        reference_points_list.append(ref)
    reference_points = torch.cat(reference_points_list, 1)
    reference_points = reference_points[:, :, None] * valid_ratios[:, None]
    return reference_points


def _exportable_generate_encoder_output_proposals(
    self, enc_output, padding_mask, spatial_shapes_list
):
    batch_size = enc_output.shape[0]
    proposals = []
    current_position = 0
    for level, (height, width) in enumerate(spatial_shapes_list):
        mask_flatten_ = padding_mask[:, current_position : (current_position + height * width)]
        mask_flatten_ = mask_flatten_.view(batch_size, height, width, 1)
        valid_height = torch.sum(~mask_flatten_[:, :, 0, 0], 1)
        valid_width = torch.sum(~mask_flatten_[:, 0, :, 0], 1)

        y = torch.arange(height, dtype=enc_output.dtype, device=enc_output.device)[:, None]
        x = torch.arange(width, dtype=enc_output.dtype, device=enc_output.device)[None, :]
        grid_y = y + x * 0.0
        grid_x = x + y * 0.0
        grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)

        scale = torch.cat([valid_width.unsqueeze(-1), valid_height.unsqueeze(-1)], 1).view(
            batch_size, 1, 1, 2
        )
        grid = (grid.unsqueeze(0).expand(batch_size, -1, -1, -1) + 0.5) / scale
        width_height = torch.ones_like(grid) * 0.05 * (2.0**level)
        proposal = torch.cat((grid, width_height), -1).view(batch_size, -1, 4)
        proposals.append(proposal)
        current_position += height * width

    output_proposals = torch.cat(proposals, 1)
    output_proposals_valid = ((output_proposals > 0.01) & (output_proposals < 0.99)).all(
        -1, keepdim=True
    )
    output_proposals = torch.log(output_proposals / (1 - output_proposals))
    output_proposals = output_proposals.masked_fill(padding_mask.unsqueeze(-1), float("inf"))
    output_proposals = output_proposals.masked_fill(~output_proposals_valid, float("inf"))

    object_query = enc_output
    object_query = object_query.masked_fill(padding_mask.unsqueeze(-1), float(0))
    object_query = object_query.masked_fill(~output_proposals_valid, float(0))
    object_query = self.enc_output_norm(self.enc_output(object_query))
    return object_query, output_proposals


def _exportable_msda_forward(
    self,
    value: torch.Tensor,
    value_spatial_shapes: torch.Tensor,
    value_spatial_shapes_list: list[tuple],
    level_start_index: torch.Tensor,
    sampling_locations: torch.Tensor,
    attention_weights: torch.Tensor,
    im2col_step: int,
) -> torch.Tensor:
    batch_size, _, num_heads, hidden_dim = value.shape
    value_list = value.split(
        [height * width for height, width in value_spatial_shapes_list], dim=1
    )
    sampling_grids = 2 * sampling_locations - 1
    sampling_value_list = []
    for level_id, (height, width) in enumerate(value_spatial_shapes_list):
        value_l_ = (
            value_list[level_id]
            .flatten(2)
            .transpose(1, 2)
            .reshape(batch_size * num_heads, hidden_dim, height, width)
        )
        sampling_grid_l_ = sampling_grids[:, :, :, level_id].transpose(1, 2).flatten(0, 1)
        sampling_value_l_ = torch.nn.functional.grid_sample(
            value_l_,
            sampling_grid_l_,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        sampling_value_list.append(sampling_value_l_)
    attention_weights = (
        attention_weights.transpose(1, 2)
        .flatten(-2)
        .flatten(0, 1)
        .unsqueeze(1)
    )
    output = (
        (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights)
        .sum(-1)
        .reshape(batch_size, num_heads * hidden_dim, -1)
    )
    return output.transpose(1, 2).contiguous()


class Wrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_mask: torch.Tensor,
        pixel_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.model(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
            pixel_mask=pixel_mask,
            pixel_values=pixel_values,
            return_dict=False,
        )
        return out[0], out[1]

def fix_fp16_casts(model: onnx.ModelProto) -> onnx.ModelProto:
    fp16_names = {
        vi.name
        for vi in (*model.graph.value_info, *model.graph.output)
        if vi.type.tensor_type.elem_type == TensorProto.FLOAT16
    }
    for node in model.graph.node:
        if node.op_type == "Cast" and node.output[0] in fp16_names:
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT:
                    attr.i = TensorProto.FLOAT16

    del model.graph.value_info[:]
    return model

def main() -> None:
    model_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "openmmlab-community/mm_grounding_dino_large_all"
    )
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/var/cache/huggingface"

    gdino_mod.generate_masks_with_special_tokens_and_transfer_map = _exportable_special_masks
    gdino_mod.MultiScaleDeformableAttention.forward = _exportable_msda_forward
    gdino_mod.MMGroundingDinoEncoder.get_reference_points = staticmethod(
        _exportable_get_reference_points
    )
    gdino_mod.MMGroundingDinoModel.generate_encoder_output_proposals = (
        _exportable_generate_encoder_output_proposals
    )

    print(f"Loading model from: {model_path}")
    cfg = AutoConfig.from_pretrained(model_path)
    cfg.disable_custom_kernels = True

    processor = AutoProcessor.from_pretrained(model_path)
    os.makedirs(out_dir, exist_ok=True)
    processor.tokenizer.save_pretrained(out_dir)
    os.replace(
        os.path.join(out_dir, "tokenizer.json"),
        os.path.join(out_dir, "gdino.json"),
    )

    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        model_path,
        config=cfg,
        attn_implementation="eager",
    ).eval()

    orig_text_forward = model.model.text_backbone.forward

    @functools.wraps(orig_text_forward)
    def _text_forward_with_float_mask(input_ids, attention_mask=None, *args, **kwargs):
        if attention_mask is not None and attention_mask.dtype == torch.bool:
            attention_mask = torch.where(attention_mask, 0.0, -1e4)
        return orig_text_forward(input_ids, attention_mask, *args, **kwargs)

    model.model.text_backbone.forward = _text_forward_with_float_mask

    dummy_img = Image.new("RGB", (1152, 768))
    inputs = processor(
        images=dummy_img,
        text="object.",
        size={"height": 768, "width": 1152},
        return_tensors="pt",
    )
    input_names = [
        "input_ids",
        "token_type_ids",
        "attention_mask",
        "pixel_mask",
        "pixel_values",
    ]
    args = tuple(inputs[k] for k in input_names)

    h_axis = 384 * Dim("img_h_384", min=1, max=4)
    w_axis = 384 * Dim("img_w_384", min=1, max=4)
    t_axis = Dim("tok_n", min=2, max=256)
    dynamic_shapes = {
        "input_ids": {1: t_axis},
        "token_type_ids": {1: t_axis},
        "attention_mask": {1: t_axis},
        "pixel_mask": {1: h_axis, 2: w_axis},
        "pixel_values": {2: h_axis, 3: w_axis},
    }

    custom_table = {
        torch.ops.aten._is_all_true.default: _is_all_true,
    }
    if hasattr(torch.ops.aten, "_is_any_true"):
        custom_table[torch.ops.aten._is_any_true.default] = _is_any_true

    print("Exporting dynamic ONNX graph with torch.export (dynamo=True)...")
    wrapper = Wrapper(model).eval()
    with torch.no_grad():
        onnx_program = torch.onnx.export(
            wrapper,
            args,
            input_names=input_names,
            output_names=["logits", "pred_boxes"],
            dynamic_shapes=dynamic_shapes,
            dynamo=True,
            external_data=False,
            custom_translation_table=custom_table,
        )

    print("Converting to pure FP16 and reconciling Cast attributes...")
    out_fp32 = os.path.join(out_dir, "gdino_fp32.onnx")
    onnx.save(onnx_program.model_proto, out_fp32)
    fp32_ops = [
        "LayerNormalization",
        "Softmax",
        "ReduceMean",
        "ReduceSum",
        "Pow",
        "Sqrt",
        "Div",
        "Exp",
        "Erf",
    ]
    m_fp16 = float16.convert_float_to_float16(
        onnx_program.model_proto,
        keep_io_types=False,
        disable_shape_infer=True,
        op_block_list=float16.DEFAULT_OP_BLOCK_LIST + fp32_ops,
    )
    m_fp16 = fix_fp16_casts(m_fp16)

    out_onnx = os.path.join(out_dir, "gdino.onnx")
    onnx.save(m_fp16, out_onnx)
    print(f"Done! Saved {out_onnx} & gdino.json | Inputs: {input_names}")

if __name__ == "__main__":
    main()

