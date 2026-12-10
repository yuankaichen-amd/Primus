###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Qwen4-MoE (``qwen4_moe``) builder + ``model_provider`` (GLM-5.3 layout)."""

from typing import Optional

from megatron.core.transformer.spec_utils import import_module
from megatron.training import get_args, print_rank_0
from megatron.training.arguments import core_transformer_config_from_args

from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_layer_specs import (
    get_qwen4_moe_runtime_decoder_spec,
)
from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_model import Qwen4MoeModel
from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_transformer_config import (
    Qwen4MoeTransformerConfig,
)


def qwen4_moe_builder(
    args,
    pre_process,
    post_process,
    vp_stage=None,
    config: Optional[Qwen4MoeTransformerConfig] = None,
    pg_collection=None,
):
    print_rank_0("[Primus:Qwen4-MoE] building Qwen4MoeModel...")
    if config is None:
        config = core_transformer_config_from_args(args, config_class=Qwen4MoeTransformerConfig)
    assert not args.use_legacy_models, "Qwen4-MoE requires use_legacy_models=False (Mcore-only)."
    if not config.ple_hf_checkpoint:
        config.ple_hf_checkpoint = getattr(args, "hf_checkpoint", None) or getattr(args, "load_hf_dir", None)

    if args.spec is not None:
        decoder_spec = import_module(args.spec)
    else:
        decoder_spec = get_qwen4_moe_runtime_decoder_spec(config=config, vp_stage=vp_stage)

    return Qwen4MoeModel(
        config=config,
        transformer_layer_spec=decoder_spec,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=args.fp16_lm_cross_entropy,
        parallel_output=True,
        share_embeddings_and_output_weights=not args.untie_embeddings_and_output_weights,
        pg_collection=pg_collection,
        vp_stage=vp_stage,
    )


def model_provider(
    model_builder=None,
    pre_process: bool = True,
    post_process: bool = True,
    vp_stage: Optional[int] = None,
    config: Optional[Qwen4MoeTransformerConfig] = None,
    pg_collection=None,
):
    if model_builder is None:
        model_builder = qwen4_moe_builder
    args = get_args()
    return model_builder(args, pre_process, post_process, vp_stage, config=config, pg_collection=pg_collection)
