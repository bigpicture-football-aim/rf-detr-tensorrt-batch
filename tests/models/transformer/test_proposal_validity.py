# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for two-stage encoder proposal border validity, invalid-token masking, and class ranking bias."""

from __future__ import annotations

import pytest
import torch
from torch import Tensor, nn

from rfdetr.models._transformer_ops import gen_encoder_output_proposals
from rfdetr.models.math import MLP
from rfdetr.models.transformer import Transformer


class _ConstantBiasClassHead(nn.Module):
    """Returns fixed logits per token to exercise two-stage TopK selection deterministically."""

    def __init__(self, logits: Tensor) -> None:
        super().__init__()
        self.register_buffer("logits", logits)

    def forward(self, x: Tensor) -> Tensor:
        """Return the preconfigured logits matching the batch dimension of *x*."""
        return self.logits.expand(x.shape[0], -1, -1)


def _make_two_stage_transformer(
    *,
    hidden_dim: int = 16,
    num_queries: int = 4,
    group_detr: int = 1,
    two_stage_class_ranking_bias: list[float] | None = None,
) -> Transformer:
    """Build a minimal single-level two-stage ``Transformer`` for unit tests.

    Args:
        hidden_dim: Embedding dimension.
        num_queries: Queries selected per group.
        group_detr: Number of parallel training groups.
        two_stage_class_ranking_bias: Optional additive per-class TopK ranking bias.

    Returns:
        A configured ``Transformer`` with identity-sized projection heads attached.

    Examples:
        >>> tr = _make_two_stage_transformer(hidden_dim=8, num_queries=2)
        >>> tr.num_queries
        2
    """
    transformer = Transformer(
        d_model=hidden_dim,
        num_queries=num_queries,
        num_decoder_layers=1,
        sa_nhead=4,
        ca_nhead=4,
        num_feature_levels=1,
        dec_n_points=1,
        return_intermediate_dec=True,
        lite_refpoint_refine=True,
        two_stage=True,
        bbox_reparam=True,
        group_detr=group_detr,
        two_stage_class_ranking_bias=two_stage_class_ranking_bias,
    )
    transformer.enc_out_class_embed = nn.ModuleList([nn.Linear(hidden_dim, 4) for _ in range(group_detr)])
    transformer.enc_out_bbox_embed = nn.ModuleList([MLP(hidden_dim, hidden_dim, 4, 3) for _ in range(group_detr)])
    return transformer


class TestEncoderProposalBorderValidity:
    """Perimeter tokens on high-resolution feature grids (e.g. 56x56, 46x80) must remain valid."""

    @pytest.mark.parametrize(
        ("height", "width"),
        [
            pytest.param(56, 56, id="square-896-p4"),
            pytest.param(46, 80, id="canvas-736x1280-p4"),
            pytest.param(80, 46, id="canvas-1280x736-p4"),
        ],
    )
    @pytest.mark.parametrize("unsigmoid", [False, True], ids=["reparam", "unsigmoid"])
    def test_border_ring_tokens_stay_valid_on_large_grids(self, height: int, width: int, unsigmoid: bool) -> None:
        """Every unpadded cell on a >=51-cell grid keeps non-zero memory and finite proposals."""
        tokens = height * width
        memory = torch.ones(1, tokens, 8)
        output_memory, output_proposals = gen_encoder_output_proposals(
            memory,
            memory_padding_mask=None,
            spatial_shapes=[(height, width)],
            unsigmoid=unsigmoid,
        )

        # No border token may be zeroed out or masked to infinity when unpadded.
        assert torch.all(output_memory == 1.0), "Border tokens were erroneously zeroed out"
        assert torch.all(torch.isfinite(output_proposals)), "Border proposals contain non-finite values"
        if not unsigmoid:
            assert torch.all(output_proposals[..., 2:] > 0.0), "Border proposals have zero width/height"
            assert torch.isclose(output_proposals[0, 0, 0], torch.tensor(0.5 / width))
            assert torch.isclose(output_proposals[0, width - 1, 0], torch.tensor((width - 0.5) / width))

    def test_padded_tokens_remain_masked_out(self) -> None:
        """Padded cells outside the valid region must still be zeroed in memory and proposals."""
        height, width = 8, 8
        padding_mask = torch.zeros(1, height, width, dtype=torch.bool)
        padding_mask[:, 6:, :] = True
        padding_mask[:, :, 5:] = True
        memory = torch.ones(1, height * width, 8)

        output_memory, output_proposals = gen_encoder_output_proposals(
            memory,
            memory_padding_mask=padding_mask.flatten(1),
            spatial_shapes=[(height, width)],
            unsigmoid=False,
        )

        flat_mask = padding_mask.flatten(1)
        assert torch.all(output_memory[flat_mask] == 0.0)
        assert torch.all(output_proposals[flat_mask] == 0.0)
        assert torch.all(output_memory[~flat_mask] == 1.0)
        assert torch.all(output_proposals[~flat_mask][..., 2:] > 0.0)


class TestTwoStageInvalidProposalMasking:
    """Padded/invalid encoder tokens must never outrank valid tokens in two-stage TopK selection."""

    @pytest.mark.parametrize(
        ("training", "group_detr"),
        [
            pytest.param(False, 1, id="eval-loop"),
            pytest.param(True, 2, id="train-batched-groups"),
        ],
    )
    def test_padded_tokens_never_enter_topk_even_with_higher_bias(self, training: bool, group_detr: int) -> None:
        """Invalid padded positions get -inf ranking score even if zeroed features yield higher class logits."""
        torch.manual_seed(0)
        height, width, hidden_dim, num_queries = 4, 4, 16, 4
        transformer = _make_two_stage_transformer(hidden_dim=hidden_dim, num_queries=num_queries, group_detr=group_detr)
        transformer.train(training)

        # Mark bottom 2 rows (indices 8..15) as padded; only indices 0..7 are valid.
        mask = torch.zeros(1, height, width, dtype=torch.bool)
        mask[:, 2:, :] = True
        src = torch.ones(1, hidden_dim, height, width)
        pos = torch.zeros(1, hidden_dim, height, width)

        # Craft linear heads where zeroed (padded) inputs score higher (+5.0) than non-zero valid inputs (-1.0).
        with torch.no_grad():
            for head in transformer.enc_output:
                head.weight.zero_()
                head.bias.zero_()
            for norm in transformer.enc_output_norm:
                norm.weight.fill_(1.0)
                norm.bias.zero_()
            for cls_head in transformer.enc_out_class_embed:
                cls_head.weight.zero_()
                cls_head.bias.fill_(5.0)
            # Replace class head on non-batched path? Keep real nn.Linear so batched path stays eligible!
            # Make enc_output map non-zero valid tokens to +1 on dim 0 and zero padded tokens to 0,
            # then give dim 0 a negative class weight so valid tokens have lower raw logits than padded tokens.
            for head in transformer.enc_output:
                head.weight[0, 0] = 1.0
                head.weight[1, 0] = -1.0
            for cls_head in transformer.enc_out_class_embed:
                cls_head.weight[0, 0] = -6.0
                cls_head.bias.fill_(5.0)
            for box_mlp in transformer.enc_out_bbox_embed:
                for layer in box_mlp.layers:
                    layer.weight.zero_()
                    layer.bias.zero_()

        if training and group_detr > 1:
            assert transformer._two_stage_batching_eligible()

        refpoint_embed = torch.zeros(num_queries * group_detr, 4)
        query_feat = torch.zeros(num_queries * group_detr, hidden_dim)
        _, _, _, boxes_ts, _ = transformer([src], [mask], [pos], refpoint_embed, query_feat)

        # Valid proposals have w=h=0.05; padded proposals have w=h=0.0.
        assert boxes_ts is not None
        assert torch.all(boxes_ts[..., 2:] > 0.0), "Padded invalid tokens leaked into two-stage TopK selection"


class TestTwoStageClassRankingBias:
    """Optional additive class ranking bias steers TopK selection without mutating output class logits."""

    def test_ranking_bias_promotes_preferred_class_without_changing_logits(self) -> None:
        """Adding +5.0 bias to class 0 makes a class-0 token beat a higher-scoring class-2 token in TopK."""
        torch.manual_seed(0)
        height, width, hidden_dim, num_queries = 2, 2, 16, 1
        logits = torch.full((1, height * width, 4), -10.0)
        # Token 0: class 0 at -1.0 (with +5.0 bias -> +4.0, wins TopK)
        logits[0, 0, 0] = -1.0
        # Token 3: class 2 at +1.0 (with +0.0 bias -> +1.0, loses to token 0)
        logits[0, 3, 2] = 1.0

        transformer = _make_two_stage_transformer(
            hidden_dim=hidden_dim,
            num_queries=num_queries,
            group_detr=1,
            two_stage_class_ranking_bias=[5.0, 0.0, 0.0],
        )
        transformer.eval()
        transformer.enc_out_class_embed = nn.ModuleList([_ConstantBiasClassHead(logits)])
        with torch.no_grad():
            for layer in transformer.enc_out_bbox_embed[0].layers:
                layer.weight.zero_()
                layer.bias.zero_()

        src = torch.zeros(1, hidden_dim, height, width)
        mask = torch.zeros(1, height, width, dtype=torch.bool)
        pos = torch.zeros(1, hidden_dim, height, width)
        refpoint_embed = torch.zeros(num_queries, 4)
        query_feat = torch.zeros(num_queries, hidden_dim)

        _, _, _, boxes_ts, _ = transformer([src], [mask], [pos], refpoint_embed, query_feat)
        assert boxes_ts is not None
        # Token 0 sits at cell (x=0, y=0) -> cx=0.25, cy=0.25 (token 3 sits at 0.75, 0.75).
        torch.testing.assert_close(boxes_ts[0, 0, :2], torch.tensor([0.25, 0.25]))
        # Bias buffer must be non-persistent so existing checkpoints load unchanged.
        assert "_two_stage_class_ranking_bias" not in transformer.state_dict()

    def test_ranking_bias_batched_group_selection_preserves_unbiased_cls_logits(self) -> None:
        """In training batched group selection, ranking bias steers TopK while cls_ts keeps raw unbiased logits."""
        torch.manual_seed(0)
        height, width, hidden_dim, num_queries, group_detr = 2, 2, 16, 1, 2
        transformer = _make_two_stage_transformer(
            hidden_dim=hidden_dim,
            num_queries=num_queries,
            group_detr=group_detr,
            two_stage_class_ranking_bias=[5.0, 0.0, 0.0],
        )
        transformer.train()
        assert transformer._two_stage_batching_eligible()

        # Make token 0 emit class 0 = -1.0 (beats token 3 after +5.0 bias -> +4.0), token 3 emit class 2 = +1.0.
        src = torch.zeros(1, hidden_dim, height, width)
        src[0, 0, 0, 0] = 1.0
        src[0, 1, 1, 1] = 1.0
        mask = torch.zeros(1, height, width, dtype=torch.bool)
        pos = torch.zeros(1, hidden_dim, height, width)

        with torch.no_grad():
            for head in transformer.enc_output:
                head.weight.copy_(torch.eye(hidden_dim))
                head.bias.zero_()
            for norm in transformer.enc_output_norm:
                norm.weight.fill_(1.0)
                norm.bias.zero_()
            for cls_head in transformer.enc_out_class_embed:
                cls_head.weight.zero_()
                cls_head.bias.fill_(-10.0)
                cls_head.weight[0, 0] = 2.0  # boosted on token 0 -> raw logit < 0, biased logit > token 3
                cls_head.weight[2, 1] = 3.0  # boosted on token 3 -> higher raw logit than token 0
            for box_mlp in transformer.enc_out_bbox_embed:
                for layer in box_mlp.layers:
                    layer.weight.zero_()
                    layer.bias.zero_()

        refpoint_embed = torch.zeros(num_queries * group_detr, 4)
        query_feat = torch.zeros(num_queries * group_detr, hidden_dim)
        _, _, _, boxes_ts, cls_ts = transformer([src], [mask], [pos], refpoint_embed, query_feat)

        assert boxes_ts is not None and cls_ts is not None
        # Both groups pick token 0 (cx=0.25, cy=0.25).
        torch.testing.assert_close(boxes_ts[0, :, :2], torch.tensor([[0.25, 0.25], [0.25, 0.25]]))
        # Returned cls_ts carries the raw (unbiased) class-0 logit (< 0), not the +5.0 biased score.
        assert torch.all(cls_ts[0, :, 0] < 0.0)

    def test_ranking_bias_longer_than_classes_raises(self) -> None:
        """A ranking bias with more entries than model logit classes raises ValueError."""
        transformer = _make_two_stage_transformer(
            hidden_dim=16,
            num_queries=1,
            group_detr=1,
            two_stage_class_ranking_bias=[1.0, 2.0, 3.0, 4.0, 5.0],
        )
        transformer.eval()
        with pytest.raises(ValueError, match="two_stage_class_ranking_bias length"):
            transformer._two_stage_ranking_scores(torch.zeros(1, 4, 4), None)
