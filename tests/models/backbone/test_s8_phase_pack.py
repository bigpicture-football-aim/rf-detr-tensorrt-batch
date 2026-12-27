# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Unit tests for PhasePackedS8Branch and ModelConfig window_block_indexes wiring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import RFDETRMediumConfig, TrainConfig
from rfdetr.models._defaults import ModelDefaults
from rfdetr.models.backbone.backbone import Backbone
from rfdetr.models.backbone.projector import PhasePackedS8Branch
from rfdetr.models.lwdetr import build_model
from rfdetr.models.weights import _filter_intentional_keys
from rfdetr.utilities.tensors import NestedTensor


def _tiny_backbone_kwargs(**overrides: object) -> dict[str, object]:
    """Return minimal keyword arguments for a fast CPU Backbone."""
    kwargs: dict[str, object] = {
        "name": "dinov2_windowed_small",
        "out_channels": 64,
        "out_feature_indexes": [3, 6, 9, 12],
        "projector_scale": ["P4"],
        "layer_norm": True,
        "target_shape": (128, 128),
        "load_dinov2_weights": False,
        "patch_size": 16,
        "num_windows": 2,
        "positional_encoding_size": 8,
    }
    kwargs.update(overrides)
    return kwargs


class TestPhasePackedS8Branch:
    """Direct unit tests for the RGB stride-8 phase-packed residual stem."""

    @pytest.mark.parametrize(
        ("height", "width"),
        [
            (128, 128),
            (192, 192),
            (128, 224),
            (224, 128),
        ],
    )
    def test_zero_init_identity_and_p4_output_shape(self, height: int, width: int) -> None:
        """At initialization the branch emits exact zeros on the stride-16 P4 grid for square and rectangular inputs."""
        branch = PhasePackedS8Branch(in_channels=3, out_channels=64)
        images = torch.randn(2, 3, height, width)

        residual = branch(images)

        assert residual.shape == (2, 64, height // 16, width // 16)
        assert torch.equal(residual, torch.zeros_like(residual))

    def test_gradients_wake_up_projection_on_first_step_and_stem_on_second(self) -> None:
        """Zero-initialized final 1x1 conv receives non-zero gradients on step 1 and propagates to stem on step 2."""
        torch.manual_seed(0)
        branch = PhasePackedS8Branch(in_channels=3, out_channels=32)
        optimizer = torch.optim.SGD(branch.parameters(), lr=0.1)
        images = torch.randn(2, 3, 64, 64)
        target = torch.ones(2, 32, 4, 4)

        # Step 1: output is zero, final projection receives non-zero gradient.
        loss_step1 = (branch(images) - target).pow(2).mean()
        loss_step1.backward()
        final_proj = branch.pack[-1]
        assert isinstance(final_proj, torch.nn.Conv2d)
        assert final_proj.weight.grad is not None
        assert float(final_proj.weight.grad.abs().max()) > 0.0
        optimizer.step()
        optimizer.zero_grad()

        # Step 2: after the first update, residual is non-zero and stem receives gradients.
        residual_step2 = branch(images)
        assert float(residual_step2.detach().abs().max()) > 0.0
        loss_step2 = (residual_step2 - target).pow(2).mean()
        loss_step2.backward()
        stem_conv = branch.stem[0]
        assert isinstance(stem_conv, torch.nn.Conv2d)
        assert stem_conv.weight.grad is not None
        assert float(stem_conv.weight.grad.abs().max()) > 0.0


class TestBackboneS8PhasePackIntegration:
    """Tests for PhasePackedS8Branch attached inside Backbone."""

    def test_backbone_with_s8_matches_baseline_at_init_and_diverges_when_active(self) -> None:
        """Attaching s8_phase_pack leaves P4 identical at step 0 and shifts it in eager and export mode once active."""
        torch.manual_seed(7)
        base_backbone = Backbone(**_tiny_backbone_kwargs(s8_phase_pack=False)).eval()
        s8_backbone = Backbone(**_tiny_backbone_kwargs(s8_phase_pack=True)).eval()
        s8_backbone.load_state_dict(base_backbone.state_dict(), strict=False)

        images = torch.randn(1, 3, 128, 128)
        mask = torch.zeros(1, 128, 128, dtype=torch.bool)
        nested = NestedTensor(images, mask, no_padding=True)

        with torch.no_grad():
            base_out, _ = base_backbone(nested)
            s8_out, _ = s8_backbone(nested)
        assert torch.allclose(s8_out[0].tensors, base_out[0].tensors, atol=1e-6)

        # Activate the residual projection and verify both eager and export paths include it identically.
        assert s8_backbone.s8_phase_pack is not None
        final_proj = s8_backbone.s8_phase_pack.pack[-1]
        assert isinstance(final_proj, torch.nn.Conv2d)
        with torch.no_grad():
            final_proj.weight.fill_(0.05)
            assert final_proj.bias is not None
            final_proj.bias.fill_(0.25)

            eager_out, _ = s8_backbone(nested)
            assert not torch.allclose(eager_out[0].tensors, base_out[0].tensors, atol=1e-4)

            s8_backbone.export()
            export_feats, _, _ = s8_backbone(images)
            assert torch.allclose(export_feats[0], eager_out[0].tensors, atol=1e-5)

    def test_s8_phase_pack_parameters_stay_outside_encoder_lr_group(self) -> None:
        """s8_phase_pack parameters are excluded from encoder-decayed LR pairs so they train at full neck LR."""
        backbone = Backbone(**_tiny_backbone_kwargs(s8_phase_pack=True))
        args = SimpleNamespace(
            out_feature_indexes=[3, 6, 9, 12],
            lr_encoder=5e-5,
            lr_vit_layer_decay=0.8,
            lr_component_decay=0.7,
            weight_decay=1e-4,
        )

        encoder_pairs = backbone.get_named_param_lr_pairs(args, prefix="backbone.0")

        assert any("backbone.0.encoder" in key for key in encoder_pairs)
        assert not any("s8_phase_pack" in key for key in encoder_pairs)

    def test_s8_phase_pack_rejects_non_16_patch_size_or_missing_p4(self) -> None:
        """Backbone raises ValueError when s8_phase_pack is requested without patch_size=16 and a P4 scale."""
        with pytest.raises(ValueError, match="patch_size=16"):
            Backbone(**_tiny_backbone_kwargs(patch_size=14, s8_phase_pack=True))

        with pytest.raises(ValueError, match="P4"):
            Backbone(**_tiny_backbone_kwargs(projector_scale=["P3"], s8_phase_pack=True))


class TestConfigNamespaceAndWeightLoading:
    """Tests for ModelConfig, namespace forwarding, build_model, and partial-load filtering."""

    def test_model_config_and_namespace_forward_s8_and_window_block_indexes(self) -> None:
        """ModelConfig validates and forwards s8_phase_pack and explicit window_block_indexes into build_model."""
        windowed_for_g2 = [0, 1, 2, 4, 5, 6, 7, 8, 10, 11]  # global blocks [3, 9]
        mc = RFDETRMediumConfig(
            pretrain_weights=None,
            resolution=128,
            positional_encoding_size=8,
            num_windows=2,
            num_classes=7,
            num_queries=32,
            s8_phase_pack=True,
            window_block_indexes=windowed_for_g2,
        )
        tc = TrainConfig(dataset_dir=".", output_dir=".")
        ns = _namespace_from_configs(mc, tc)

        assert ns.s8_phase_pack is True
        assert ns.window_block_indexes == windowed_for_g2

        model = build_model(ns)
        assert not isinstance(model, tuple)
        assert model.backbone[0].s8_phase_pack is not None
        assert model.backbone[0].encoder.encoder.config.window_block_indexes == windowed_for_g2

    def test_namespace_preserves_model_defaults_window_block_indexes_when_config_omits_it(self) -> None:
        """Leaving ModelConfig.window_block_indexes as None preserves an explicit ModelDefaults override."""
        mc = RFDETRMediumConfig(pretrain_weights=None, resolution=128, positional_encoding_size=8)
        tc = TrainConfig(dataset_dir=".", output_dir=".")
        defaults = ModelDefaults(window_block_indexes=[0, 1, 2, 4, 5, 7, 8, 10, 11])

        ns = _namespace_from_configs(mc, tc, defaults=defaults)

        assert ns.window_block_indexes == [0, 1, 2, 4, 5, 7, 8, 10, 11]

    @pytest.mark.parametrize(
        "bad_indexes",
        [
            [-1, 0],
            [0, 1, 1],
            [True, 0],
        ],
    )
    def test_model_config_rejects_invalid_window_block_indexes(self, bad_indexes: list[object]) -> None:
        """Duplicate, negative, or boolean window_block_indexes are rejected at config validation time."""
        with pytest.raises(ValueError):
            RFDETRMediumConfig(pretrain_weights=None, window_block_indexes=bad_indexes)  # type: ignore[arg-type]

    def test_model_config_rejects_s8_phase_pack_with_incompatible_architecture(self) -> None:
        """ModelConfig rejects s8_phase_pack when patch_size != 16 or P4 is absent from projector_scale."""
        with pytest.raises(ValueError, match="s8_phase_pack"):
            RFDETRMediumConfig(pretrain_weights=None, patch_size=14, s8_phase_pack=True)

        with pytest.raises(ValueError, match="s8_phase_pack"):
            RFDETRMediumConfig(pretrain_weights=None, projector_scale=["P3"], s8_phase_pack=True)

    def test_filter_intentional_keys_ignores_s8_phase_pack_missing_keys_only(self) -> None:
        """Loading pretrained weights without s8_phase_pack suppresses warnings for s8 keys but keeps encoder misses."""
        keys = [
            "backbone.0.s8_phase_pack.stem.0.weight",
            "backbone.0.s8_phase_pack.pack.3.bias",
            "backbone.0.encoder.encoder.layer.0.attention.query.weight",
        ]

        remaining = _filter_intentional_keys(keys)

        assert remaining == ["backbone.0.encoder.encoder.layer.0.attention.query.weight"]
