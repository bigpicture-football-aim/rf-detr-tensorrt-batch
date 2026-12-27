# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for FusedAdamWEMA epoch-schedule sync and opt-in Wave B training controls."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import RFDETRMediumConfig, TrainConfig
from rfdetr.datasets._coco_transforms import (
    _build_train_resize_config,
    make_coco_transforms_square_div_64,
)
from rfdetr.models.criterion import SetCriterion
from rfdetr.models.lwdetr import build_criterion_and_postprocessors
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.training.callbacks.ema import RFDETREMACallback
from rfdetr.training.fused_adamw_ema import FusedAdamWEMA
from rfdetr.utilities.tensors import NestedTensor
from tests.training.helpers import _base_train_config, _build_module


class TestFusedAdamWEMAScheduleSync:
    """FusedAdamWEMA must adopt epoch-resolved decay and tau from RFDETREMACallback."""

    def test_on_train_start_syncs_resolved_epoch_schedule_to_fused_optimizer(self) -> None:
        model = nn.Sequential(nn.Linear(4, 4))
        optimizer = FusedAdamWEMA(
            [{"params": list(model.parameters()), "lr": 1e-4}],
            named_parameters=dict(model.named_parameters()),
            model_buffers=dict(model.named_buffers()),
            max_grad_norm=0.1,
            ema_decay=0.993,
            ema_tau=100,
        )
        callback = RFDETREMACallback(decay=0.993, tau=100, horizon_epochs=2.0, tau_epochs=0.5)
        pl_module = SimpleNamespace(
            device=torch.device("cpu"),
            parameters=model.parameters,
            buffers=model.buffers,
            named_parameters=model.named_parameters,
            named_buffers=model.named_buffers,
            state_dict=model.state_dict,
            load_state_dict=model.load_state_dict,
            train=model.train,
            eval=model.eval,
            to=model.to,
            modules=model.modules,
            children=model.children,
            apply=model.apply,
        )
        trainer = SimpleNamespace(
            num_training_batches=356,
            accumulate_grad_batches=1,
            global_step=0,
            optimizers=[optimizer],
        )

        # Simulate Lightning lifecycle: on_fit_start attaches EMA copy, on_train_start resolves epoch schedule.
        callback._average_model = torch.optim.swa_utils.AveragedModel(model)
        callback._attach_fused_optimizer(trainer)  # type: ignore[arg-type]
        callback.on_train_start(trainer, pl_module)  # type: ignore[arg-type]

        expected_decay = 1.0 - 1.0 / (2.0 * 356)
        expected_tau = 0.5 * 356
        assert callback.resolved_decay == pytest.approx(expected_decay)
        assert callback.resolved_tau == pytest.approx(expected_tau)
        assert optimizer._ema_decay == pytest.approx(expected_decay)
        assert optimizer._ema_tau == pytest.approx(expected_tau)
        assert optimizer._effective_decay(1) == 0.0
        for num_averaged in (1, 10, 177, 711, 3559):
            assert optimizer._effective_decay(num_averaged + 1) == pytest.approx(
                callback._effective_decay(num_averaged)
            )


class TestMultiScaleAntialiasAndFinishing:
    """Per-batch multi-scale supports opt-in antialiasing and final-epoch nominal locking."""

    def test_multi_scale_antialias_forwarded_to_interpolate(self, tmp_path: Path) -> None:
        train_config = _base_train_config(
            tmp_path,
            multi_scale=True,
            expanded_scales=False,
            multi_scale_antialias=True,
        )
        module, _, _, _ = _build_module(train_config=train_config)
        module._trainer = SimpleNamespace(global_step=1, current_epoch=0, max_epochs=20)
        type(module).trainer = property(lambda self: self._trainer)

        samples = NestedTensor(torch.zeros(2, 3, 640, 640), torch.zeros(2, 640, 640, dtype=torch.bool))
        seen_antialias: list[bool] = []
        orig_interpolate = torch.nn.functional.interpolate

        def _spy(*args, **kwargs):
            if kwargs.get("mode") == "bilinear":
                seen_antialias.append(bool(kwargs.get("antialias", False)))
            return orig_interpolate(*args, **kwargs)

        with patch("rfdetr.training.module_model.F.interpolate", side_effect=_spy):
            module.on_train_batch_start((samples, [{}]), 0)

        assert seen_antialias == [True]

    def test_multi_scale_off_last_epochs_locks_to_nominal_resolution(self, tmp_path: Path) -> None:
        train_config = _base_train_config(
            tmp_path,
            multi_scale=True,
            expanded_scales=True,
            multi_scale_off_last_epochs=4,
        )
        module, _, _, _ = _build_module(train_config=train_config)
        nominal = module.model_config.resolution
        module._trainer = SimpleNamespace(global_step=7, current_epoch=16, max_epochs=20)
        type(module).trainer = property(lambda self: self._trainer)

        samples = NestedTensor(
            torch.zeros(2, 3, nominal + 64, nominal + 64),
            torch.zeros(2, nominal + 64, nominal + 64, dtype=torch.bool),
        )
        module.on_train_batch_start((samples, [{}]), 0)
        assert tuple(samples.tensors.shape[-2:]) == (nominal, nominal)


class TestAspectPreservingScaleJitterAndStrictAug:
    """Aspect-preserving jitter skips the 400-600 pre-shrink; strict_aug_config rejects broken entries."""

    def test_aspect_preserve_config_uses_random_resized_crop_without_preshrink(self) -> None:
        config = _build_train_resize_config(
            [896],
            square=True,
            scale_jitter=True,
            scale_jitter_aspect_preserve=True,
        )
        assert len(config) == 1
        branches = config[0]["OneOf"]["transforms"]
        assert len(branches) == 2
        branch_b = branches[1]
        assert "SmallestMaxSize" not in str(branch_b)
        assert "RandomResizedCrop" in str(branch_b)

    def test_aspect_preserve_pipeline_runs_on_720p_frame(self) -> None:
        transforms = make_coco_transforms_square_div_64(
            "train",
            896,
            multi_scale=False,
            aug_config={"HorizontalFlip": {"p": 0.5}},
            scale_jitter=True,
            scale_jitter_aspect_preserve=True,
            strict_aug_config=True,
            aug_min_visibility=0.3,
        )
        image = Image.fromarray(np.zeros((720, 1280, 3), dtype=np.uint8))
        target = {
            "boxes": torch.tensor([[100.0, 100.0, 140.0, 140.0]], dtype=torch.float32),
            "labels": torch.tensor([0], dtype=torch.int64),
            "area": torch.tensor([1600.0], dtype=torch.float32),
            "iscrowd": torch.tensor([0], dtype=torch.int64),
            "image_id": torch.tensor([1]),
            "orig_size": torch.tensor([720, 1280]),
            "size": torch.tensor([720, 1280]),
        }
        out_img, out_target = transforms(image, target)
        assert tuple(out_img.shape) == (3, 896, 896)
        assert out_target["boxes"].ndim == 2

    def test_strict_aug_config_raises_on_invalid_transform(self) -> None:
        with pytest.raises(RuntimeError, match="Failed to build required transform"):
            make_coco_transforms_square_div_64(
                "train",
                896,
                multi_scale=False,
                aug_config={"NonExistentTransformXYZ": {"p": 0.5}},
                scale_jitter=False,
                strict_aug_config=True,
            )


class TestPerClassBoxLossWeightsAndLossCoefs:
    """Per-class box weights downweight auxiliary regression without shrinking primary loss."""

    def test_loss_boxes_respects_per_class_weights_and_normalizer(self) -> None:
        matcher = HungarianMatcher(cost_class=2.0, cost_bbox=5.0, cost_giou=2.0)
        criterion_unweighted = SetCriterion(
            num_classes=4,
            matcher=matcher,
            weight_dict={"loss_ce": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0},
            focal_alpha=0.25,
            losses=["labels", "boxes", "cardinality"],
            ia_bce_loss=True,
        )
        criterion_primary_only = SetCriterion(
            num_classes=4,
            matcher=matcher,
            weight_dict={"loss_ce": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0},
            focal_alpha=0.25,
            losses=["labels", "boxes", "cardinality"],
            ia_bce_loss=True,
            box_loss_class_weights=[1.0, 1.0, 1.0, 0.0],
        )

        # Primary box has exact zero error; auxiliary class-3 box has large error.
        pred_boxes = torch.tensor([[[0.5, 0.5, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]]])
        target_boxes = torch.tensor([[0.5, 0.5, 0.1, 0.1], [0.8, 0.8, 0.2, 0.2]])
        targets = [{"boxes": target_boxes, "labels": torch.tensor([0, 3])}]
        indices = [(torch.tensor([0, 1]), torch.tensor([0, 1]))]
        outputs = {"pred_boxes": pred_boxes, "pred_logits": torch.zeros(1, 2, 4)}
        num_boxes = torch.tensor(2.0)

        unweighted = criterion_unweighted.loss_boxes(outputs, targets, indices, num_boxes)
        weighted = criterion_primary_only.loss_boxes(outputs, targets, indices, num_boxes)

        assert unweighted["loss_bbox"].item() > 0.5
        assert unweighted["loss_giou"].item() > 0.5
        assert weighted["loss_bbox"].item() == pytest.approx(0.0, abs=1e-6)
        assert weighted["loss_giou"].item() == pytest.approx(0.0, abs=1e-6)
        assert not criterion_primary_only._can_batch_detection_losses([], [])

    def test_giou_and_bbox_loss_coefs_flow_from_train_config(self) -> None:
        mc = RFDETRMediumConfig(num_classes=7, device="cpu")
        tc = TrainConfig(
            dataset_dir=".",
            output_dir=".",
            giou_loss_coef=3.0,
            bbox_loss_coef=7.5,
            box_loss_class_weights=[1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.25],
        )
        ns = _namespace_from_configs(mc, tc)
        criterion, _ = build_criterion_and_postprocessors(ns)
        assert criterion.weight_dict["loss_giou"] == pytest.approx(3.0)
        assert criterion.weight_dict["loss_bbox"] == pytest.approx(7.5)
        assert criterion._box_loss_class_weights is not None
        assert criterion._box_loss_class_weights.tolist() == pytest.approx([1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.25])
