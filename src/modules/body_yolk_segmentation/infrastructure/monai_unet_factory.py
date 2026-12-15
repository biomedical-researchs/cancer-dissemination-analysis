"""Builds the Model 1 network, loss, optimiser and (for fine-tuning) the LR scheduler."""

from __future__ import annotations

import torch
from monai.losses import DiceCELoss
from monai.networks.nets import UNet

from src.modules.body_yolk_segmentation.application.dtos.fine_tuning_config import FineTuningConfig
from src.modules.body_yolk_segmentation.application.dtos.training_config import TrainingConfig


class MonaiUNetFactory:
    """MONAI 2-D U-Net: 1 grayscale input channel -> 3 class logits (background, body, yolk)."""

    def build_model(self, config: TrainingConfig) -> torch.nn.Module:
        return UNet(
            spatial_dims=2,
            in_channels=config.in_channels,
            out_channels=config.out_channels,
            channels=tuple(config.unet_channels),
            strides=tuple(config.unet_strides),
            num_res_units=config.unet_num_res_units,
            norm=config.unet_norm,
            dropout=config.unet_dropout,
        )

    def build_loss(self, config: TrainingConfig) -> torch.nn.Module:
        # Labels arrive as (B, 1, H, W) integer class indices; softmax over the 3 logits.
        # include_background only affects the Dice term; cross-entropy always uses all classes.
        return DiceCELoss(
            to_onehot_y=True,
            softmax=True,
            include_background=config.dice_include_background,
            lambda_dice=config.lambda_dice,
            lambda_ce=config.lambda_ce,
        )

    def build_optimizer(self, model: torch.nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
        return torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    def build_scheduler(self, optimizer: torch.optim.Optimizer,
                        fine_tuning: FineTuningConfig) -> torch.optim.lr_scheduler.ReduceLROnPlateau:
        """Halves (``scheduler_factor``) the LR after ``scheduler_patience`` epochs without a higher
        validation foreground Dice, never below ``min_learning_rate``."""
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=fine_tuning.scheduler_mode,
            factor=fine_tuning.scheduler_factor,
            patience=fine_tuning.scheduler_patience,
            threshold=fine_tuning.scheduler_threshold,
            threshold_mode=fine_tuning.scheduler_threshold_mode,
            cooldown=fine_tuning.scheduler_cooldown,
            min_lr=fine_tuning.min_learning_rate,
        )

    @staticmethod
    def count_parameters(model: torch.nn.Module) -> int:
        return int(sum(p.numel() for p in model.parameters()))
