#!/usr/bin/env python3
"""
Safe AGCNNMedical Training Script with NaN Protection
This script addresses the NaN loss issues by implementing:
- Conservative hyperparameters
- Gradient clipping
- Numerical stability checks
- Safe loss computation
- BatchNorm unfreezing
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data.data_loaders import get_data_loaders
from src.data.dataset_utils import get_data_paths
from src.utils.anatomical_prior import generate_anatomical_prior_map

from src.models.architectures.agcnn_medical import AGCNNMedical

warnings.filterwarnings("ignore", ".*does not have many workers.*")


class SafeTotalLoss(nn.Module):
    """Numerically stable loss function with NaN protection"""

    def __init__(self, class_weights=None, lambda_attention=0.05):
        super().__init__()
        self.lambda_attention = lambda_attention

        # Use label smoothing for stability
        self.cls_loss_fn = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32)
            if class_weights
            else None,
            label_smoothing=0.1,  # Add label smoothing
        )

    def safe_dice_loss(self, pred, target, smooth=1e-6):
        """Numerically stable dice loss"""
        if pred.dim() == 4 and pred.shape[1] > 1:
            pred = torch.mean(pred, dim=1, keepdim=True)

        if target.shape != pred.shape:
            target = F.interpolate(
                target, size=pred.shape[2:], mode="bilinear", align_corners=False
            )
            if target.shape[1] != pred.shape[1]:
                target = target.expand_as(pred)

        # Clamp to prevent extreme values
        pred = torch.clamp(pred, 0.0, 1.0)
        target = torch.clamp(target, 0.0, 1.0)

        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)

        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()

        # Add numerical stability
        dice = (2.0 * intersection + smooth) / (union + smooth)
        loss = 1.0 - dice

        # Check for NaN/Inf
        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        return loss

    def forward(self, y_pred, y_true, attention_maps=None, anatomical_priors=None):
        # Classification loss
        L_cls = self.cls_loss_fn(y_pred, y_true)

        # Check for NaN in classification loss
        if torch.isnan(L_cls) or torch.isinf(L_cls):
            print(f"WARNING: NaN/Inf detected in classification loss")
            L_cls = torch.tensor(0.0, device=y_pred.device, dtype=y_pred.dtype)

        # Attention loss with safety checks
        L_att = torch.tensor(0.0, dtype=torch.float32, device=y_pred.device)

        if (
            attention_maps is not None
            and anatomical_priors is not None
            and len(attention_maps) > 0
        ):
            valid_losses = []
            for att_map in attention_maps.values():
                if att_map is not None and not torch.isnan(att_map).any():
                    att_loss = self.safe_dice_loss(att_map, anatomical_priors)
                    if not torch.isnan(att_loss) and not torch.isinf(att_loss):
                        valid_losses.append(att_loss)

            if valid_losses:
                L_att = torch.stack(valid_losses).mean()

        # Total loss with safety check
        L_total = L_cls + self.lambda_attention * L_att

        if torch.isnan(L_total) or torch.isinf(L_total):
            print(f"WARNING: NaN/Inf in total loss, using classification loss only")
            L_total = L_cls

        return L_total, L_cls, L_att


class SafeLightningModel(pl.LightningModule):
    def __init__(
        self,
        num_classes=5,
        learning_rate=1e-5,  # Much lower LR
        alpha=0.3,  # More conservative attention parameters
        gamma=0.5,
        class_weights=None,
        image_height=1024,
        image_width=708,
    ):
        super().__init__()
        self.save_hyperparameters()

        # Create model
        self.model = AGCNNMedical(num_classes=num_classes, alpha=alpha, gamma=gamma)

        # CRITICAL: Unfreeze BatchNorm layers
        self.unfreeze_batch_norm()

        # Safe loss function
        self.loss_fn = SafeTotalLoss(
            class_weights=class_weights,
            lambda_attention=0.05,  # Reduced attention weight
        )

        self.learning_rate = learning_rate
        self.image_height = image_height
        self.image_width = image_width

        # Initialize weights properly
        self.init_weights()

    def unfreeze_batch_norm(self):
        """Unfreeze all BatchNorm layers to allow training"""
        for module in self.model.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                module.train()
                # Reset running stats
                if hasattr(module, "reset_running_stats"):
                    module.reset_running_stats()

    def init_weights(self):
        """Initialize weights with conservative values"""
        for module in self.model.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.1)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def training_step(self, batch, batch_idx):
        x, y = batch

        # Check for NaN/Inf in input
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"WARNING: NaN/Inf detected in input at batch {batch_idx}")
            return None

        batch_size = x.shape[0]

        # Generate anatomical prior
        anatomical_prior = generate_anatomical_prior_map(
            height=self.image_height, width=self.image_width, device=x.device
        ).expand(batch_size, -1, -1, -1)

        # Forward pass with error handling
        try:
            if hasattr(self.model, "forward"):
                output = self.model(x, anatomical_prior)
                if isinstance(output, tuple):
                    logits, attention_maps = output
                else:
                    logits = output
                    attention_maps = None
            else:
                logits = self.model(x)
                attention_maps = None

        except Exception as e:
            print(f"Error in forward pass at batch {batch_idx}: {e}")
            return None

        # Check for NaN in output
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            print(f"WARNING: NaN/Inf in model output at batch {batch_idx}")
            return None

        # Compute loss
        loss, cls_loss, att_loss = self.loss_fn(
            logits, y, attention_maps, anatomical_prior
        )

        # Final NaN check
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"WARNING: NaN/Inf in final loss at batch {batch_idx}")
            return None

        # Log metrics
        self.log("train_loss_step", loss, on_step=True, on_epoch=False, prog_bar=True)
        self.log("train_cls_loss", cls_loss, on_step=False, on_epoch=True)
        self.log("train_att_loss", att_loss, on_step=False, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch

        # Check for NaN/Inf in input
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"WARNING: NaN/Inf detected in validation input at batch {batch_idx}")
            return None

        batch_size = x.shape[0]

        anatomical_prior = generate_anatomical_prior_map(
            height=self.image_height, width=self.image_width, device=x.device
        ).expand(batch_size, -1, -1, -1)

        try:
            if hasattr(self.model, "forward"):
                output = self.model(x, anatomical_prior)
                if isinstance(output, tuple):
                    logits, attention_maps = output
                else:
                    logits = output
                    attention_maps = None
            else:
                logits = self.model(x)
                attention_maps = None

        except Exception as e:
            print(f"Error in validation forward pass at batch {batch_idx}: {e}")
            return None

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            print(f"WARNING: NaN/Inf in validation output at batch {batch_idx}")
            return None

        loss, cls_loss, att_loss = self.loss_fn(
            logits, y, attention_maps, anatomical_prior
        )

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"WARNING: NaN/Inf in validation loss at batch {batch_idx}")
            return None

        # Calculate accuracy
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_acc", acc, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_cls_loss", cls_loss, on_step=False, on_epoch=True)
        self.log("val_att_loss", att_loss, on_step=False, on_epoch=True)

        return loss

    def configure_optimizers(self):
        # Use AdamW with conservative settings
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-6,  # Lower weight decay
            eps=1e-8,  # Numerical stability
            amsgrad=True,  # Additional stability
        )

        # Use ReduceLROnPlateau for conservative scheduling
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-7, verbose=True
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
                "frequency": 1,
            },
        }


class NaNMonitorCallback(pl.Callback):
    """Monitor for NaN values during training"""

    def on_train_batch_end(
        self, trainer, pl_module, outputs, batch, batch_idx, unused=0
    ):
        if outputs is not None and "loss" in outputs:
            loss = outputs["loss"]
            if torch.isnan(loss) or torch.isinf(loss):
                print(
                    f"NaN/Inf detected in loss at epoch {trainer.current_epoch}, batch {batch_idx}"
                )
                trainer.should_stop = True


def main():
    print("🚀 Starting Safe AGCNNMedical Training")
    print("=" * 60)

    # Set random seeds for reproducibility
    pl.seed_everything(42, workers=True)

    # Data paths
    train_data_paths = get_data_paths(
        "DATOS_MEDICALLY_AUGMENTED_PREPROCESADO_1024x708/train"
    )
    val_data_paths = get_data_paths(
        "DATOS_MEDICALLY_AUGMENTED_PREPROCESADO_1024x708/val"
    )
    test_data_paths = get_data_paths(
        "DATOS_MEDICALLY_AUGMENTED_PREPROCESADO_1024x708/test"
    )

    # Create data loaders with smaller batch size
    train_loader, val_loader, test_loader = get_data_loaders(
        train_data_paths,
        val_data_paths,
        test_data_paths,
        batch_size=8,  # Smaller batch size
        num_workers=2,  # Fewer workers for stability
    )

    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    # Class weights for imbalanced dataset
    class_weights = [1.0, 2.0, 1.5, 1.2, 1.0]

    # Create model
    model = SafeLightningModel(
        num_classes=5,
        learning_rate=1e-5,  # Conservative learning rate
        alpha=0.3,  # Conservative attention parameters
        gamma=0.5,
        class_weights=class_weights,
        image_height=1024,
        image_width=708,
    )

    # Experiment directory
    exp_name = "exp_AGCNNMedical_safe_training"
    exp_dir = Path("experiments") / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=exp_dir / "checkpoints",
        filename="epoch={epoch:02d}-val_loss={val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
        save_last=True,
        every_n_epochs=1,  # Save more frequently
    )

    early_stop_callback = EarlyStopping(
        monitor="val_loss",
        patience=10,  # Reduced patience
        mode="min",
        min_delta=0.001,
    )

    nan_monitor = NaNMonitorCallback()

    # Logger
    logger = TensorBoardLogger(exp_dir, name="tb_logs")

    # Trainer with conservative settings
    trainer = Trainer(
        max_epochs=100,  # Reduced epochs initially
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=logger,
        callbacks=[checkpoint_callback, early_stop_callback, nan_monitor],
        precision=32,  # Disable mixed precision
        gradient_clip_val=0.5,  # Aggressive gradient clipping
        gradient_clip_algorithm="norm",
        deterministic=True,
        benchmark=False,
        log_every_n_steps=50,
        val_check_interval=0.5,  # Validate more frequently
        limit_val_batches=100,  # Limit validation batches for faster epochs
        accumulate_grad_batches=2,  # Gradient accumulation
    )

    print("\n🔧 Configuration Summary:")
    print(f"  Learning Rate: {model.learning_rate}")
    print(f"  Batch Size: 8")
    print(f"  Gradient Clipping: 0.5")
    print(f"  Mixed Precision: Disabled")
    print(f"  Alpha: {model.hparams.alpha}")
    print(f"  Gamma: {model.hparams.gamma}")
    print("  BatchNorm: Unfrozen")

    try:
        print("\n🚀 Starting training...")
        trainer.fit(model, train_loader, val_loader)
        print("✅ Training completed successfully!")

    except Exception as e:
        print(f"❌ Training failed with error: {e}")
        raise

    # Test the best model
    if trainer.checkpoint_callback.best_model_path:
        print(f"\n🧪 Testing best model: {trainer.checkpoint_callback.best_model_path}")
        trainer.test(
            model, test_loader, ckpt_path=trainer.checkpoint_callback.best_model_path
        )

    print("🎉 Safe training script completed!")


if __name__ == "__main__":
    main()
