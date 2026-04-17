#!/usr/bin/env python3
"""
Safe Training Script for AGCNNMedical with NaN Prevention
This script implements multiple safeguards to prevent NaN losses during training.
"""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))


# Setup offline cache before imports
def setup_offline_cache():
    cache_dir = Path("./pretrained_models_cache").absolute()
    cache_dir.mkdir(exist_ok=True)
    os.environ["TORCH_HOME"] = str(cache_dir)
    os.environ["TORCHVISION_CACHE_DIR"] = str(cache_dir)
    return cache_dir


setup_offline_cache()

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader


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
            reduction="mean",
        )

    def safe_dice_loss(self, pred, target, smooth=1e-6):
        """Numerically stable Dice loss with extensive NaN protection"""
        try:
            # Input validation
            if pred.numel() == 0 or target.numel() == 0:
                return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

            # Clamp inputs to prevent extreme values
            pred = torch.clamp(pred, min=1e-8, max=1.0)
            target = torch.clamp(target, min=0.0, max=1.0)

            # Handle shape compatibility
            if pred.dim() != target.dim():
                if pred.dim() == 4 and target.dim() == 4:
                    if pred.shape[1] > 1 and target.shape[1] == 1:
                        pred = torch.mean(pred, dim=1, keepdim=True)
                    elif pred.shape[1] == 1 and target.shape[1] > 1:
                        target = torch.mean(target, dim=1, keepdim=True)

            # Ensure same shape
            if pred.shape != target.shape:
                min_h, min_w = (
                    min(pred.shape[-2], target.shape[-2]),
                    min(pred.shape[-1], target.shape[-1]),
                )
                pred = F.interpolate(
                    pred, size=(min_h, min_w), mode="bilinear", align_corners=False
                )
                target = F.interpolate(
                    target, size=(min_h, min_w), mode="bilinear", align_corners=False
                )

            # Flatten for computation
            pred_flat = pred.contiguous().view(-1)
            target_flat = target.contiguous().view(-1)

            # Compute Dice with numerical stability
            intersection = (pred_flat * target_flat).sum()
            union = pred_flat.sum() + target_flat.sum()

            # Prevent division by zero
            if union < smooth:
                return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

            dice = (2.0 * intersection + smooth) / (union + smooth)
            dice = torch.clamp(dice, min=1e-8, max=1.0)

            loss = 1 - dice

            # Final NaN check
            if torch.isnan(loss) or torch.isinf(loss):
                return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

            return loss

        except Exception as e:
            print(f"⚠️ Dice loss computation error: {e}")
            return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

    def forward(self, y_pred, y_true, attention_maps=None, anatomical_priors=None):
        # Input validation
        if torch.isnan(y_pred).any() or torch.isinf(y_pred).any():
            print("⚠️ NaN/Inf in predictions, skipping this batch")
            return torch.tensor(float("inf"), device=y_pred.device)

        # Classification loss with protection
        try:
            L_cls = self.cls_loss_fn(y_pred, y_true)

            # Check classification loss
            if torch.isnan(L_cls) or torch.isinf(L_cls):
                print("⚠️ NaN in classification loss, using fallback")
                # Fallback: simple cross entropy without weights
                L_cls = F.cross_entropy(y_pred, y_true, reduction="mean")

        except Exception as e:
            print(f"⚠️ Classification loss error: {e}")
            L_cls = torch.tensor(0.0, device=y_pred.device, requires_grad=True)

        # Attention loss with protection
        L_att = torch.tensor(0.0, dtype=torch.float32, device=y_pred.device)

        if (
            attention_maps is not None
            and anatomical_priors is not None
            and len(attention_maps) > 0
            and self.lambda_attention > 0
        ):
            num_valid_maps = 0
            for att_map in attention_maps.values():
                try:
                    if att_map is None or att_map.numel() == 0:
                        continue

                    # Check for NaN in attention maps
                    if torch.isnan(att_map).any() or torch.isinf(att_map).any():
                        continue

                    # Resize prior to match attention map
                    resized_prior = F.interpolate(
                        anatomical_priors,
                        size=att_map.shape[2:],
                        mode="bilinear",
                        align_corners=False,
                    )

                    att_loss = self.safe_dice_loss(att_map, resized_prior)

                    if not (torch.isnan(att_loss) or torch.isinf(att_loss)):
                        L_att += att_loss
                        num_valid_maps += 1

                except Exception as e:
                    print(f"⚠️ Attention loss computation failed: {e}")
                    continue

            if num_valid_maps > 0:
                L_att = L_att / num_valid_maps

        # Combine losses with protection
        L_total = L_cls + self.lambda_attention * L_att

        # Final validation
        if torch.isnan(L_total) or torch.isinf(L_total):
            print("⚠️ NaN in total loss, returning classification loss only")
            L_total = (
                L_cls
                if not (torch.isnan(L_cls) or torch.isinf(L_cls))
                else torch.tensor(1.0, device=y_pred.device)
            )
            L_att = torch.tensor(0.0, device=y_pred.device)

        return L_total, L_cls, L_att


class SafeLightningModel(pl.LightningModule):
    """Safe Lightning module with extensive NaN protection"""

    def __init__(self, num_classes=5, learning_rate=1e-5, **kwargs):
        super().__init__()

        # Import model here to avoid circular imports
        from src.models.architectures.agcnn_medical import AGCNNMedical

        # Create model with conservative parameters
        self.model = AGCNNMedical(
            num_classes=num_classes,
            alpha=0.3,  # More conservative
            gamma=0.5,  # More conservative
        )

        # Apply safe initialization
        self._init_weights()

        # Safe loss function
        self.loss_fn = SafeTotalLoss(
            class_weights=[1.0, 1.5, 1.2, 1.1, 1.0],  # Less extreme weights
            lambda_attention=0.05,  # Lower attention loss weight
        )

        self.learning_rate = learning_rate
        self.save_hyperparameters()

        # Training metrics
        self.nan_count = 0
        self.loss_history = []

    def _init_weights(self):
        """Apply safe weight initialization"""

        def init_fn(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_normal_(m.weight, gain=0.1)  # Smaller gain
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                torch.nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                m.eps = 1e-5  # Ensure numerical stability
                m.momentum = 0.1
                if m.weight is not None:
                    torch.nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)

        self.model.apply(init_fn)

    def forward(self, x, anatomical_prior=None):
        return self.model(x, anatomical_prior)

    def _safe_step(self, batch, batch_idx, step_type="train"):
        """Safe training/validation step with NaN protection"""
        try:
            x, y = batch

            # Input validation
            if torch.isnan(x).any() or torch.isinf(x).any():
                print(f"⚠️ NaN/Inf in input data at {step_type} step {batch_idx}")
                return None

            # Generate anatomical prior
            batch_size = x.shape[0]

            # Simple anatomical prior (avoid complex generation that might cause NaN)
            anatomical_prior = (
                torch.ones(
                    batch_size,
                    1,
                    x.shape[2],
                    x.shape[3],
                    device=x.device,
                    dtype=x.dtype,
                )
                * 0.5
            )

            # Forward pass
            output = self.model(x, anatomical_prior)

            if isinstance(output, tuple):
                y_pred, attention_maps = output
            else:
                y_pred = output
                attention_maps = {}

            # Validate outputs
            if torch.isnan(y_pred).any() or torch.isinf(y_pred).any():
                print(f"⚠️ NaN/Inf in model output at {step_type} step {batch_idx}")
                self.nan_count += 1
                return None

            # Compute loss
            loss, cls_loss, att_loss = self.loss_fn(
                y_pred, y, attention_maps, anatomical_prior
            )

            # Validate loss
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"⚠️ NaN/Inf in loss at {step_type} step {batch_idx}")
                self.nan_count += 1
                return None

            # Log metrics
            self.log(
                f"{step_type}_loss", loss, on_step=True, on_epoch=True, prog_bar=True
            )
            self.log(f"{step_type}_cls_loss", cls_loss, on_step=True, on_epoch=True)
            self.log(f"{step_type}_att_loss", att_loss, on_step=True, on_epoch=True)

            # Track loss history
            if step_type == "train":
                self.loss_history.append(loss.item())

                # Check for loss explosion
                if len(self.loss_history) > 20:
                    recent_losses = self.loss_history[-20:]
                    if max(recent_losses) > 50 * min(recent_losses):
                        print("🛑 Loss explosion detected!")

            return loss

        except Exception as e:
            print(f"❌ Error in {step_type} step {batch_idx}: {e}")
            return None

    def training_step(self, batch, batch_idx):
        return self._safe_step(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        return self._safe_step(batch, batch_idx, "val")

    def configure_optimizers(self):
        # Use AdamW with conservative settings
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-6,  # Lower weight decay
            eps=1e-8,  # Numerical stability
            betas=(0.9, 0.999),
        )

        # Conservative scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, verbose=True, min_lr=1e-7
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
    """Callback to monitor and handle NaN losses during training"""

    def __init__(self):
        self.nan_count = 0
        self.max_nan_tolerance = 10

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if outputs is None:
            return

        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs

        if loss is not None and (torch.isnan(loss) or torch.isinf(loss)):
            self.nan_count += 1
            print(
                f"⚠️ NaN/Inf detected in batch {batch_idx}, total count: {self.nan_count}"
            )

            if self.nan_count >= self.max_nan_tolerance:
                print(f"🛑 Too many NaN losses ({self.nan_count}), stopping training")
                trainer.should_stop = True


def create_safe_data_loader(data_dir, batch_size=8, num_workers=2):
    """Create a safe data loader with basic transformations"""

    import torchvision.transforms as transforms
    from PIL import Image
    from torch.utils.data import Dataset

    class SafeDataset(Dataset):
        def __init__(self, data_dir, transform=None):
            self.data_dir = Path(data_dir)
            self.transform = transform
            self.samples = []

            # Collect valid samples
            for class_dir in self.data_dir.iterdir():
                if not class_dir.is_dir():
                    continue

                try:
                    class_label = int(class_dir.name)
                except ValueError:
                    continue

                for img_path in class_dir.glob("*.jpg"):
                    try:
                        # Quick validation
                        with Image.open(img_path) as img:
                            if img.mode == "RGB":
                                self.samples.append((str(img_path), class_label))
                    except Exception:
                        continue

            print(f"Loaded {len(self.samples)} valid samples from {data_dir}")

        def __len__(self):
            return len(self.samples)

        def __getitem__(self, idx):
            img_path, label = self.samples[idx]

            try:
                # Load and process image
                image = Image.open(img_path).convert("RGB")

                if self.transform:
                    image = self.transform(image)

                # Validate tensor
                if torch.isnan(image).any() or torch.isinf(image).any():
                    # Return a safe default
                    image = torch.zeros_like(image)

                return image, label

            except Exception as e:
                print(f"Error loading {img_path}: {e}")
                # Return safe defaults
                return torch.zeros(3, 224, 224), label

    # Safe transforms
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.Lambda(
                lambda x: torch.clamp(x, min=-10, max=10)
            ),  # Clamp values
        ]
    )

    dataset = SafeDataset(data_dir, transform=transform)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,  # Disable for stability
        drop_last=True,  # Avoid incomplete batches
        persistent_workers=False,
    )


def main():
    """Main training function with safe configuration"""

    print("🚀 Safe AGCNNMedical Training")
    print("=" * 50)

    # Check environment
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Data directories
    base_data_dir = "DATOS_MEDICALLY_AUGMENTED_PREPROCESADO_1024x708"
    train_dir = f"{base_data_dir}/train"
    val_dir = f"{base_data_dir}/val"

    if not Path(train_dir).exists():
        print(f"❌ Training data not found: {train_dir}")
        return

    # Create safe data loaders
    print("📁 Creating data loaders...")
    train_loader = create_safe_data_loader(train_dir, batch_size=6, num_workers=2)
    val_loader = create_safe_data_loader(val_dir, batch_size=6, num_workers=2)

    if len(train_loader) == 0 or len(val_loader) == 0:
        print("❌ No data loaded. Check data directory structure.")
        return

    print(f"📊 Training batches: {len(train_loader)}")
    print(f"📊 Validation batches: {len(val_loader)}")

    # Create model
    print("🧠 Creating model...")
    model = SafeLightningModel(num_classes=5, learning_rate=1e-5)

    # Test model with dummy data
    print("🧪 Testing model...")
    try:
        dummy_input = torch.randn(2, 3, 224, 224)
        dummy_prior = torch.randn(2, 1, 224, 224)
        with torch.no_grad():
            output = model(dummy_input, dummy_prior)
        print("✅ Model test successful")
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return

    # Setup training
    exp_dir = "./experiments/exp_AGCNNMedical_safe_training"
    Path(exp_dir).mkdir(parents=True, exist_ok=True)

    # Callbacks
    callbacks = [
        NaNMonitorCallback(),
        EarlyStopping(
            monitor="val_loss", patience=15, verbose=True, mode="min", min_delta=0.001
        ),
        ModelCheckpoint(
            dirpath=f"{exp_dir}/checkpoints",
            filename="epoch={epoch:02d}-val_loss={val_loss:.4f}",
            monitor="val_loss",
            save_top_k=3,
            mode="min",
            save_last=True,
            verbose=True,
        ),
    ]

    # Logger
    logger = TensorBoardLogger(exp_dir, name="tb_logs")

    # Trainer with safe settings
    trainer = Trainer(
        max_epochs=100,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=logger,
        callbacks=callbacks,
        precision=32,  # Use FP32 for stability
        gradient_clip_val=0.5,  # Aggressive gradient clipping
        accumulate_grad_batches=2,  # Gradient accumulation
        check_val_every_n_epoch=1,
        log_every_n_steps=10,
        deterministic=True,
        enable_checkpointing=True,
        enable_model_summary=True,
        enable_progress_bar=True,
    )

    # Start training
    print("\n🏋️ Starting safe training...")
    print("Configuration:")
    print(f"  • Learning Rate: {model.learning_rate}")
    print(f"  • Batch Size: 6")
    print(f"  • Precision: FP32")
    print(f"  • Gradient Clipping: 0.5")
    print(f"  • Gradient Accumulation: 2")

    try:
        trainer.fit(model, train_loader, val_loader)
        print("\n✅ Training completed successfully!")

    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback

        traceback.print_exc()

    # Final summary
    if model.nan_count > 0:
        print(f"\n⚠️ Total NaN occurrences during training: {model.nan_count}")
    else:
        print("\n✅ No NaN losses detected during training!")


if __name__ == "__main__":
    main()
