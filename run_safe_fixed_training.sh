#!/bin/bash

# Simple Safe Training Command for AGCNNMedical

echo "🚀 Starting Safe AGCNNMedical Training"
echo "======================================"

# Activate virtual environment if it exists
if [ -f ".venv/bin/activate" ]; then
    echo "📦 Activating virtual environment..."
    source .venv/bin/activate
fi

# Set environment variables for stability
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export CUDA_LAUNCH_BLOCKING=1
export PYTHONPATH="${PWD}/src:${PYTHONPATH}"

# Run training with safe parameters
echo "🏃 Running training with safe parameters..."

python scripts/train_model.py \
    model.name=AGCNNMedical \
    model.attention_alpha=0.3 \
    model.attention_gamma=0.5 \
    training.batch_size=8 \
    training.learning_rate=1e-5 \
    training.num_epochs=100 \
    training.mixed_precision=false \
    training.gradient_clipping=0.5 \
    loss.lambda_attention=0.05 \
    hardware.num_workers=2 \
    experiment_suffix=safe_fixed

echo "✅ Training command completed!"
