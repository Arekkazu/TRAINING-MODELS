#!/bin/bash

# Safe AGCNNMedical Training Script
# This script runs the safe training with proper environment setup and monitoring

set -e  # Exit on any error

echo "🚀 AGCNNMedical Safe Training Script"
echo "===================================="

# Check if we're in the right directory
if [ ! -f "train_agcnn_safe_final.py" ]; then
    echo "❌ Error: Must run from qwen_extracted directory"
    echo "💡 Usage: cd qwen_extracted && bash run_safe_training.sh"
    exit 1
fi

# Check if data directory exists
if [ ! -d "DATOS_MEDICALLY_AUGMENTED_PREPROCESADO_1024x708" ]; then
    echo "❌ Error: Training data directory not found"
    echo "📂 Expected: DATOS_MEDICALLY_AUGMENTED_PREPROCESADO_1024x708/"
    exit 1
fi

# Set environment variables for stability
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
export CUDA_LAUNCH_BLOCKING=1
export PYTHONPATH="${PWD}/src:${PYTHONPATH}"

# Create necessary directories
mkdir -p experiments
mkdir -p logs

# Backup any existing training logs
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="logs/safe_training_${TIMESTAMP}.log"

echo "📁 Creating experiment directory..."
echo "📝 Logging to: ${LOG_FILE}"

# Function to cleanup on exit
cleanup() {
    echo "🧹 Cleaning up..."
    # Kill any remaining GPU processes if needed
    # pkill -f "python.*train_agcnn_safe_final.py" || true
}
trap cleanup EXIT

# Check GPU memory
if command -v nvidia-smi &> /dev/null; then
    echo "🎮 GPU Status:"
    nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader,nounits
    echo ""

    # Clear GPU cache
    python3 -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None"
    echo "🗑️  GPU cache cleared"
fi

# Check available disk space
echo "💾 Disk space check:"
df -h . | tail -1
echo ""

# Verify Python environment
echo "🐍 Python environment check:"
python3 -c "
import sys
print(f'Python: {sys.version}')
try:
    import torch
    print(f'PyTorch: {torch.__version__}')
    print(f'CUDA available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'CUDA version: {torch.version.cuda}')
        print(f'GPU device: {torch.cuda.get_device_name(0)}')
except ImportError as e:
    print(f'Error importing PyTorch: {e}')
    exit(1)

try:
    import pytorch_lightning as pl
    print(f'PyTorch Lightning: {pl.__version__}')
except ImportError as e:
    print(f'Error importing PyTorch Lightning: {e}')
    exit(1)
"

if [ $? -ne 0 ]; then
    echo "❌ Python environment check failed"
    exit 1
fi

echo ""
echo "✅ Environment checks passed"
echo "🚀 Starting safe training..."
echo "----------------------------------------"

# Run the safe training with comprehensive logging
python3 train_agcnn_safe_final.py 2>&1 | tee "${LOG_FILE}"

# Check if training completed successfully
if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Training completed successfully!"
    echo "📊 Check results in: experiments/exp_AGCNNMedical_safe_training/"
    echo "📝 Full log saved to: ${LOG_FILE}"

    # Show final experiment summary
    if [ -d "experiments/exp_AGCNNMedical_safe_training" ]; then
        echo ""
        echo "📁 Experiment contents:"
        ls -la experiments/exp_AGCNNMedical_safe_training/

        if [ -d "experiments/exp_AGCNNMedical_safe_training/checkpoints" ]; then
            echo ""
            echo "💾 Saved checkpoints:"
            ls -la experiments/exp_AGCNNMedical_safe_training/checkpoints/
        fi
    fi

else
    echo ""
    echo "❌ Training failed!"
    echo "📝 Check the log file for details: ${LOG_FILE}"
    echo "🔧 Try the following troubleshooting steps:"
    echo "   1. Reduce batch size further (modify batch_size in train_agcnn_safe_final.py)"
    echo "   2. Lower learning rate (modify learning_rate in SafeLightningModel)"
    echo "   3. Check GPU memory: nvidia-smi"
    echo "   4. Verify data integrity: python3 fix_nan_losses.py"
    exit 1
fi

echo ""
echo "✨ Safe training script completed!"
echo "📈 To monitor training progress:"
echo "   tensorboard --logdir experiments/exp_AGCNNMedical_safe_training/tb_logs"
echo ""
echo "🔄 To resume training from checkpoint:"
echo "   python3 train_agcnn_safe_final.py --resume_from_checkpoint <checkpoint_path>"
echo ""
echo "🧪 To evaluate the trained model:"
echo "   python3 scripts/evaluate_model.py --checkpoint <best_checkpoint_path>"
