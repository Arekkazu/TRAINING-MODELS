#!/bin/bash
# Script para instalar dependencias para CAMCLWide

echo "🚀 Instalando dependencias para CAMCLWide..."

# Actualizar pip
python -m pip install --upgrade pip

# Instalar PyTorch (CPU version - cambiar si necesitas GPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Instalar PyTorch Lightning
pip install pytorch-lightning

# Instalar dependencias adicionales
pip install numpy pillow matplotlib

# Verificar instalación
echo "✅ Verificando instalación..."
python -c "
import torch
import pytorch_lightning as pl
print(f'PyTorch version: {torch.__version__}')
print(f'Lightning version: {pl.__version__}')
print('✅ Todas las dependencias instaladas correctamente!')
"

echo "🎉 ¡Listo para exportar CAMCLWide!"
