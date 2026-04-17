# /content/qwen/setup.py
from setuptools import setup, find_packages

setup(
    name="retina-diagnosis-fase4", # Puedes usar otro nombre
    version="0.1.0",
    packages=find_packages(), # Encuentra automáticamente paquetes como src, evaluation, etc.
    # install_requires=[], # Añade dependencias si es necesario
    python_requires=">=3.8",
)