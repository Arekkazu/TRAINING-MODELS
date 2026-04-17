import torch
import random
import numpy as np


def set_seed(seed: int = 42):
    """
    Establece semillas para garantizar reproducibilidad.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # para GPUs múltiples
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure_deterministic():
    """
    Configura PyTorch para operaciones deterministas.
    """
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
