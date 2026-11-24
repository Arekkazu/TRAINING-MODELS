"""Make the repository root importable when running ``python scripts/<x>.py``."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CONFIG_DIR = ROOT / "config"


def compose(overrides=None, config_name: str = "config"):
    """Compose the Hydra config outside @hydra.main (for utility scripts)."""
    from src.training.config import compose as _compose
    return _compose(overrides, config_name)


def compose_config(overrides=None, config_name: str = "config"):
    """Compose with precedence config < hparams_file < explicit CLI overrides."""
    from src.training.config import compose_config as _cc
    return _cc(overrides, config_name)
