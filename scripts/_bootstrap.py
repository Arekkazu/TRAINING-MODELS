"""Make the repository root importable when running ``python scripts/<x>.py``."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CONFIG_DIR = ROOT / "config"


def compose(overrides=None, config_name: str = "config"):
    """Compose the Hydra config outside @hydra.main (for utility scripts)."""
    from hydra import compose as _compose, initialize_config_dir
    from omegaconf import OmegaConf
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = _compose(config_name=config_name, overrides=list(overrides or []))
    OmegaConf.set_struct(cfg, False)
    return cfg
