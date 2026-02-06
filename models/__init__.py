import os, textwrap

models_dir = "/content/TS_MS2O-LiteDynGate/models"
init_path = os.path.join(models_dir, "__init__.py")

init_code = textwrap.dedent("""
# models package
# Re-export main model classes for convenience.
# Keep this file PURE PYTHON.

from .ms2o_lite_dyngate import MS2O_LiteDynGate

# Old model (legacy)
from .esikai import eSIKAE

# Core eSIKAE (file: esikae_core.py, class: eSIKAE) -> alias to avoid name clash
from AIKAE.models.S3K_RFF_MLP import S3K_RFF_MLP

# NEW: eSIKAE_XT5Fast (file: esikae_xt5_fast.py, class: eSIKAE_XT5Fast)
from .esikae_xt5_fast import eSIKAE_XT5Fast

# Dependence-aware wrapper
from .esikai_corrflow import eSIKAE_CorrFlowTSF

# STR-AKAI (self-contained, file: STR_AKAI.py)
from .STR_AKAI import STR_AKAI, STR_AKAI_RFF

__all__ = [
    "MS2O_LiteDynGate",
    "eSIKAE",
    "eSIKAE_Core",
    "eSIKAE_XT5Fast",
    "eSIKAE_CorrFlowTSF",
    "STR_AKAI",
    "STR_AKAI_RFF",
]
""").lstrip()

with open(init_path, "w", encoding="utf-8") as f:
    f.write(init_code)

print("Wrote:", init_path)
print(open(init_path, "r", encoding="utf-8").read())
