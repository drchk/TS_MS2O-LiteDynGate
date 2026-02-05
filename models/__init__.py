import os, textwrap

models_dir = "/content/TS_MS2O-LiteDynGate/models"
init_path = os.path.join(models_dir, "__init__.py")

init_code = textwrap.dedent("""
# models package

from .ms2o_lite_dyngate import MS2O_LiteDynGate

# Old model (legacy)
from .esikai import eSIKAE

# New model file is named esikae_core.py, but its class is named eSIKAE
# We alias it as eSIKAE_Core so you can import both cleanly.
from .esikae_core import eSIKAE as eSIKAE_Core

# Wrapper / dependence-aware model
from .esikai_corrflow import eSIKAE_CorrFlowTSF

__all__ = [
    "MS2O_LiteDynGate",
    "eSIKAE",
    "eSIKAE_Core",
    "eSIKAE_CorrFlowTSF",
]
""").lstrip()

with open(init_path, "w", encoding="utf-8") as f:
    f.write(init_code)

print("Wrote:", init_path)
print(open(init_path, "r", encoding="utf-8").read())
