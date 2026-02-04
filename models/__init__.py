import os

models_dir = "/content/TS_MS2O-LiteDynGate/models"
os.makedirs(models_dir, exist_ok=True)

init_path = os.path.join(models_dir, "__init__.py")

init_text = """# models package
#
# Re-export main model classes for convenience.
# Keep this file PURE PYTHON (no notebook shell lines).

from .ms2o_lite_dyngate import MS2O_LiteDynGate

# ---- eSIKAE family (esikai.py defines both) ----
# Option A forecaster (the "updated" one you want for ETT/ECL/Traffic/Weather/ILI)
from .esikai import eSIKAEForecaster as eSIKAE

# Old one-step vector model (optional, still accessible)
from .esikai import eSIKAE as eSIKAE_OneStep

__all__ = [
    "MS2O_LiteDynGate",
    "eSIKAE",           # points to eSIKAEForecaster (Option A)
    "eSIKAE_OneStep",   # old one-step vector model
]
"""

with open(init_path, "w", encoding="utf-8") as f:
    f.write(init_text)

print("Saved:", init_path)
print("Folder contents:", sorted(os.listdir(models_dir)))
