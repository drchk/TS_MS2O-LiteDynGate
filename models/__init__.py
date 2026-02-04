# Create/repair models/__init__.py so we can import BOTH models cleanly:
#   from models import MS2O_LiteDynGate, eSIKAE
#   # or
#   from models.ms2o_lite_dyngate import MS2O_LiteDynGate
#   from models.esikai import eSIKAE

import os

models_dir = "/content/TS_MS2O-LiteDynGate/models"
os.makedirs(models_dir, exist_ok=True)

init_path = os.path.join(models_dir, "__init__.py")

init_text = """# models package

# Re-export main model classes for convenience.
# Keep this file PURE PYTHON (no notebook lines like !ls).

from .ms2o_lite_dyngate import MS2O_LiteDynGate
from .esikai import eSIKAE

__all__ = [
    "MS2O_LiteDynGate",
    "eSIKAE",
]
"""

with open(init_path, "w", encoding="utf-8") as f:
    f.write(init_text)

print("Saved:", init_path)

# Safe listing (no shell magic inside the package)
print("Folder contents:", sorted(os.listdir(models_dir)))
