import os

repo_root = "/content/TS_MS2O-LiteDynGate"
models_dir = os.path.join(repo_root, "models")
os.makedirs(models_dir, exist_ok=True)

init_path = os.path.join(models_dir, "__init__.py")

init_text = """\
# models package

from .ms2o_lite_dyngate import MS2O_LiteDynGate, build_ms2o_lite_dyngate
from .esikai import eSIKAE

__all__ = ["MS2O_LiteDynGate", "build_ms2o_lite_dyngate", "eSIKAE"]
"""

with open(init_path, "w", encoding="utf-8") as f:
    f.write(init_text)

print("Wrote:", init_path)
print("models/ contents:", sorted(os.listdir(models_dir)))
