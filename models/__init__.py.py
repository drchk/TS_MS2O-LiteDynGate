# Save __init__.py into your repo's models folder (so "from models.xxx import ..." works)

import os

models_dir = "/content/TS_MS2O-LiteDynGate/models"
os.makedirs(models_dir, exist_ok=True)

init_path = os.path.join(models_dir, "__init__.py")

# minimal init file (can be empty, but adding a comment is nice)
with open(init_path, "w", encoding="utf-8") as f:
    f.write("# models package\n")

print("Saved:", init_path)
!ls -lah /content/TS_MS2O-LiteDynGate/models
