import os, textwrap

models_dir = "/content/TS_MS2O-LiteDynGate/models"
init_path = os.path.join(models_dir, "__init__.py")

init_code = textwrap.dedent("""
# models package
# Re-export main model classes for convenience.
# Keep this file PURE PYTHON.

from .ms2o_lite_dyngate import MS2O_LiteDynGate

# Legacy eSIKAE (old file)
from .esikai import eSIKAE

# ============================================================
# NEW: eSIKAE + Koopman-CRF + Low-rank Channel Mixing utilities
# File: models/esikai_crfmix.py
#
# Robust import: import module first, then getattr symbols.
# This prevents "cannot import name ..." masking the REAL error.
#
# NOTE (IMPORTANT):
# - The updated esikai_crfmix.py exports:
#     eSIKAE_CRF_Mix, LowRankChannelMix, HorizonPrecision,
#     crf_tridiag_nll_from_logits, HorizonPrecisionPSD, horizon_psd_loss,
#     smoothness_penalty, sample_horizon, HorizonSample
# - It does NOT export: horizon_crf_loss (old name)
# ============================================================

eSIKAE_CRF_Mix = None
LowRankChannelMix = None
HorizonPrecision = None

# Updated / correct exports from esikai_crfmix.py
crf_tridiag_nll_from_logits = None
HorizonPrecisionPSD = None
horizon_psd_loss = None
smoothness_penalty = None
sample_horizon = None
HorizonSample = None

try:
    from . import esikai_crfmix as _crfmix

    eSIKAE_CRF_Mix              = getattr(_crfmix, "eSIKAE_CRF_Mix", None)
    LowRankChannelMix           = getattr(_crfmix, "LowRankChannelMix", None)
    HorizonPrecision            = getattr(_crfmix, "HorizonPrecision", None)

    crf_tridiag_nll_from_logits = getattr(_crfmix, "crf_tridiag_nll_from_logits", None)
    HorizonPrecisionPSD         = getattr(_crfmix, "HorizonPrecisionPSD", None)
    horizon_psd_loss            = getattr(_crfmix, "horizon_psd_loss", None)
    smoothness_penalty          = getattr(_crfmix, "smoothness_penalty", None)
    sample_horizon              = getattr(_crfmix, "sample_horizon", None)
    HorizonSample               = getattr(_crfmix, "HorizonSample", None)

    missing = [name for name, obj in [
        ("eSIKAE_CRF_Mix", eSIKAE_CRF_Mix),
        ("LowRankChannelMix", LowRankChannelMix),
        ("HorizonPrecision", HorizonPrecision),
        ("crf_tridiag_nll_from_logits", crf_tridiag_nll_from_logits),
        ("HorizonPrecisionPSD", HorizonPrecisionPSD),
        ("horizon_psd_loss", horizon_psd_loss),
        ("smoothness_penalty", smoothness_penalty),
        ("sample_horizon", sample_horizon),
        ("HorizonSample", HorizonSample),
    ] if obj is None]
    if missing:
        print("⚠️ esikai_crfmix imported, but missing symbols:", missing)

except Exception as e:
    print("Failed to import eSIKAE_CRF_Mix stack:", repr(e))

# NEW: Phase-Locked Structured Koopman Forecaster (PLSK-Forecaster)
try:
    from .plsk_forecaster import PLSKForecaster, PLSKConfig
except Exception as e:
    PLSKForecaster = None
    PLSKConfig = None
    print("Failed to import PLSKForecaster/PLSKConfig:", repr(e))

# NEW: non-invertible S3K + RFF + MLP decoder model (local file)
try:
    from .s3k_rff_mlp import S3K_RFF_MLP
except Exception as e:
    S3K_RFF_MLP = None
    print("Failed to import S3K_RFF_MLP:", repr(e))

# Dependence-aware wrapper (optional)
try:
    from .esikai_corrflow import eSIKAE_CorrFlowTSF
except Exception:
    eSIKAE_CorrFlowTSF = None

# Optional: eSIKAE_XT5Fast
try:
    from .esikae_xt5_fast import eSIKAE_XT5Fast
except Exception:
    eSIKAE_XT5Fast = None

# Optional: STR-AKAI (supports either STR_AKAI.py or str_akai.py)
try:
    from .STR_AKAI import STR_AKAI, STR_AKAI_RFF
except Exception:
    try:
        from .str_akai import STR_AKAI, STR_AKAI_RFF
    except Exception:
        STR_AKAI = None
        STR_AKAI_RFF = None

__all__ = [
    "MS2O_LiteDynGate",
    "eSIKAE",
]

# eSIKAE-CRFMix stack
if eSIKAE_CRF_Mix is not None:
    __all__.append("eSIKAE_CRF_Mix")
if LowRankChannelMix is not None:
    __all__.append("LowRankChannelMix")
if HorizonPrecision is not None:
    __all__.append("HorizonPrecision")

# updated exports (no horizon_crf_loss!)
if crf_tridiag_nll_from_logits is not None:
    __all__.append("crf_tridiag_nll_from_logits")
if HorizonPrecisionPSD is not None:
    __all__.append("HorizonPrecisionPSD")
if horizon_psd_loss is not None:
    __all__.append("horizon_psd_loss")
if smoothness_penalty is not None:
    __all__.append("smoothness_penalty")
if sample_horizon is not None:
    __all__.append("sample_horizon")
if HorizonSample is not None:
    __all__.append("HorizonSample")

if PLSKForecaster is not None:
    __all__.append("PLSKForecaster")
if PLSKConfig is not None:
    __all__.append("PLSKConfig")

if S3K_RFF_MLP is not None:
    __all__.append("S3K_RFF_MLP")
if eSIKAE_CorrFlowTSF is not None:
    __all__.append("eSIKAE_CorrFlowTSF")
if eSIKAE_XT5Fast is not None:
    __all__.append("eSIKAE_XT5Fast")
if STR_AKAI is not None:
    __all__.append("STR_AKAI")
if STR_AKAI_RFF is not None:
    __all__.append("STR_AKAI_RFF")
""").lstrip()

with open(init_path, "w", encoding="utf-8") as f:
    f.write(init_code)

print("Wrote:", init_path)
print(open(init_path, "r", encoding="utf-8").read())
