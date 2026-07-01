# ──────────────────────────────────────────────────────────────────────
# config.py — Centralised path constants for the project
#
# WHY THIS FILE EXISTS:
#   Before this refactor, every file path was a bare string literal
#   scattered across model.py and fake.py.  This caused three problems:
#
#   1. Fragility:  Paths like "fake_twitter_accounts.csv" only resolve
#      correctly when the working directory happens to be the project
#      root.  Running  `python scripts/model.py`  from a parent folder,
#      or letting an IDE set cwd to the workspace root, silently breaks
#      every read/write.
#
#   2. Duplication:  The model filename "model_twitter.hdf5" appeared in
#      both model.py (save) and fake.py (load).  A rename in one file
#      without updating the other is an instant runtime crash.
#
#   3. Discoverability:  A new contributor has to grep the whole codebase
#      to find which files are expected and where.  A single config
#      module makes the contract explicit.
#
# HOW IT WORKS:
#   Every path is anchored to  PROJECT_ROOT, which is derived from the
#   location of *this* file  (__file__)  using pathlib.  Because
#   config.py lives in the project root alongside the CSVs, the HDF5
#   model, and the banner image, all resolved paths are correct
#   regardless of the caller's working directory.
# ──────────────────────────────────────────────────────────────────────

from pathlib import Path

# Absolute path to the directory that contains this config.py file.
# All other paths are relative to this anchor.
PROJECT_ROOT = Path(__file__).resolve().parent

# ── Dataset paths ────────────────────────────────────────────────────
FAKE_ACCOUNTS_CSV  = PROJECT_ROOT / "fake_twitter_accounts.csv"
REAL_ACCOUNTS_CSV  = PROJECT_ROOT / "real_twitter_accounts.csv"

# ── Trained model weights ────────────────────────────────────────────
MODEL_PATH = PROJECT_ROOT / "model_twitter.hdf5"

# ── UI assets ────────────────────────────────────────────────────────
BANNER_IMAGE_PATH = PROJECT_ROOT / "F.jpeg"

# ── SQLite database ──────────────────────────────────────────────────
DATABASE_PATH = PROJECT_ROOT / "data.db"

# ── Evaluation outputs ───────────────────────────────────────────────
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
BACKGROUND_MEANS_PATH = EVALUATION_DIR / "background_means.npy"

# ── Feature contract ─────────────────────────────────────────────────
# The canonical ordered list of features the model is trained on.
# Both model.py (training) and fake.py (inference) import this list so
# that any change to the feature set is automatically reflected in both.
#
# Features 0-6: base counts & binary indicators (original 7).
# Features 7-9: engineered ratios added to capture behavioural signals
#               that raw counts alone cannot express.
FEATURE_COLUMNS = [
    # ── Base features ────────────────────────────────────────────────
    "statuses_count",
    "followers_count",
    "friends_count",
    "favourites_count",
    "listed_count",
    "url",          # binary: 1 if profile has a URL, else 0
    "time_zone",    # binary: 1 if profile declares a timezone, else 0
    # ── Engineered ratios ────────────────────────────────────────────
    "followers_friends_ratio",
    "statuses_per_day",
    "favourites_per_status",
]
