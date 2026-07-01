import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from keras.models import Sequential
from keras.optimizers import SGD
from keras.layers import Dense, BatchNormalization, Activation, Dropout
from keras.callbacks import EarlyStopping, Callback
from matplotlib import pyplot as plt
import matplotlib.pyplot as plt
from keras.models import load_model
from IPython.display import clear_output

from config import FAKE_ACCOUNTS_CSV, REAL_ACCOUNTS_CSV, MODEL_PATH, FEATURE_COLUMNS, EVALUATION_DIR, BACKGROUND_MEANS_PATH

# ══════════════════════════════════════════════════════════════════════
# §1  LOAD RAW DATA
# ══════════════════════════════════════════════════════════════════════
# Paths resolved via config.py (see config.py header for rationale).
df_fake  = pd.read_csv(FAKE_ACCOUNTS_CSV)
df_legit = pd.read_csv(REAL_ACCOUNTS_CSV)

# ══════════════════════════════════════════════════════════════════════
# §2  FEATURE ENGINEERING
#
# The original model used only 7 raw count columns.  Raw counts are
# easy for bots to game (e.g. inflating followers via follow-back
# networks) and they ignore *relationships between* counts that expose
# inorganic behaviour.  We now add three engineered ratio features on
# top of the original seven, producing a 10-feature vector.
#
# The helper below takes a raw DataFrame (with all 34 CSV columns) and
# returns a cleaned DataFrame whose columns exactly match the
# FEATURE_COLUMNS contract in config.py.
# ══════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform a raw CSV DataFrame into the 10-column feature matrix.

    Parameters
    ----------
    df : pd.DataFrame
        Raw Twitter-account data with at least the columns:
        statuses_count, followers_count, friends_count, favourites_count,
        listed_count, url, time_zone, created_at, updated.

    Returns
    -------
    pd.DataFrame
        A DataFrame with columns matching config.FEATURE_COLUMNS.
    """
    out = pd.DataFrame()

    # ── Base features (original 7) ───────────────────────────────────
    for col in ["statuses_count", "followers_count", "friends_count",
                "favourites_count", "listed_count"]:
        out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # url / time_zone → binary indicators (1 if a non-empty string was
    # present, 0 otherwise).  This matches the original encoding.
    out["url"]       = df["url"].apply(lambda v: 0.0 if pd.isna(v) else 1.0)
    out["time_zone"] = df["time_zone"].apply(lambda v: 0.0 if pd.isna(v) else 1.0)

    # ── Engineered ratio 1: followers / friends ──────────────────────
    #
    # WHY THIS IS A BOT SIGNAL:
    #   Organic users accumulate followers roughly in proportion to their
    #   social activity.  A low followers/friends ratio (many outgoing
    #   follows, few followers back) is a hallmark of "follow-spam" bots
    #   that mass-follow accounts hoping for reciprocal follows.
    #   Conversely, an extremely high ratio can indicate a purchased
    #   follower base with little genuine engagement.  Either extreme
    #   is suspicious; the ratio lets the network learn both patterns.
    #
    # EDGE CASE:  friends_count == 0  →  ratio set to 0.0 to avoid
    # division by zero.  A profile with 0 friends is rare and already
    # captured by the raw friends_count feature.
    out["followers_friends_ratio"] = np.where(
        out["friends_count"] > 0,
        out["followers_count"] / out["friends_count"],
        0.0,
    )

    # ── Engineered ratio 2: statuses per day ─────────────────────────
    #
    # WHY THIS IS A BOT SIGNAL:
    #   Bots often tweet at machine-speed rates — hundreds or thousands
    #   of tweets per day — or sit dormant for long periods with near-
    #   zero activity.  Normalising by account age captures the *rate*
    #   of posting, not just the total count.  A freshly created account
    #   with 5 000 tweets is far more suspicious than a 10-year-old
    #   account with the same total.
    #
    # COMPUTATION:
    #   account_age_days = (snapshot_date – created_at).days
    #   The "updated" column is the date the dataset was scraped and
    #   serves as the snapshot reference.  We clamp age to a minimum of
    #   1 day to avoid division by zero for same-day accounts.
    created = pd.to_datetime(df["created_at"], format="mixed", utc=True, errors="coerce")
    updated = pd.to_datetime(df["updated"],    format="mixed", utc=True, errors="coerce")
    account_age_days = (updated - created).dt.total_seconds() / 86400.0
    account_age_days = account_age_days.fillna(1.0).clip(lower=1.0)

    out["statuses_per_day"] = out["statuses_count"] / account_age_days

    # ── Engineered ratio 3: favourites per status ────────────────────
    #
    # WHY THIS IS A BOT SIGNAL:
    #   Real users engage with *other people's* content by favouriting/
    #   liking tweets, in addition to posting their own.  A plausible
    #   human ratio sits somewhere between 0.5 and 5.  Spam-bots
    #   typically have a near-zero ratio (they blast tweets but never
    #   interact) while engagement-farming bots may "like" everything
    #   they see, producing an abnormally high ratio.  The ratio
    #   captures the balance between passive consumption and active
    #   posting that raw counts miss.
    #
    # EDGE CASE:  statuses_count == 0  →  ratio set to 0.0.
    out["favourites_per_status"] = np.where(
        out["statuses_count"] > 0,
        out["favourites_count"] / out["statuses_count"],
        0.0,
    )

    # Verify column order matches the FEATURE_COLUMNS contract.
    return out[FEATURE_COLUMNS]


df_legit_feat = engineer_features(df_legit)
df_fake_feat  = engineer_features(df_fake)

# ══════════════════════════════════════════════════════════════════════
# §3  ASSEMBLE FEATURE MATRIX  &  ROW-WISE NORMALISATION
#
# Each sample is divided by its own row-wise maximum so every feature
# falls into [0, 1].  This is the "training normalisation contract" —
# the inference side in fake.py MUST apply the identical transform.
# ══════════════════════════════════════════════════════════════════════
num_features = len(FEATURE_COLUMNS)
total_samples = len(df_legit_feat) + len(df_fake_feat)

X = np.zeros((total_samples, num_features))
Y = np.zeros(total_samples)

legit_vals = df_legit_feat.values.astype(np.float64)
fake_vals  = df_fake_feat.values.astype(np.float64)

# Replace any remaining NaNs with 0.
legit_vals = np.nan_to_num(legit_vals, nan=0.0)
fake_vals  = np.nan_to_num(fake_vals,  nan=0.0)

for index in range(len(legit_vals)):
    bound = legit_vals[index].max()
    if bound == 0:
        bound = 1
    X[index] = legit_vals[index] / bound
    Y[index] = 0  # legit → 0 (matches sigmoid + binary_crossentropy)

for index in range(len(fake_vals)):
    bound = fake_vals[index].max()
    if bound == 0:
        bound = 1
    X[len(legit_vals) + index] = fake_vals[index] / bound
    Y[len(legit_vals) + index] = 1  # fake → 1


# ══════════════════════════════════════════════════════════════════════
# §4  MODEL BUILDING & K-FOLD CROSS VALIDATION
# ══════════════════════════════════════════════════════════════════════
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, 
                             roc_auc_score, roc_curve, precision_recall_curve, 
                             confusion_matrix, ConfusionMatrixDisplay, average_precision_score)
from config import EVALUATION_DIR

# Ensure evaluation directory exists
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

def build_model(num_features):
    model = Sequential([
        BatchNormalization(),
        Dense(16, activation="relu", kernel_regularizer="l2"),
        BatchNormalization(),
        Dense(8, activation="relu", kernel_regularizer="l2"),
        BatchNormalization(),
        Dense(1, activation="sigmoid"),
    ])
    model.build((None, num_features))
    model.compile(optimizer="adadelta", loss="binary_crossentropy", metrics=["acc"])
    return model

early_stopping = EarlyStopping(monitor='val_loss', patience=2)

print("\nStarting 5-Fold Cross-Validation...")
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Array to hold out-of-fold (OOF) predictions for the entire dataset
nn_oof_probs = np.zeros(total_samples)

print("Training baseline models (Logistic Regression & Random Forest) via cross-validation...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
rf_model = RandomForestClassifier(random_state=42, n_estimators=100)

lr_oof_probs = cross_val_predict(lr_model, X, Y, cv=kf, method="predict_proba")[:, 1]
rf_oof_probs = cross_val_predict(rf_model, X, Y, cv=kf, method="predict_proba")[:, 1]

print("Training Neural Network folds...")
for fold, (train_idx, val_idx) in enumerate(kf.split(X, Y), 1):
    print(f"  Fold {fold}/5")
    X_train, y_train = X[train_idx], Y[train_idx]
    X_val, y_val     = X[val_idx], Y[val_idx]
    
    model = build_model(num_features)
    # Train non-verbosely to keep logs clean
    model.fit(X_train, y_train, epochs=2000, validation_data=(X_val, y_val), 
              batch_size=100, callbacks=[early_stopping], verbose=0)
              
    # Predict on validation fold and store in OOF array
    fold_probs = model.predict(X_val, verbose=0).T[0]
    nn_oof_probs[val_idx] = fold_probs


# ══════════════════════════════════════════════════════════════════════
# §5  EVALUATION METRICS & PLOTTING
# ══════════════════════════════════════════════════════════════════════
def get_metrics(y_true, y_prob):
    y_pred = np.where(y_prob < 0.5, 0, 1)
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1 Score": f1_score(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_prob)
    }

metrics_df = pd.DataFrame({
    "Neural Network": get_metrics(Y, nn_oof_probs),
    "Logistic Regression": get_metrics(Y, lr_oof_probs),
    "Random Forest": get_metrics(Y, rf_oof_probs)
}).T

print("\n" + "═"*70)
print(" CROSS-VALIDATION OOF METRICS ".center(70, "═"))
print("═"*70)
print(metrics_df.to_string(float_format=lambda x: f"{x:.4f}"))
print("═"*70 + "\n")

# ── Plotting ──────────────────────────────────────────────────────────
# 1. ROC Curve
plt.figure(figsize=(8, 6))
for name, probs in [("Neural Network", nn_oof_probs), 
                    ("Logistic Regression", lr_oof_probs), 
                    ("Random Forest", rf_oof_probs)]:
    fpr, tpr, _ = roc_curve(Y, probs)
    plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc_score(Y, probs):.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random Chance')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (Out-of-Fold Predictions)')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.savefig(EVALUATION_DIR / "roc_curve.png", dpi=300, bbox_inches='tight')
plt.close()

# 2. Precision-Recall Curve
plt.figure(figsize=(8, 6))
for name, probs in [("Neural Network", nn_oof_probs), 
                    ("Logistic Regression", lr_oof_probs), 
                    ("Random Forest", rf_oof_probs)]:
    prec, rec, _ = precision_recall_curve(Y, probs)
    ap = average_precision_score(Y, probs)
    plt.plot(rec, prec, label=f'{name} (AP = {ap:.3f})')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve (Out-of-Fold Predictions)')
plt.legend(loc='lower left')
plt.grid(True, alpha=0.3)
plt.savefig(EVALUATION_DIR / "pr_curve.png", dpi=300, bbox_inches='tight')
plt.close()

# 3. Confusion Matrix (Neural Network only)
plt.figure(figsize=(6, 5))
nn_preds = np.where(nn_oof_probs < 0.5, 0, 1)
cm = confusion_matrix(Y, nn_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "Fake"])
disp.plot(cmap=plt.cm.Blues, values_format='d')
plt.title('Neural Network Confusion Matrix (OOF)')
plt.savefig(EVALUATION_DIR / "confusion_matrix.png", dpi=300, bbox_inches='tight')
plt.close()

print(f"Evaluation plots saved to {EVALUATION_DIR}")

# ══════════════════════════════════════════════════════════════════════
# §6  FINAL MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════
print("\nTraining final Neural Network on the entire dataset...")
final_model = build_model(num_features)
# We use a 10% validation split solely to allow EarlyStopping to function,
# but the model benefits from seeing 90% of all data (vs 80% in 5-fold CV)
final_model.fit(X, Y, epochs=2000, batch_size=100, validation_split=0.1, 
                callbacks=[early_stopping], verbose=0)
final_model.save(str(MODEL_PATH))
print(f"Final model saved successfully to {MODEL_PATH}")

# Save background feature means for explainability in fake.py
background_means = X.mean(axis=0)
np.save(str(BACKGROUND_MEANS_PATH), background_means)
print(f"Background feature means saved to {BACKGROUND_MEANS_PATH}")
