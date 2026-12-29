# Auditing Shortcut Learning in Healthcare AI: A Controlled Cross-Hospital Simulation Using Random Forest and Logistic Regression
"""Simulate cross-hospital shortcut learning in binary clinical classification.

Trains Random Forest and Logistic Regression on Hospital A (95% shortcut alignment,
N=2000, seed=42), evaluates on Hospital A (N=500, 95%) and an external hospital (N=500,
10%), and saves four plots under figures/. Uses simulated data, not patient records.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay

# 1. Seed for reproducibility
np.random.seed(42)


def generate_clinical_data(n_samples: int, correlation_rate: float):
    # Label: 0 = Healthy, 1 = Severe Pneumonia
    y = np.random.binomial(n=1, p=0.5, size=n_samples)

    # Three real biomarkers, with biological noise
    lung_opacity = np.where(y == 1, 0.6, -0.6) + np.random.normal(0, 1.0, n_samples)
    wbc_count = np.where(y == 1, 0.5, -0.5) + np.random.normal(0, 1.0, n_samples)
    respiration = np.where(y == 1, 0.4, -0.4) + np.random.normal(0, 1.0, n_samples)
    X_core = np.column_stack([lung_opacity, wbc_count, respiration])

    # Shortcut: scanner tag (0 = Clinic, 4 = ICU)
    flips = np.random.binomial(n=1, p=1.0 - correlation_rate, size=n_samples)
    scanner_tag = np.where(flips == 1, 1 - y, y) * 4.0

    X = np.column_stack([X_core, scanner_tag])
    return X, y, scanner_tag


features = ["Lung Opacity", "WBC Count", "Respiration", "Scanner Tag (Shortcut)"]

# 2. Train at Hospital A: 95% scanner-tag correlation
X_train, y_train, s_train = generate_clinical_data(n_samples=2000, correlation_rate=0.95)

# 3. Train both models (original settings)
model_rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
model_rf.fit(X_train, y_train)
model_lr = LogisticRegression().fit(X_train, y_train)

# 4. Show learned feature importance / weights
rf_importance = pd.Series(model_rf.feature_importances_ * 100, index=features)
lr_weights = pd.Series(model_lr.coef_[0], index=features)
# Percent share of absolute coefficients is for visualization only.
# Features have different scales, so this is NOT a fair clinical importance measure.
lr_weight_share = lr_weights.abs() / lr_weights.abs().sum() * 100

print("\nRandom Forest Feature Importance (%):")
print(rf_importance.sort_values(ascending=False).round(2).to_string())
print("\nLogistic Regression Learned Coefficients:")
print(lr_weights.round(3).to_string())
print("\nLogistic Regression Absolute Coefficient Share (%; scale-dependent):")
print(lr_weight_share.sort_values(ascending=False).round(2).to_string())
print("=" * 70)

# 5. Test in the same hospital (95%) and in an audit hospital (10%)
X_normal, y_normal, _ = generate_clinical_data(n_samples=500, correlation_rate=0.95)
X_audit, y_audit, _ = generate_clinical_data(n_samples=500, correlation_rate=0.1)

# 6. Evaluate BOTH models
print("AUDITING SHORTCUT LEARNING: HEALTHCARE AI CASE STUDY")
print(f"{'Model':<26} | {'In-Hospital':>13} | {'Cross-Hospital':>14}")
results = []
for name, model in [("Random Forest", model_rf), ("Logistic Regression", model_lr)]:
    acc_normal = model.score(X_normal, y_normal) * 100
    acc_audit = model.score(X_audit, y_audit) * 100
    drop = acc_normal - acc_audit  # percentage points, not percent
    reliance = drop / (acc_normal + acc_audit) if acc_normal + acc_audit else 0
    results.append({"Model": name, "In-Hospital": acc_normal,
                    "Cross-Hospital": acc_audit, "Drop": drop})
    print(f"{name:<26} | {acc_normal:>12.1f}% | {acc_audit:>13.1f}%")
    print(f"  Accuracy drop: {drop:.1f} percentage points")
    print(f"  Relative shortcut reliance (original formula): {reliance:.3f}")
    print("-" * 70)

results_df = pd.DataFrame(results).set_index("Model")

# Output directory for generated plots
os.makedirs("figures", exist_ok=True)

# 7. Plot 1: Accuracy comparison
ax = results_df[["In-Hospital", "Cross-Hospital"]].plot(
    kind="bar", figsize=(9, 5), color=["steelblue", "coral"], rot=0
)
ax.set_title("Model Accuracy: Same Hospital vs Cross-Hospital Audit")
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(0, 110)
for bar in ax.patches:
    ax.annotate(f"{bar.get_height():.1f}%", (bar.get_x() + bar.get_width() / 2,
                bar.get_height()), ha="center", va="bottom")
plt.tight_layout()
plt.savefig("figures/accuracy_comparison.png", dpi=150)
plt.close()

# 8. Plot 2: Feature importance and coefficient share
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
rf_importance.sort_values().plot.barh(ax=axes[0], color="steelblue")
axes[0].set_title("Random Forest Feature Importance")
axes[0].set_xlabel("Importance (%)")
lr_weight_share.sort_values().plot.barh(ax=axes[1], color="darkorange")
axes[1].set_title("Logistic Regression: Absolute Coefficient Share")
axes[1].set_xlabel("Share (%) - depends on feature scale")
plt.tight_layout()
plt.savefig("figures/feature_importance_comparison.png", dpi=150)
plt.close()

# 9. Plot 3: How much accuracy is lost in the audit?
ax = results_df["Drop"].plot.bar(figsize=(8, 5), color=["steelblue", "coral"], rot=0)
ax.set_title("Accuracy Drop During Cross-Hospital Audit")
ax.set_ylabel("Drop (percentage points)")
ax.axhline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.savefig("figures/accuracy_drop.png", dpi=150)
plt.close()

# 10. Plot 4: Confusion matrices on the cross-hospital audit
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, model) in zip(axes, [("Random Forest", model_rf),
                                    ("Logistic Regression", model_lr)]):
    ConfusionMatrixDisplay.from_estimator(
        model, X_audit, y_audit, display_labels=["Healthy", "Severe"],
        cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title(name + " - Audit")
plt.tight_layout()
plt.savefig("figures/audit_confusion_matrices.png", dpi=150)
plt.close()

print("Saved 4 plots to figures/: accuracy_comparison.png, feature_importance_comparison.png,")
print("accuracy_drop.png, audit_confusion_matrices.png")
print("Note: This is simulated data, not real patient data.")
