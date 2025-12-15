import os
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import PartialDependenceDisplay
import joblib
from tqdm import tqdm
from gatling.utility.io_fctns import read_pickle
import preset
from utility.plot_tools import *

# =============================================================================
# 0. Setup output directory
# =============================================================================
root_dir = preset.dpath_plot
os.makedirs(root_dir, exist_ok=True)


def save_fig(name):
    plt.savefig(os.path.join(root_dir, name), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {name}")


# Set publication-quality plot style
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
})

# =============================================================================
# 1. Load data
# =============================================================================

Xname2vs = read_pickle(preset.fpath_xname2vs_pkl)
Key_Y = 'log10(VpLH/FaPH)'
Keys_X = [k for k in Xname2vs.keys() if k != Key_Y]
Y = Xname2vs[Key_Y]

sample_size = 300
rng_sample = np.random.RandomState(42)
sample_idx = rng_sample.choice(len(Y), size=sample_size, replace=False)

X_df = pd.DataFrame({k: Xname2vs[k] for k in Keys_X})

Y = Y[sample_idx]
X_df = X_df.iloc[sample_idx]

X = X_df.values
print(f"Number of samples: {len(Y)}")
print(f"Number of features: {len(Keys_X)}")
print(f"Feature names: {Keys_X}")

# =============================================================================
# 2. Load model
# =============================================================================
model = joblib.load(preset.fpath_model_pkl)
model.n_jobs = 1
print(f"Model loaded: {type(model).__name__}")

# =============================================================================
# 3. Permutation Importance
# =============================================================================
print("\nCalculating Permutation Importance...")

n_repeats = 10
rng = np.random.RandomState(42)
baseline_score = model.score(X, Y)

importances = np.zeros((len(Keys_X), n_repeats))

for feat_idx in tqdm(range(len(Keys_X)), desc="Calculating feature importance"):
    for repeat in range(n_repeats):
        X_permuted = X.copy()
        rng.shuffle(X_permuted[:, feat_idx])
        permuted_score = model.score(X_permuted, Y)
        importances[feat_idx, repeat] = baseline_score - permuted_score

importances_mean = importances.mean(axis=1)
importances_std = importances.std(axis=1)
sorted_idx = importances_mean.argsort()[::-1]

fig, ax = plt.subplots(figsize=(10, 6))
ax.boxplot(importances[sorted_idx].T, vert=False, labels=np.array(Keys_X)[sorted_idx])
ax.set_xlabel('Decrease in R² Score')
ax.set_title('Permutation Feature Importance')
plt.tight_layout()
save_fig('fig_permutation_importance.png')

# =============================================================================
# 4. SHAP Analysis
# =============================================================================
print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# 4.1 Summary Plot
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values, X_df, show=False)
plt.title('SHAP Summary Plot')
plt.tight_layout()
save_fig('fig_shap_summary.png')

# 4.2 Bar Plot
fig, ax = plt.subplots(figsize=(10, 6))
shap.summary_plot(shap_values, X_df, plot_type='bar', show=False)
plt.title('Mean |SHAP Value|')
plt.tight_layout()
save_fig('fig_shap_bar.png')

# 4.3 Dependence Plots
top_features = np.array(Keys_X)[np.argsort(np.abs(shap_values).mean(0))[::-1][:4]]

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for i, feat in enumerate(tqdm(top_features, desc="Generating SHAP dependence plots")):
    ax = axes[i // 2, i % 2]
    shap.dependence_plot(feat, shap_values, X_df, ax=ax, show=False)
plt.tight_layout()
save_fig('fig_shap_dependence.png')

# =============================================================================
# 5. Partial Dependence Plots
# =============================================================================
print("\nCalculating Partial Dependence Plots...")

top_n = min(6, len(Keys_X))
top_feat_idx = sorted_idx[:top_n].tolist()

fig, ax = plt.subplots(figsize=(14, 10))
PartialDependenceDisplay.from_estimator(
    model, X, features=top_feat_idx,
    feature_names=Keys_X,
    n_cols=3,
    grid_resolution=20,
    ax=ax
)
plt.suptitle('Partial Dependence Plots', y=1.02)
plt.tight_layout()
save_fig('fig_pdp.png')

# =============================================================================
# 6. Local Explanation
# =============================================================================
print("\nCalculating local explanations...")

sample_indices = [0, len(Y) // 2, len(Y) - 1]

for idx in tqdm(sample_indices, desc="Generating local explanation plots"):
    sample_shap = shap_values[idx]
    sample_features = X[idx]
    sorted_indices = np.argsort(np.abs(sample_shap))[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#ff0051' if v > 0 else '#008bfb' for v in sample_shap[sorted_indices]]
    y_pos = np.arange(len(Keys_X))

    ax.barh(y_pos, sample_shap[sorted_indices], color=colors, edgecolor='none')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{Keys_X[i]} = {sample_features[i]:.3f}" for i in sorted_indices])
    ax.set_xlabel('SHAP Value (Impact on Prediction)')
    ax.set_title(f'Local Explanation - Sample {idx}\n(Predicted: {model.predict(X[idx:idx + 1])[0]:.3f}, Actual: {Y[idx]:.3f})')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.invert_yaxis()

    plt.tight_layout()
    save_fig(f'fig_local_explanation_sample_{idx}.png')

# =============================================================================
# 7. Feature Importance Summary Table
# =============================================================================
print("\nGenerating feature importance summary table...")

importance_df = pd.DataFrame({
    'Feature': Keys_X,
    'Permutation_Importance': importances_mean,
    'Permutation_Std': importances_std,
    'SHAP_Mean_Abs': np.abs(shap_values).mean(0),
})

importance_df['Perm_Rank'] = importance_df['Permutation_Importance'].rank(ascending=False).astype(int)
importance_df['SHAP_Rank'] = importance_df['SHAP_Mean_Abs'].rank(ascending=False).astype(int)
importance_df = importance_df.sort_values('SHAP_Mean_Abs', ascending=False)

print(importance_df.to_string(index=False))
importance_df.to_csv(os.path.join(root_dir, 'feature_importance_summary.csv'), index=False)

# =============================================================================
# 8. Prediction vs Actual
# =============================================================================
Y_pred = model.predict(X)
r2 = model.score(X, Y)

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(Y, Y_pred, alpha=0.5, edgecolors='none', s=20)
ax.plot([Y.min(), Y.max()], [Y.min(), Y.max()], 'r--', lw=2, label='Perfect Prediction')
ax.set_xlabel(f'Actual {Key_Y}')
ax.set_ylabel(f'Predicted {Key_Y}')
ax.set_title(f'Model Performance (R² = {r2:.4f})')
ax.legend()
plt.tight_layout()
save_fig('fig_prediction_vs_actual.png')

print(f"\nDone! All results saved to: {root_dir}")
