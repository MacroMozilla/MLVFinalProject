# Bilibili Video Performance Prediction

A machine learning project for predicting Bilibili video performance based on video metadata features.

## Overview

This project predicts `VpLH/FaPH` (Views per Log-Hour / Fans at Publish Hour), a normalized metric that measures video performance while controlling for time elapsed and creator's follower count.

## Features

| Feature | Description |
|---------|-------------|
| `cls-0/1-M(VpLH/FaPH)` | Historical average performance by video category (level 0/1) |
| `bgm-M(VpLH/FaPH)` | Historical average performance by BGM tag |
| `topic-M(VpLH/FaPH)` | Historical average performance by topic tag |
| `tag-M(VpLH/FaPH)` | Historical average performance by channel tag |
| `len(title)` | Title length |
| `duration` | Video duration |
| `pubdate-hour/day/weekday` | Publish time (hour/day/weekday) |
| `area` | Video resolution area |
| `ratio` | Video aspect ratio |

## Project Structure

```
├── a_datataker.py              # Data loading & feature packaging
├── b_help_basic.py             # Basic helper functions
├── b_help_view.py              # Visualization fitting helpers
├── b_machine_learning.py       # Hyperparameter search
├── b_machine_learning_fix.py   # Model training (fixed params)
├── c_draw.py                   # Model interpretation plots
├── d_helpe_calc.py             # Datetime & view calculations
├── e_preprocess.py             # Data preprocessing pipeline
├── e_plot.py                   # Exploratory data visualization
└── model_interpretation.ipynb  # Model interpretation notebook
```

## Model

- **Algorithm**: RandomForest Regressor
- **Parameters**: `n_estimators=300`, `max_features='sqrt'`
- **Validation R²**: ~0.75

## Model Interpretation

The project provides multiple interpretation methods:

- **Permutation Importance**: Feature importance ranking
- **SHAP Values**: Local feature contribution analysis
- **Partial Dependence Plots (PDP)**: Marginal feature effects
- **Local Explanations**: Individual prediction explanations

## Dependencies

```
numpy
pandas
scikit-learn
matplotlib
shap
tqdm
```

## Usage

1. Prepare video data (JSONL format)
2. Run preprocessing: `python e_preprocess.py`
3. Package features: run `package_feature()` in `a_datataker.py`
4. Train model: `python b_machine_learning_fix.py`
5. Interpret model: run `model_interpretation.ipynb` or `python c_draw.py`

## Output Examples

The model generates the following visualizations:

- `fig_permutation_importance.png` - Feature importance
- `fig_shap_summary.png` - SHAP summary plot
- `fig_pdp.png` - Partial dependence plots
- `fig_prediction_vs_actual.png` - Prediction vs actual values