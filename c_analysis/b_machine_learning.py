import numpy as np
from gatling.utility.io_fctns import read_pickle
from sklearn.model_selection import train_test_split

import preset

Xname2vs = read_pickle(preset.fpath_xname2vs_pkl)

Key_Y = 'log10(VpLH/FaPH)'
Keys_X = [k for k in Xname2vs.keys() if not k == Key_Y]

Y_N = Xname2vs[Key_Y]
X_NxM = np.stack([Xname2vs[k] for k in Keys_X]).T

print(f"{Key_Y}")
print(f"{Keys_X}")
print(Y_N.shape)
print(X_NxM.shape)

X_train, X_val, y_train, y_val = train_test_split(X_NxM, Y_N, test_size=0.2)

from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    ExtraTreesRegressor,
    BaggingRegressor,
)
from sklearn.model_selection import cross_val_score
from itertools import product
from tqdm import tqdm

# 参数配置
# extratrees_params = {
#     'n_estimators': [100, 300],
#     'max_depth': [15, None],
#     'min_samples_split': [2, 5],
#     'max_features': ['sqrt', 0.8],
# }

randomforest_params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None],
    'min_samples_split': [2, 3, 5],
    'max_features': ['sqrt'],
}

# bagging_params = {
#     'n_estimators': [50, 150],
#     'max_samples': [0.7, 1.0],
#     'max_features': [0.7, 1.0],
#     'bootstrap': [True, False],
# }


# 模型配置
models = {
    # 'ExtraTrees': (ExtraTreesRegressor, {'random_state': 42, 'n_jobs': 4}, extratrees_params),
    'RandomForest': (RandomForestRegressor, {'random_state': 42, 'n_jobs': 4}, randomforest_params)
}


def param_grid_iter(params):
    """展开参数字典为所有组合"""
    keys = params.keys()
    for values in product(*params.values()):
        yield dict(zip(keys, values))


# 执行搜索
results = {}

for name, (ModelClass, base_params, search_params) in models.items():
    print(f"\n{'=' * 50}")
    print(f"调优: {name}")
    print(f"{'=' * 50}")

    best_score = -float('inf')
    best_params = None
    best_model = None

    param_list = list(param_grid_iter(search_params))

    for params in tqdm(param_list, desc=name):
        # 合并基础参数和搜索参数
        full_params = {**base_params, **params}
        model = ModelClass(**full_params)

        # 3折交叉验证
        cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring='r2', n_jobs=1)
        cv_mean = cv_scores.mean()

        if cv_mean > best_score:
            best_score = cv_mean
            best_params = params
            best_model = model

    # 用最佳参数重新训练
    best_model.fit(X_train, y_train)
    val_score = best_model.score(X_val, y_val)

    print(f"最佳参数: {best_params}")
    print(f"CV R²: {best_score:.4f}")
    print(f"验证集 R²: {val_score:.4f}")

    results[name] = {
        'cv': best_score,
        'val': val_score,
        'params': best_params,
        'model': best_model
    }

# 最终排名
print(f"\n{'=' * 50}")
print("最终排名 (验证集 R²)")
print(f"{'=' * 50}")
for name, r in sorted(results.items(), key=lambda x: -x[1]['val']):
    print(f"{name}: {r['val']:.4f}")
    print(f"  参数: {r['params']}")
