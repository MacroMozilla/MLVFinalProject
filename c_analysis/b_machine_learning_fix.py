import numpy as np
from gatling.utility.io_fctns import read_pickle, save_pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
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

X_train, X_val, y_train, y_val = train_test_split(X_NxM, Y_N, test_size=0.2, random_state=42)

# RandomForest 参数
params = {'n_estimators': 300, 'max_depth': None, 'min_samples_split': 2, 'max_features': 'sqrt'}

# 训练模型
print("开始训练...")
model = RandomForestRegressor(**params)
model.fit(X_train, y_train)
print("训练完成")

# 评估
train_score = model.score(X_train, y_train)
val_score = model.score(X_val, y_val)

print(f"训练集 R²: {train_score:.4f}")
print(f"验证集 R²: {val_score:.4f}")

# 保存模型
save_pickle(model, preset.fpath_model_pkl)
print(f"模型已保存到 {preset.fpath_model_pkl}")