# import math
#
# import numpy as np
# import matplotlib.pyplot as plt
# from gatling.utility.io_fctns import read_jsonl
# from scipy.optimize import curve_fit
# import inspect
#
# import preset
# from a_preprocess.a_const import Key_hours_since_publish
# from a_preprocess.d_helpe_calc import add_passhours
# from utility.plot_tools import plt_show
#
#
# def fit_and_plot(ax, x, y, func=None, p0=None, bounds=(-np.inf, np.inf),
#                  xlabel='x', ylabel='y', xscale='log', yscale='log',
#                  scatter_alpha=0.5, scatter_size=10, line_color='r', line_width=2):
#     """
#     通用曲线拟合并绘图
#
#     参数:
#         ax: matplotlib axes 对象
#         x: 自变量数据 (array-like)
#         y: 因变量数据 (array-like)
#         func: 拟合函数，形式为 func(x, param1, param2, ...)
#               默认为 None，使用线性拟合 y = a*x + b
#         p0: 参数初始猜测值 (可选，推荐提供)
#         bounds: 参数边界，格式为 ([lower...], [upper...]) (可选)
#         xlabel: x轴标签
#         ylabel: y轴标签
#         xscale: x轴scale ('linear' 或 'log')
#         yscale: y轴scale ('linear' 或 'log')
#         scatter_alpha: 散点透明度
#         scatter_size: 散点大小
#         line_color: 拟合线颜色
#         line_width: 拟合线宽度
#
#     返回:
#         dict: {
#             'params': 参数字典,
#             'r2': R²值,
#             'popt': 拟合参数数组,
#             'pcov': 协方差矩阵,
#             'predict': 预测函数
#         }
#     """
#     x = np.array(x, dtype=float)
#     y = np.array(y, dtype=float)
#
#     # 过滤无效数据
#     mask = np.isfinite(x) & np.isfinite(y)
#     if xscale == 'log':
#         mask &= (x > 0)
#     if yscale == 'log':
#         mask &= (y > 0)
#     x_valid, y_valid = x[mask], y[mask]
#
#     if len(x_valid) < 2:
#         print("有效数据点不足")
#         return None
#
#     # 默认线性拟合
#     if func is None:
#         func = linear
#
#     # 获取参数名称
#     sig = inspect.signature(func)
#     param_names = list(sig.parameters.keys())[1:]  # 跳过x
#
#     # 拟合
#     try:
#         popt, pcov = curve_fit(func, x_valid, y_valid, p0=p0, bounds=bounds, maxfev=10000)
#     except RuntimeError as e:
#         print(f"拟合失败: {e}")
#         print("尝试调整 p0 初始值或 bounds 边界")
#         return None
#
#     # 计算R²
#     y_pred = func(x_valid, *popt)
#     ss_res = np.sum((y_valid - y_pred) ** 2)
#     ss_tot = np.sum((y_valid - np.mean(y_valid)) ** 2)
#     r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
#
#     # 参数字典
#     params = dict(zip(param_names, popt))
#
#     # ========== 绘图 ==========
#
#     # 1. 散点图
#     ax.scatter(x_valid, y_valid, alpha=scatter_alpha, s=scatter_size, label='data')
#
#     # 2. 生成平滑曲线
#     x_min, x_max = x_valid.min(), x_valid.max()
#     margin = (x_max - x_min) * 0.05  # 留点边距
#     if xscale == 'log':
#         x_line = np.logspace(np.log10(x_min), np.log10(x_max), 500)
#     else:
#         x_line = np.linspace(x_min - margin, x_max + margin, 500)
#
#     y_line = func(x_line, *popt)
#     ax.plot(x_line, y_line, color=line_color, linewidth=line_width)
#
#     # 3. 构建公式标签显示在图上
#     param_str = ', '.join([f'{k}={v:.4g}' for k, v in params.items()])
#     formula_label = f'{param_str}\n$R^2 = {r2:.4f}$'
#
#     # 用空plot来添加图例
#     ax.plot([], [], color=line_color, linewidth=line_width, label=formula_label)
#
#     # 4. 设置坐标轴
#     ax.set_xlabel(xlabel)
#     ax.set_ylabel(ylabel)
#     ax.set_xscale(xscale)
#     ax.set_yscale(yscale)
#     ax.legend(loc='best')
#     ax.grid(True, alpha=0.3)
#
#     # 5. 设置范围
#     if xscale == 'linear':
#         ax.set_xlim(x_min - margin, x_max + margin)
#     else:
#         ax.set_xlim(x_min * 0.9, x_max * 1.1)
#
#     if yscale == 'linear':
#         y_margin = (y_valid.max() - y_valid.min()) * 0.05
#         ax.set_ylim(y_valid.min() - y_margin, y_valid.max() + y_margin)
#     else:
#         ax.set_ylim(y_valid.min() * 0.9, y_valid.max() * 1.1)
#
#     return {
#         'params': params,
#         'r2': r2,
#         'popt': popt,
#         'pcov': pcov,
#         'predict': lambda x_new: func(np.array(x_new), *popt)
#     }
#
#
# # ===================== 常用函数模板 =====================
#
# def exp_growth_fixed(x, k):
#     """强制过 (1/3600, 1) 的指数增长"""
#     x0, y0 = 1/3600, 1
#     L = y0 / (1 - np.exp(-k * x0))
#     return L * (1 - np.exp(-k * x))
#
# def logistic_fixed(x, k):
#     """强制过 (1/3600, 1) 的逻辑增长，t0=x0"""
#     x0, y0 = 1/3600, 1
#     # V = L / (1 + e^{-k(x-x0)}), 当 x=x0 时 V=L/2
#     # 所以 y0 = L/2, L = 2*y0
#     L = 2 * y0
#     return L / (1 + np.exp(-k * (x - x0)))
#
# def linear_fixed(x, a):
#     """强制过 (1/3600, 1) 的线性"""
#     x0, y0 = 1/3600, 1
#     # y = a*x + b, 过(x0,y0) => b = y0 - a*x0
#     b = y0 - a * x0
#     return a * x + b
#
# def power_law_fixed(x, b):
#     """强制过 (1/3600, 1) 的幂律"""
#     x0, y0 = 1/3600, 1
#     # y = a * x^b, 过(x0,y0) => a = y0 / x0^b
#     a = y0 / (x0 ** b)
#     return a * (x ** b)
#
#
#
#
# def logarithmic_fixed(x, a):
#     """强制过 (1/3600, 1) 的对数"""
#     x0, y0 = 1/3600, 1
#     # y = a * ln(x) + b, 过(x0,y0) => b = y0 - a*ln(x0)
#     b = y0 - a * np.log(x0)
#     return a * np.log(x) + b
#
#
# # ===================== 使用示例 =====================
#
# if __name__ == "__main__":
#     bvinfos = read_jsonl(preset.fpath_bvinfos_jsonl)
#     add_passhours(bvinfos)
#
#     x = np.array([bv[Key_hours_since_publish] for bv in bvinfos])
#     y = np.array([bv['views'] for bv in bvinfos])
#
#     # ========== 要对比的函数列表 ==========
#     funcs = [
#         ('Linear (fixed)', linear_fixed, None, (-np.inf, np.inf)),
#         ('Exp growth (fixed)', exp_growth_fixed, [0.01], ([0], [np.inf])),
#         ('Logistic (fixed)', logistic_fixed, [0.1], ([0], [np.inf])),
#         ('Power law (fixed)', power_law_fixed, [0.5], (-np.inf, np.inf)),
#         ('Logarithmic (fixed)', logarithmic_fixed, [1000], (-np.inf, np.inf)),
#     ]
#
#     # ========== 方形网格布局 ==========
#     n = len(funcs)
#     cols = math.ceil(math.sqrt(n))
#     rows = math.ceil(n / cols)
#
#     fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
#     axes = axes.flatten() if n > 1 else [axes]
#
#     # ========== 逐个函数拟合 ==========
#     for i, (name, func, p0, bounds) in enumerate(funcs):
#         ax = axes[i]
#         fit_and_plot(ax, x, y, func=func, p0=p0, bounds=bounds,
#                      xlabel='hours', ylabel='views')
#         ax.set_title(name)
#
#     # 隐藏多余子图
#     for j in range(n, len(axes)):
#         axes[j].axis('off')
#
#     plt.tight_layout()
#     plt_show()