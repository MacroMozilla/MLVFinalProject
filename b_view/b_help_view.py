import numpy as np


def fit_and_plot(ax, x, y, xlabel, fixed_point=None, degree=1,
                 x_transform=np.log10, x_inverse=lambda x: 10 ** x,
                 y_transform=np.log10, y_inverse=lambda y: 10 ** y,
                 xscale='log', yscale='log'):
    """
    fixed_point: (x0, y0) 强制通过的点
    degree: 多项式次数
    x_transform / x_inverse: x 的变换和逆变换
    y_transform / y_inverse: y 的变换和逆变换
    xscale / yscale: 坐标轴的 scale ('log' 或 'linear')
    """
    mask = (x > 0) & (y > 0)
    x_valid, y_valid = x[mask], y[mask]
    tx, ty = x_transform(x_valid), y_transform(y_valid)

    # 计算范围
    if fixed_point:
        x0, y0 = fixed_point
        tx0, ty0 = x_transform(x0), y_transform(y0)
        x_min = min(x_valid.min(), x0)
        x_max = max(x_valid.max(), x0)
    else:
        x_min, x_max = x_valid.min(), x_valid.max()

    # x_line 在显示空间均匀分布
    if xscale == 'log':
        x_line = np.logspace(np.log10(x_min), np.log10(x_max), 500)
    else:
        x_line = np.linspace(x_min, x_max, 500)

    tx_line = x_transform(x_line)

    if fixed_point:
        u = tx - tx0
        v = ty - ty0

        if degree == 0:
            y_pred = np.full_like(ty, ty0)
            ss_res = np.sum((ty - y_pred) ** 2)
            ss_tot = np.sum((ty - np.mean(ty)) ** 2)
            r2 = 1 - ss_res / ss_tot

            ax.scatter(x_valid, y_valid, alpha=0.5, s=0.1)
            y_line = np.full_like(x_line, y0)
            ax.plot(x_line, y_line, 'r-', linewidth=2)

            label = f'$y = {y0:.2f}$\n$R^2 = {r2:.3f}$'
            ax.plot([], [], 'r-', label=label)
            ax.scatter([x0], [y0], color='green', s=100, zorder=5, marker='*',
                       label=f'fixed $({x0:.4g}, {y0:.4g})$')

        else:
            X = np.column_stack([u ** i for i in range(1, degree + 1)])
            coeffs, _, _, _ = np.linalg.lstsq(X, v, rcond=None)

            v_pred = X @ coeffs
            y_pred = v_pred + ty0

            ss_res = np.sum((ty - y_pred) ** 2)
            ss_tot = np.sum((ty - np.mean(ty)) ** 2)
            r2 = 1 - ss_res / ss_tot

            ax.scatter(x_valid, y_valid, alpha=0.5, s=0.1)

            u_line = tx_line - tx0
            X_line = np.column_stack([u_line ** i for i in range(1, degree + 1)])
            ty_line = X_line @ coeffs + ty0
            y_line = y_inverse(ty_line)
            ax.plot(x_line, y_line, 'r-', linewidth=2)

            terms = []
            for i, c in enumerate(coeffs):
                power = i + 1
                if power == 1:
                    terms.append(f'{c:.2f}t(x)')
                else:
                    terms.append(f'{c:.2f}t(x)^{{{power}}}')
            formula = ' + '.join(terms)

            if abs(ty0) > 0.001:
                label = f'$t(y) = {formula} + {ty0:.2f}$\n$R^2 = {r2:.3f}$'
            else:
                label = f'$t(y) = {formula}$\n$R^2 = {r2:.3f}$'

            ax.plot([], [], 'r-', label=label)
            ax.scatter([x0], [y0], color='green', s=100, zorder=5, marker='*',
                       label=f'fixed $({x0:.4f}, {y0:.4f})$')

    else:
        if degree == 0:
            mean_ty = np.mean(ty)
            y_pred = np.full_like(ty, mean_ty)
            ss_res = np.sum((ty - y_pred) ** 2)
            ss_tot = np.sum((ty - np.mean(ty)) ** 2)
            r2 = 0.0

            ax.scatter(x_valid, y_valid, alpha=0.5, s=1)
            y_line = np.full_like(x_line, y_inverse(mean_ty))
            ax.plot(x_line, y_line, 'r-', linewidth=2)

            label = f'$y = {y_inverse(mean_ty):.2f}$\n$R^2 = {r2:.3f}$'
            ax.plot([], [], 'r-', label=label)

        else:
            coeffs = np.polyfit(tx, ty, degree)
            poly = np.poly1d(coeffs)

            y_pred = poly(tx)
            ss_res = np.sum((ty - y_pred) ** 2)
            ss_tot = np.sum((ty - np.mean(ty)) ** 2)
            r2 = 1 - ss_res / ss_tot

            ax.scatter(x_valid, y_valid, alpha=0.5, s=0.1)

            ty_line = poly(tx_line)
            y_line = y_inverse(ty_line)
            ax.plot(x_line, y_line, 'r-', linewidth=2)

            terms = []
            for i, c in enumerate(coeffs):
                power = degree - i
                if power == 0:
                    if abs(c) > 0.001:
                        terms.append(f'{c:.2f}')
                elif power == 1:
                    terms.append(f'{c:.2f}t(x)')
                else:
                    terms.append(f'{c:.2f}t(x)^{{{power}}}')
            formula = ' + '.join(terms)
            label = f'$t(y) = {formula}$\n$R^2 = {r2:.3f}$'
            ax.plot([], [], 'r-', label=label)

    ax.set_xlabel(xlabel)
    ax.set_ylabel('views')
    ax.set_xscale(xscale)
    ax.set_yscale(yscale)

    # xlim/ylim 用原始空间的值
    if fixed_point:
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(min(y_valid.min(), y0), max(y_valid.max(), y0))
    else:
        ax.set_xlim(x_valid.min(), x_valid.max())
        ax.set_ylim(y_valid.min(), y_valid.max())
    ax.legend()