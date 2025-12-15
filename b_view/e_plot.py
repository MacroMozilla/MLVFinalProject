import os

import numpy as np
from gatling.utility.io_fctns import read_jsonl
from matplotlib import pyplot as plt

import preset
from a_preprocess.a_const import Key_hours_since_publish
from a_preprocess.b_help_basic import get_mid2bvinfos
from b_view.b_help_view import fit_and_plot
from utility.plot_tools import *


def plot_view(bvinfos, mid2bvinfos):
    hours = [bvinfo[Key_hours_since_publish] for bvinfo in bvinfos]
    fans = [bvinfo['fans'] for bvinfo in bvinfos]
    views = [bvinfo['views'] for bvinfo in bvinfos]
    duration = [bvinfo['duration'] for bvinfo in bvinfos]

    scale = 'log'

    hours = np.array(hours)
    fans = np.array(fans)
    views = np.array(views)
    duration = np.array(duration)

    mids = list(mid2bvinfos.keys())
    mids_fans = [mid2bvinfos[mid][0]['fans'] for mid in mids]
    mids_views = [sum(bvinfo['views'] for bvinfo in mid2bvinfos[mid]) for mid in mids]

    # for degree in trange(5):
    #     fit_and_plot(axes[degree, 0], hours, views, 'hours', fixed_point=(1 / 3600, 1) if not degree == 0 else None, degree=degree)
    #     fit_and_plot(axes[degree, 1], duration, views, 'duration', fixed_point=(1, 1) if not degree == 0 else None, degree=degree)
    #     fit_and_plot(axes[degree, 2], fans, views, 'fans', fixed_point=(1, 1) if not degree == 0 else None, degree=degree)
    #
    # axes[degree, 0].set_ylabel(f'degree={degree}\nviews')

    # 第一组图：hours vs views
    fig1, ax1 = plt.subplots(figsize=(6, 5))
    c = 1
    d = 1
    fit_and_plot(ax1, hours, views, 'hours', fixed_point=(1 / 3600, 1), x_transform=lambda x: np.log10(x * c + d), x_inverse=lambda x: (10 ** x - d) / c,  degree=1, xscale=scale, yscale=scale)
    ax1.set_title('[per video] passhours x views')
    plt.tight_layout()
    plt.savefig(os.path.join(preset.dpath_plot, f'view_passhour.{scale}.png'), dpi=300)

    # 第二组图：duration vs views
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    fit_and_plot(ax2, duration, views, 'duration', fixed_point=(1, 1), degree=2, xscale=scale, yscale=scale)
    ax2.set_title('[per video] duration x views')
    plt.tight_layout()
    plt.savefig(os.path.join(preset.dpath_plot, f'view_duration.{scale}.png'), dpi=300)

    fig, axes = plt.subplots(2, 1, figsize=(5, 10), squeeze=False)
    fit_and_plot(axes[0, 0], fans, views, 'fans', fixed_point=(1, 1), degree=1, xscale=scale, yscale=scale)
    fit_and_plot(axes[1, 0], np.array(mids_fans), np.array(mids_views), 'fans', fixed_point=(1, 1), degree=1, xscale=scale, yscale=scale)
    axes[0, 0].set_title('[per video] fans x views')
    axes[1, 0].set_title('[per uploader] fans x views')

    plt.savefig(os.path.join(preset.dpath_plot, f'view_fans.{scale}.png'), dpi=300)


if __name__ == '__main__':
    pass
    bvinfos = [bvinfo for bvinfo in read_jsonl(preset.fpath_bvinfos_ex_jsonl) if bvinfo['height'] > 0 and bvinfo['width'] > 0]
    mid2bvinfos = get_mid2bvinfos(bvinfos, limit=5)
    plot_view(bvinfos, mid2bvinfos)
