import os
import random

import numpy as np
from gatling.runtime.taskflow_manager import TaskFlowManager
from gatling.storage.queue.memory_queue import MemoryQueue
from gatling.utility.watch import watch_time
from matplotlib import pyplot as plt
from tqdm import tqdm

import preset
from gatling.utility.io_fctns import read_jsonl, save_jsonl, save_json, save_pickle, read_pickle

from a_preprocess.a_const import seconds_in_an_hour, Key_fans_at_pubdatehour, Key_view_per_loghour, Key_views_per_loghour_per_fans_at_pubdatehour, Key_hours_since_publish
from b_view.b_help_view import fit_and_plot
from a_preprocess.d_helpe_calc import extract_datehour2fans, int2dt, ceil_hour, add_passhours, log10

from datetime import timedelta

from utility.plot_tools import plt_show


def sortdctn(dctn):
    order = [
        'title',
        'duration',
        Key_hours_since_publish,
        Key_fans_at_pubdatehour,
        Key_view_per_loghour,
        Key_views_per_loghour_per_fans_at_pubdatehour,
        'views',
        'fans',
        'bvid',
        'cls',
        'mid',
        'pubdate',
        'fetchdate',
        'height',
        'width',
        'rotate',
        'tags'
    ]

    sorted_dict = {k: dctn[k] for k in order if k in dctn}
    return sorted_dict


def get_mid2bvinfos(bvinfos, limit=5):
    pass
    mid2bvinfos = {}
    for bvinfo in tqdm(bvinfos):
        mid = bvinfo['mid']
        if mid in mid2bvinfos:
            mid2bvinfos[mid].append(bvinfo)
        else:
            mid2bvinfos[mid] = [bvinfo]

    # Filter out mid values that appear fewer than 5 times
    mid2bvinfos = {mid: bvinfos for mid, bvinfos in list(mid2bvinfos.items())[:] if limit <= len(bvinfos)}
    return mid2bvinfos


def get_mid2datehour2fans(mid2bvinfos):
    qwait = MemoryQueue()
    for mid, bvinfos in tqdm(mid2bvinfos.items(), total=len(mid2bvinfos), desc='push tasks into queue'):
        qwait.put({'mid': mid, 'bvinfos': bvinfos})

    tfm = TaskFlowManager(qwait, retry_on_error=False)
    with tfm.execute(log_interval=1):
        tfm.register_process(extract_datehour2fans, worker=4)

    mid2datehour2fans = {}
    for taskinfo in tfm.get_qdone():
        mid = taskinfo['mid']
        datehour2fans = taskinfo['datehour2fans']
        mid2datehour2fans[mid] = datehour2fans

    return mid2datehour2fans


@watch_time
def enhance_mid2bvinfos(mid2bvinfos, mid2datehour2fans):
    for mid, bvinfos in mid2bvinfos.items():
        datehour2fans = mid2datehour2fans[mid]
        for bvinfo in bvinfos:
            pubdatehour = ceil_hour(int2dt(bvinfo["pubdate"])) - timedelta(hours=1)
            fetchdatehour = ceil_hour(int2dt(bvinfo["fetchdate"]))

            hours = (fetchdatehour - pubdatehour).total_seconds() / seconds_in_an_hour
            views = bvinfo["views"]
            views_per_loghours = (views + 1) / log10(hours + 1)
            fans_at_pubdatehour = float((datehour2fans[pubdatehour] + 1))

            bvinfo[Key_hours_since_publish] = round(hours)
            bvinfo[Key_fans_at_pubdatehour] = round(fans_at_pubdatehour)
            bvinfo[Key_view_per_loghour] = round(views_per_loghours)
            bvinfo[Key_views_per_loghour_per_fans_at_pubdatehour] = round(views_per_loghours / fans_at_pubdatehour)

    bvinfos_enhanced = [sortdctn(item) for bvinfos in mid2bvinfos.values() for item in bvinfos]

    for row in sorted(bvinfos_enhanced, key=lambda row: row[Key_views_per_loghour_per_fans_at_pubdatehour], reverse=True)[:100]:
        bvid = row['bvid']
        score = row[Key_views_per_loghour_per_fans_at_pubdatehour]
        views_per_loghours = row[Key_view_per_loghour]
        fans_at_pubdate = row[Key_fans_at_pubdatehour]
        views = row['views']
        fans = row['fans']
        print(f"https://www.bilibili.com/video/{bvid}/ {score=},{views_per_loghours=},{fans_at_pubdate=},{views=},{fans=}")
    return bvinfos_enhanced


if __name__ == '__main__':
    pass
    bvinfos = read_jsonl(preset.fpath_bvinfos_jsonl)
    random.shuffle(bvinfos)
    add_passhours(bvinfos)
    mid2bvinfos = get_mid2bvinfos(bvinfos, limit=5)

    # mid2datehour2fans = get_mid2datehour2fans({mid: bvinfo for mid, bvinfo in list(mid2bvinfos.items())[:]})

    # save_pickle(mid2datehour2fans, preset.fpath_mid2datehour2fans_pkl)
    mid2datehour2fans = read_pickle(preset.fpath_mid2datehour2fans_pkl)
    #
    bvinfos_enhanced = enhance_mid2bvinfos(mid2bvinfos, mid2datehour2fans)

    save_jsonl(bvinfos_enhanced, preset.fpath_bvinfos_ex_jsonl)

    bvinfos_enhanced = read_jsonl(preset.fpath_bvinfos_ex_jsonl)

    views_per_hours_s = [b[Key_view_per_loghour] for b in bvinfos_enhanced]
    fans_at_pubdatehour_s = [b[Key_fans_at_pubdatehour] for b in bvinfos_enhanced]

    plt.scatter(views_per_hours_s, fans_at_pubdatehour_s)
    plt.xscale('log')
    plt.yscale('log')
    plt_show()
