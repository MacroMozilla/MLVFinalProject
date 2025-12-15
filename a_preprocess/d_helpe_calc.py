import math
import random
from collections import defaultdict
from datetime import datetime, timedelta
from pprint import pprint
from zoneinfo import ZoneInfo
import numpy as np
from gatling.utility.io_fctns import read_jsonl
from gatling.utility.watch import Watch

from tqdm import tqdm
import gc

import preset
from a_preprocess.a_const import seconds_in_an_hour, Key_hours_since_publish
from a_preprocess.b_help_basic import get_mid2bvinfos
from utility.profile_tools import line_profiled


def int2dt(ts, tz=ZoneInfo("Asia/Shanghai")):
    return datetime.fromtimestamp(int(ts), tz=tz)


def ceil_hour(dt):
    if dt.minute == 0 and dt.second == 0 and dt.microsecond == 0:
        return dt
    return dt.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)


def add_passhours(bvinfos):
    for bvinfo in bvinfos:
        pubdatehour = ceil_hour(int2dt(bvinfo["pubdate"])) - timedelta(hours=1)
        fetchdatehour = ceil_hour(int2dt(bvinfo["fetchdate"]))
        hours = (fetchdatehour - pubdatehour).total_seconds() / seconds_in_an_hour
        bvinfo[Key_hours_since_publish] = round(hours)


def log10(value):
    if value < 0:
        raise ValueError("hour must be greater than 0")
    else:
        return math.log10(value + 1)


def gen_datehours(pubdate, n_hours):
    result = []
    cur = pubdate
    td_1h = timedelta(hours=1)
    for _ in range(n_hours):
        result.append(cur)
        cur += td_1h
    return result


# @line_profiled
def calc_video_datehour2views(bvinfo):
    # set pubdate floor to the nearest hour
    pubdate = ceil_hour(int2dt(bvinfo["pubdate"])) - timedelta(hours=1)
    # set fetchdate ceiling to the nearest hour
    fetchdate = ceil_hour(int2dt(bvinfo["fetchdate"]))

    total_seconds = (fetchdate - pubdate).total_seconds()
    hours = total_seconds / seconds_in_an_hour
    loghours = log10(hours)
    views = bvinfo["views"]
    logviews = log10(views)
    logviews_per_loghours = logviews / loghours

    # 直接生成所有 datehour 的列表
    # curdatehours = list(fordatehours(pubdate, fetchdate))
    # n = len(curdatehours)

    # 向量化计算小时差
    curhours_arr = np.arange(1,int(hours), dtype=np.float64)

    # 向量化计算 logviews
    logviews_until_datehour_s = logviews_per_loghours * np.log10(curhours_arr)

    # 追加最后的 fetchdate
    logviews_until_datehour_s = np.append(logviews_until_datehour_s, logviews)
    # td_1h = timedelta(hours=1)

    curdatehours = gen_datehours(pubdate, int(hours))
    curdatehours.append(fetchdate)

    # 计算差分和转换
    views_until_datehour_s = np.power(10, logviews_until_datehour_s)
    views_at_datehour = np.diff(views_until_datehour_s)

    # 构建字典
    curdatehour2views = dict(zip(curdatehours[1:], views_at_datehour.tolist()))
    curdatehour2views[curdatehours[0]] = 0.0
    return curdatehour2views


def get_datehour2fans(mid, bvinfos_under_the_mid):
    agg_datehour2views = defaultdict(float)

    for bvinfo in bvinfos_under_the_mid:
        datehour2views = calc_video_datehour2views(bvinfo)
        for curdatehour, views in datehour2views.items():
            agg_datehour2views[curdatehour] += views

    # print(f"{mid=}")
    views_sum_fm_bvinfos = sum([bvinfo['views'] for bvinfo in bvinfos_under_the_mid])
    # views_sum_fm_datehour = float(sum(agg_datehour2views.values()))
    # print(f"{views_sum_fm_bvinfos=}")
    # print(f"{views_sum_fm_datehour=}")

    total_fans = bvinfos_under_the_mid[0]['fans']

    fans_per_view = total_fans / views_sum_fm_bvinfos

    # print(f"{round(1/fans_per_view)=}")

    # 排序后向量化累加
    sorted_items = sorted(agg_datehour2views.items(), key=lambda x: x[0])
    sorted_datehours = [item[0] for item in sorted_items]
    sorted_views = np.array([item[1] for item in sorted_items])

    cumulative_fans = np.cumsum(sorted_views) * fans_per_view

    curdatehour2fans = dict(zip(sorted_datehours, cumulative_fans.tolist()))
    curdatehour_fans = float(cumulative_fans[-1] if len(cumulative_fans) > 0 else 0)
    # print(f"{total_fans=}")
    # print(f"{curdatehour_fans=}")
    gc.collect()
    return curdatehour2fans


def extract_datehour2fans(taskinfo):
    mid = taskinfo['mid']
    bvinfos_under_the_mid = taskinfo['bvinfos']
    datehour2fans = get_datehour2fans(mid, bvinfos_under_the_mid)
    taskinfo['datehour2fans'] = datehour2fans
    return taskinfo


if __name__ == '__main__':
    pass
    bvinfo = {"bvid": "BV1KgyCBrENR", "cls": ["日常", "射击游戏"], "pubdate": 1761740700, "fetchdate": 1762331709, "duration": 1493, "views": 196, "mid": 432322081, "fans": 5253, "height": 1080, "width": 1920, "rotate": 0,
              "tags": [{"tag_id": 1324868, "tag_name": "二重螺旋音乐二创", "tag_type": "topic"}, {"tag_id": 6603, "tag_name": "求生之路2", "tag_type": "old_channel"}, {"tag_id": 3221, "tag_name": "娱乐", "tag_type": "old_channel"}, {"tag_id": 5297, "tag_name": "FPS", "tag_type": "old_channel"},
                       {"tag_id": 6541, "tag_name": "僵尸", "tag_type": "old_channel"}, {"tag_id": 51562, "tag_name": "金币", "tag_type": "old_channel"}, {"tag_id": 37322, "tag_name": "道具", "tag_type": "old_channel"}, {"tag_id": 421428, "tag_name": "沙雕", "tag_type": "old_channel"}],
              "title": "求生之路娱乐金币道具服攒金币中。。。"}

    # datehour2views = calc_video_datehour2views(bvinfo)
    # pprint(datehour2views)

    bvinfos = read_jsonl(preset.fpath_bvinfos_jsonl)
    random.shuffle(bvinfos)
    add_passhours(bvinfos)
    mid2bvinfos = get_mid2bvinfos(bvinfos, limit=5)

    random_mid = random.choice(list(mid2bvinfos.keys()))
    random_bvinfos = mid2bvinfos[random_mid]

    w = Watch()
    get_datehour2fans(random_mid, random_bvinfos)
    print(f"{w.see_seconds()}")
