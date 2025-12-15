from collections import Counter

import numpy as np
from gatling.utility.io_fctns import read_jsonl, save_pickle
from gatling.utility.watch import watch_time
from matplotlib import pyplot as plt

import preset
from a_preprocess.a_const import Key_views_per_loghour_per_fans_at_pubdatehour
from a_preprocess.d_helpe_calc import int2dt
from pprint import pprint

from utility.plot_tools import plt_show


def bayesian_average(local_mean, local_n, global_mean, m: float = 10.0):
    "m: stands for the number of samples, default is 10"

    return (local_n * local_mean + m * global_mean) / (local_n + m)


def get_key2baylogmean(k2vs):
    k2vs = {k: np.array(vs) for k, vs in k2vs.items()}
    k2mean = {k: np.mean(vs) for k, vs in k2vs.items()}
    k2len = {k: len(vs) for k, vs in k2vs.items()}
    # k2logvs = {k: np.log10(mn+1) for k, mn in k2mean.items()}

    global_mean = np.mean(list(k2mean.values()))
    # global_logmean = np.log10(global_mean+1)
    confidence_m = np.mean(list(k2len.values()))
    print(f"{global_mean=},{confidence_m=}")

    k2mean = {k: round(bayesian_average(k2mean[k], k2len[k], global_mean, m=confidence_m), 4) for k in k2vs.keys()}
    return k2mean, global_mean


def get_tagnames(bvinfo, tagtype='bgm'):
    tagnames = []
    for tag in bvinfo['tags']:
        if tag['tag_type'] == tagtype:
            tagname = tag['tag_name']
            tagnames.append(tagname)
    return tagnames


def get_clsname(bvinfo, clslevel=0):
    return bvinfo['cls'][clslevel]


class BVTaker:

    def __init__(self):
        self.bvinfos = [bvinfo for bvinfo in self.read_bvinfos() if bvinfo['height'] > 0 and bvinfo['width'] > 0]
        self.bvid2bvinfo = {bvinfo['bvid']: bvinfo for bvinfo in self.bvinfos}

        for idx, bvinfo in enumerate(self.bvinfos):
            self.bvinfos[idx] = {'idx': idx, **bvinfo}

    @watch_time
    def read_bvinfos(self):
        return read_jsonl(preset.fpath_bvinfos_ex_jsonl)

    def __len__(self):
        return len(self.bvinfos)

    def printx(self, head=25, tail=25):
        sorted_rows = sorted(
            self.bvinfos,
            key=lambda row: row[Key_views_per_loghour_per_fans_at_pubdatehour],
            reverse=True
        )

        for row in sorted_rows[:head]:
            print(row)
        print('.' * 100)
        import random
        for row in random.sample(sorted_rows, tail):
            print(row)


    def get_alltagtypes(self):
        tagtype2count = Counter()
        for bvinfo in self.bvinfos:
            for tag in bvinfo['tags']:
                tagtype2count[tag['tag_type']] += 1
        return tagtype2count

    def get_tagtype2values(self, tagtype='bgm', key='views'):

        bgm2values = {}
        for bvinfo in self.bvinfos:
            bvid = bvinfo['bvid']
            tagnames = get_tagnames(bvinfo, tagtype=tagtype)
            for tagname in tagnames:
                if tagname not in bgm2values:
                    bgm2values[tagname] = []
                bgm2values[tagname].append(bvinfo[key])
        return bgm2values

    def get_class2values(self, clslevel=0, key='views'):

        class2values = {}
        for bvinfo in self.bvinfos:
            bvid = bvinfo['bvid']
            class2values.setdefault(get_clsname(bvinfo, clslevel=clslevel), []).append(bvinfo[key])
        return class2values

    def package_feature(self):
        bgm2values = bvt.get_tagtype2values(tagtype='bgm', key=Key_views_per_loghour_per_fans_at_pubdatehour)
        tag2values = bvt.get_tagtype2values(tagtype='old_channel', key=Key_views_per_loghour_per_fans_at_pubdatehour)
        topic2values = bvt.get_tagtype2values(tagtype='topic', key=Key_views_per_loghour_per_fans_at_pubdatehour)
        for name, d in [('bgm2values', bgm2values), ('tag2values', tag2values), ('topic2values', topic2values)]:
            nan_count = sum(np.isnan(v).sum() for v in d.values())
            print(f"{name}: {nan_count} NaN")

        cls0_2_values = bvt.get_class2values(clslevel=0, key=Key_views_per_loghour_per_fans_at_pubdatehour)
        cls1_2_values = bvt.get_class2values(clslevel=1, key=Key_views_per_loghour_per_fans_at_pubdatehour)

        # Print top 25 for each dictionary, sorted by values from high to low
        bgm2mean, bgm_gmean = get_key2baylogmean(bgm2values)
        tag2mean, tag_gmean = get_key2baylogmean(tag2values)
        topic2mean, topic_gmean = get_key2baylogmean(topic2values)
        cls0_2_mean, cls0_gmean = get_key2baylogmean(cls0_2_values)
        cls1_2_mean, cls1_gmean = get_key2baylogmean(cls1_2_values)

        for name, d in [('bgm2mean', bgm2mean), ('tag2mean', tag2mean), ('topic2mean', topic2mean)]:
            nan_count = sum(1 for v in d.values() if np.isnan(v))
            print(f"{name}: {nan_count} NaN / {len(d)} total keys")

        Xname2vs = {}

        def get_x_mean_scores(bvinfos, tagtype, tag2mean, gmean, clslevel=None):
            def _mean(bvinfo):
                if clslevel is not None:
                    return tag2mean.get(get_clsname(bvinfo, clslevel=clslevel), gmean)
                tagnames = get_tagnames(bvinfo, tagtype)
                return np.mean([tag2mean[tn] for tn in tagnames]) if tagnames else gmean

            return np.array([_mean(bvinfo) for bvinfo in bvinfos])

        Xname2vs['log10(cls-0-M(VpLH/FaPH))'] = np.log10(get_x_mean_scores(self.bvinfos, None, cls0_2_mean, cls0_gmean, clslevel=0) + 1)
        Xname2vs['log10(cls-1-M(VpLH/FaPH))'] = np.log10(get_x_mean_scores(self.bvinfos, None, cls1_2_mean, cls1_gmean, clslevel=1) + 1)
        Xname2vs['log10(bgm-M(VpLH/FaPH))'] = np.log10(get_x_mean_scores(self.bvinfos, 'bgm', bgm2mean, bgm_gmean) + 1)
        Xname2vs['log10(topic-M(VpLH/FaPH))'] = np.log10(get_x_mean_scores(self.bvinfos, 'topic', topic2mean, topic_gmean) + 1)
        Xname2vs['log10(tag-M(VpLH/FaPH))'] = np.log10(get_x_mean_scores(self.bvinfos, 'old_channel', tag2mean, tag_gmean) + 1)

        Xname2vs['log10(len(title))'] = np.log10(np.array([len(bvinfo['title']) for bvinfo in self.bvinfos]) + 1)
        Xname2vs['log10(duration)'] = np.log10(np.array([bvinfo['duration'] for bvinfo in self.bvinfos]) + 1)

        dts = [int2dt(bvinfo['pubdate']) for bvinfo in self.bvinfos]
        Xname2vs['pubdate-hour'] = np.array([dt.hour for dt in dts])
        Xname2vs['pubdate-day'] = np.array([dt.day for dt in dts])
        Xname2vs['pubdate-weekday'] = np.array([dt.weekday() for dt in dts])

        heights = np.array([bvinfo['height'] for bvinfo in self.bvinfos])
        widths = np.array([bvinfo['width'] for bvinfo in self.bvinfos])

        Xname2vs['log10(area)'] = np.log10(heights * widths)
        Xname2vs['log10(ratio)'] = np.log10(heights / widths)

        Xname2vs['log10(VpLH/FaPH)'] = np.log10(np.array([bvinfo[Key_views_per_loghour_per_fans_at_pubdatehour] for bvinfo in self.bvinfos]) + 1)

        for key, vs in Xname2vs.items():
            print(f"Key: {key}, Key type: {type(key)}, Value type: {type(vs)} ", end='')
            if isinstance(vs, np.ndarray):
                print(f"  Shape: {vs.shape}, NaN count: {np.isnan(vs).sum()}", end='')
            print()
        # 总 NaN 数
        total_nan = sum(np.isnan(vs).sum() for vs in Xname2vs.values())
        print(f"\nTotal NaN: {total_nan}")

        n = len(Xname2vs)
        cols = int(5)
        rows = int(3)

        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes = axes.flatten() if n > 1 else [axes]

        for ax, (Xname, Xvs) in zip(axes, Xname2vs.items()):
            ax.hist(Xvs, bins=50)
            ax.set_title(Xname)
            ax.set_aspect('auto')
            ax.set_yscale('log')

        # 隐藏多余的子图
        for ax in axes[n:]:
            ax.set_visible(False)

        # plt.tight_layout()
        plt_show()
        save_pickle(Xname2vs, preset.fpath_xname2vs_pkl)

    #   {"title": "席德自己把自己送给你了~",
    #  "duration": 95,
    #  "HsP": 655,
    #  "FaPH": 220006,
    #  "VpLH": 2742,
    #  "VpLH/FaPH": 0,
    #  "views": 7725,
    #  "fans": 269011,
    #  "bvid": "BV1HNx6zaEpb",
    #  "cls": ["手机游戏", "单人RPG游戏"],
    #  "mid": 390822540, "pubdate": 1759981681,
    #  "fetchdate": 1762334904,
    #  "height": 1440,
    #  "width": 1080,
    #  "rotate": 0,
    #  "tags": [{"tag_id": 0, "tag_name": "发现《Take Me Hand》", "tag_type": "bgm"}, {"tag_id": 1320353, "tag_name": "绝区零席德二创", "tag_type": "topic"}, {"tag_id": 1907, "tag_name": "二次元", "tag_type": "old_channel"}, {"tag_id": 26386493, "tag_name": "不要温和地走入那良夜", "tag_type": "old_channel"},
    #           {"tag_id": 8284, "tag_name": "铃", "tag_type": "old_channel"}, {"tag_id": 157931, "tag_name": "哲", "tag_type": "old_channel"}, {"tag_id": 19464, "tag_name": "老婆", "tag_type": "old_channel"}, {"tag_id": 6829566, "tag_name": "席德", "tag_type": "old_channel"},
    #           {"tag_id": 23797652, "tag_name": "绝区零", "tag_type": "old_channel"}]}

    # def __getitem__(self, idx):
    #
    #     return self.bvinfos[idx]


if __name__ == '__main__':
    pass

    bvt = BVTaker()
    bvt.printx()

    print(f"{len(bvt.bvinfos)}")

    # bvt.package_feature()

    # bvt.printx()

    # bgm2bvids = bvt.get_bgm2values()

    # tagtype2count = bvt.get_alltagtypes()
    # print(tagtype2count)

    if False:
        bgm2values = bvt.get_tagtype2values(tagtype='bgm', key=Key_views_per_loghour_per_fans_at_pubdatehour)
        tag2values = bvt.get_tagtype2values(tagtype='old_channel', key=Key_views_per_loghour_per_fans_at_pubdatehour)
        topic2values = bvt.get_tagtype2values(tagtype='topic', key=Key_views_per_loghour_per_fans_at_pubdatehour)

        cls0_2_values = bvt.get_class2values(clslevel=0, key=Key_views_per_loghour_per_fans_at_pubdatehour)
        cls1_2_values = bvt.get_class2values(clslevel=1, key=Key_views_per_loghour_per_fans_at_pubdatehour)

        # Print top 25 for each dictionary, sorted by values from high to low
        bgm2mean = get_key2baylogmean(bgm2values)
        tag2mean = get_key2baylogmean(tag2values)
        topic2mean = get_key2baylogmean(topic2values)
        cls02mean = get_key2baylogmean(cls0_2_values)
        cls12mean = get_key2baylogmean(cls1_2_values)

        print("=== BGM (top 25) ===")
        for tag, mn in sorted(bgm2mean.items(), key=lambda x: x[1], reverse=True)[:25]:
            print(f"{tag}: {mn}")

        print("\n=== Old Channel (top 25) ===")
        for tag, mn in sorted(tag2mean.items(), key=lambda x: x[1], reverse=True)[:25]:
            print(f"{tag}: {mn}")

        print("\n=== Topic (top 25) ===")
        for tag, mn in sorted(topic2mean.items(), key=lambda x: x[1], reverse=True)[:25]:
            print(f"{tag}: {mn}")

        print("\n=== Class Level 0 (top 25) ===")
        for cls, mn in sorted(cls02mean.items(), key=lambda x: x[1], reverse=True)[:25]:
            print(f"{cls}: {mn}")

        print("\n=== Class Level 1 (top 25) ===")
        for cls, mn in sorted(cls12mean.items(), key=lambda x: x[1], reverse=True)[:25]:
            print(f"{cls}: {mn}")

    if False:

        for bvinfo in bvt.bvinfos:
            height = bvinfo['height']
            width = bvinfo['width']
            rotate = bvinfo['rotate']
            if height <= 0 or width <= 0:
                print(bvinfo)
        pprint(screen_sizes)
