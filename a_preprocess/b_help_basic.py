from tqdm import tqdm

from a_preprocess.a_const import seconds_in_an_hour, Key_fans_at_pubdatehour, Key_view_per_loghour, Key_views_per_loghour_per_fans_at_pubdatehour, Key_hours_since_publish


def sortdctn(dctn):
    order = [
        'title',
        'duration',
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
    mid2bvinfos = {mid: bvinfos for mid, bvinfos in list(mid2bvinfos.items())[:] if limit <= len(bvinfos) < 10}
    return mid2bvinfos
