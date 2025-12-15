import os
import socket
import sys
from pathlib import Path
from pprint import pprint

from gatling.utility.io_fctns import read_toml

dir_base = Path(__file__).resolve().parent
sys.path.append(str(dir_base))

hostname = socket.gethostname()

fpath_config = os.path.join(dir_base, 'config.toml')
config = read_toml(fpath_config)


d_large = "D:\p_ml_vis"

fpath_bvinfos_jsonl = os.path.join(d_large, *config['paths']['data_bvinfos_jsonl'])
fpath_bvinfos_ex_jsonl = os.path.join(d_large, *config['paths']['data_bvinfos_ex_jsonl'])
fpath_mid2datehour2fans_pkl = os.path.join(d_large, *config['paths']['data_mid2datehour2fans_pkl'])
fpath_xname2vs_pkl = os.path.join(d_large, *config['paths']['data_xname2vs_pkl'])
fpath_model_pkl = os.path.join(d_large, *config['paths']['data_model_pkl'])
fpath_shap_values_pkl = os.path.join(d_large, *config['paths']['data_shap_values_pkl'])
fpath_importances_pkl = os.path.join(d_large, *config['paths']['data_importances_pkl'])
fpath_explainer_pkl = os.path.join(d_large, *config['paths']['data_explainer_pkl'])

dpath_data = os.path.join(d_large, *config['paths']['data'])


dpath_plot = os.path.join(d_large, *config['paths']['plot'])

if __name__ == '__main__':
    pass
    pprint(config)
