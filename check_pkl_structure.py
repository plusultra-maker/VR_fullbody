import pickle
import sys

pkl_path = '/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/val.pkl'
try:
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    print(f"Loaded {pkl_path}")
    print(f"Keys: {data.keys()}")
    if 'data_list' in data:
        print(f"Number of items: {len(data['data_list'])}")
        if len(data['data_list']) > 0:
            print(f"First item keys: {data['data_list'][0].keys()}")
            if 'smplx_params' in data['data_list'][0]:
                 print(f"SMPLX params keys: {data['data_list'][0]['smplx_params'].keys()}")
except Exception as e:
    print(f"Error: {e}")
