import pickle
import os
import numpy as np

def verify_pkl(file_path, name):
    print(f"\n🔍 Verifying {name}: {file_path}")
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return

    try:
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        print(f"   ✅ Loaded successfully. Type: {type(data)}")
        
        if isinstance(data, dict) and 'data_list' in data:
            data_list = data['data_list']
            print(f"   Count: {len(data_list)}")
            
            if len(data_list) > 0:
                sample = data_list[0]
                print(f"   Sample keys: {list(sample.keys())}")
                
                # Check specific fields
                if 'joints_2d_ego' in sample:
                    j2d_ego = sample['joints_2d_ego']
                    print(f"   joints_2d_ego shape: {j2d_ego.shape}")
                    # Verify visibility logic (Head/Face might be -1, others should be >= 0)
                    ego_ignore_indices = [15, 22, 23, 24]
                    ego_check_indices = [i for i in range(55) if i not in ego_ignore_indices]
                    visible_count = np.sum(j2d_ego[ego_check_indices] >= 0)
                    print(f"   Visible Ego Joints (excluding head/face): {visible_count}/{len(ego_check_indices)}")
                    
                if 'joints_2d_3rd' in sample:
                    j2d_3rd = sample['joints_2d_3rd']
                    print(f"   joints_2d_3rd shape: {j2d_3rd.shape}")
                    visible_count_3rd = np.sum(j2d_3rd >= 0)
                    print(f"   Visible 3rd Joints: {visible_count_3rd}/55")

                if 'hand_bbox_ego' in sample:
                     print(f"   hand_bbox_ego: {sample['hand_bbox_ego']}")
        else:
            print(f"   ❌ Unexpected data structure. Keys: {list(data.keys())}")

    except Exception as e:
        print(f"❌ Error loading file: {e}")

base_dir = "/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_hand"
verify_pkl(os.path.join(base_dir, "train.pkl"), "Train Set")
verify_pkl(os.path.join(base_dir, "val.pkl"), "Val Set")
verify_pkl(os.path.join(base_dir, "train_debug.pkl"), "Train Debug Set")
