import os

# 定义根目录路径
root_dir = '~/images/gendered_0_499/gendered_ground_truth'

# 展开家目录路径
root_dir = os.path.expanduser(root_dir)

# 初始化计数器
female_total = 0
male_total = 0
rp_total = 0

# 遍历根目录下的所有直接子项
for item in os.listdir(root_dir):
    item_path = os.path.join(root_dir, item)
    if os.path.isdir(item_path) and not item.startswith('.'):  # 只处理文件夹，忽略隐藏文件
        if item.startswith('female_'):
            # 处理 female 文件夹
            para_path = os.path.join(item_path, 'moving_body_para')
            if os.path.exists(para_path):
                sequences = [seq for seq in os.listdir(para_path) if os.path.isdir(os.path.join(para_path, seq))]
                female_total += len(sequences)
        elif item.startswith('male_'):
            # 处理 male 文件夹
            para_path = os.path.join(item_path, 'moving_body_para')
            if os.path.exists(para_path):
                sequences = [seq for seq in os.listdir(para_path) if os.path.isdir(os.path.join(para_path, seq))]
                male_total += len(sequences)
        elif item.startswith('rp_'):
            # 处理 rp 文件夹
            para_path = os.path.join(item_path, 'moving_body_para')
            if os.path.exists(para_path):
                sequences = [seq for seq in os.listdir(para_path) if os.path.isdir(os.path.join(para_path, seq))]
                rp_total += len(sequences)

# 输出结果
print(f"Female sequences total: {female_total}")
print(f"Male sequences total: {male_total}")
print(f"RP sequences total: {rp_total}")
print(f"Grand total: {female_total + male_total + rp_total}")