"""
分析SMPLX到Mo2Cap2的正确映射关系
"""

# SMPLX关节名称（前55个主要关节）
smplx_joint_names = [
    'pelvis',              # 0
    'left_hip',            # 1
    'right_hip',           # 2
    'spine1',              # 3
    'left_knee',           # 4
    'right_knee',          # 5
    'spine2',              # 6
    'left_ankle',          # 7
    'right_ankle',         # 8
    'spine3',              # 9
    'left_foot',           # 10
    'right_foot',          # 11
    'neck',                # 12
    'left_collar',         # 13
    'right_collar',        # 14
    'head',                # 15
    'left_shoulder',       # 16
    'right_shoulder',      # 17
    'left_elbow',          # 18
    'right_elbow',         # 19
    'left_wrist',          # 20
    'right_wrist',         # 21
    'jaw',                 # 22
    'left_eye_smplx',      # 23
    'right_eye_smplx',     # 24
]

# Mo2Cap2关节名称
mo2cap2_joint_names = [
    "neck",              # 0
    "right_shoulder",    # 1
    "right_elbow",       # 2
    "right_wrist",       # 3
    "left_shoulder",     # 4
    "left_elbow",        # 5
    "left_wrist",        # 6
    "right_hip",         # 7
    "right_knee",        # 8
    "right_ankle",       # 9
    "right_foot",        # 10
    "left_hip",          # 11
    "left_knee",         # 12
    "left_ankle",        # 13
    "left_foot",         # 14
]

print("=" * 80)
print("SMPLX → Mo2Cap2 关节映射分析")
print("=" * 80)

print("\n📊 Mo2Cap2关节列表 (15个关节):")
for i, name in enumerate(mo2cap2_joint_names):
    print(f"  {i:2d}: {name}")

print("\n📊 SMPLX关节列表 (前25个，包含所有需要的关节):")
for i, name in enumerate(smplx_joint_names):
    print(f"  {i:2d}: {name}")

print("\n" + "=" * 80)
print("🔗 映射关系（基于关节名称匹配）")
print("=" * 80)
print(f"{'Mo2Cap2 ID':<15} {'Mo2Cap2 Name':<20} {'SMPLX ID':<12} {'SMPLX Name':<20}")
print("-" * 80)

# 构建映射
mapping = []
for mo2cap2_idx, mo2cap2_name in enumerate(mo2cap2_joint_names):
    # 查找匹配的SMPLX关节
    smplx_idx = None
    smplx_name = None
    
    # 直接名称匹配
    if mo2cap2_name in smplx_joint_names:
        smplx_idx = smplx_joint_names.index(mo2cap2_name)
        smplx_name = mo2cap2_name
    else:
        # 处理命名差异
        # Mo2Cap2没有下划线，SMPLX有
        mo2cap2_name_normalized = mo2cap2_name.replace("_", "")
        for idx, sname in enumerate(smplx_joint_names):
            if sname.replace("_", "") == mo2cap2_name_normalized:
                smplx_idx = idx
                smplx_name = sname
                break
    
    mapping.append((mo2cap2_idx, mo2cap2_name, smplx_idx, smplx_name))
    
    if smplx_idx is not None:
        print(f"{mo2cap2_idx:<15} {mo2cap2_name:<20} {smplx_idx:<12} {smplx_name:<20}")
    else:
        print(f"{mo2cap2_idx:<15} {mo2cap2_name:<20} {'NOT FOUND':<12} {'-':<20}")

print("\n" + "=" * 80)
print("✅ 映射数组（用于代码）")
print("=" * 80)

# 生成映射数组
smplx_indices = []
for mo2cap2_idx, mo2cap2_name, smplx_idx, smplx_name in mapping:
    if smplx_idx is not None:
        smplx_indices.append(smplx_idx)
    else:
        smplx_indices.append(-1)  # 未找到

print("\n# SMPLX索引对应Mo2Cap2的顺序")
print("mo2cap2_from_smplx_mapping = [")
for i, (mo2cap2_idx, mo2cap2_name, smplx_idx, smplx_name) in enumerate(mapping):
    comment = f"# Mo2Cap2[{mo2cap2_idx}]: {mo2cap2_name:20s} <- SMPLX[{smplx_idx}]: {smplx_name if smplx_name else 'NOT FOUND'}"
    print(f"    {smplx_idx:2d},  {comment}")
print("]")

print("\n" + "=" * 80)
print("🧪 验证映射")
print("=" * 80)

# 验证映射
all_found = all(idx != -1 for idx in smplx_indices)
if all_found:
    print("✅ 所有Mo2Cap2关节都找到了对应的SMPLX关节")
else:
    print("❌ 有些Mo2Cap2关节未找到对应的SMPLX关节")
    for mo2cap2_idx, mo2cap2_name, smplx_idx, smplx_name in mapping:
        if smplx_idx == -1:
            print(f"   - {mo2cap2_name}")

print("\n" + "=" * 80)
print("📝 使用示例")
print("=" * 80)
print("""
# 在preprocess_my_bedlam_data.py中使用：

def extract_mo2cap2_joints(smplx_joints):
    '''从SMPLX 127个关节中提取Mo2Cap2的15个身体关节'''
    
    # SMPLX到Mo2Cap2的映射（基于关节名称匹配）
    mo2cap2_from_smplx_mapping = [
        12,  # Mo2Cap2[0]: neck          <- SMPLX[12]: neck
        17,  # Mo2Cap2[1]: right_shoulder <- SMPLX[17]: right_shoulder
        19,  # Mo2Cap2[2]: right_elbow    <- SMPLX[19]: right_elbow
        21,  # Mo2Cap2[3]: right_wrist    <- SMPLX[21]: right_wrist
        16,  # Mo2Cap2[4]: left_shoulder  <- SMPLX[16]: left_shoulder
        18,  # Mo2Cap2[5]: left_elbow     <- SMPLX[18]: left_elbow
        20,  # Mo2Cap2[6]: left_wrist     <- SMPLX[20]: left_wrist
         2,  # Mo2Cap2[7]: right_hip      <- SMPLX[2]:  right_hip
         5,  # Mo2Cap2[8]: right_knee     <- SMPLX[5]:  right_knee
         8,  # Mo2Cap2[9]: right_ankle    <- SMPLX[8]:  right_ankle
        11,  # Mo2Cap2[10]: right_foot    <- SMPLX[11]: right_foot
         1,  # Mo2Cap2[11]: left_hip      <- SMPLX[1]:  left_hip
         4,  # Mo2Cap2[12]: left_knee     <- SMPLX[4]:  left_knee
         7,  # Mo2Cap2[13]: left_ankle    <- SMPLX[7]:  left_ankle
        10,  # Mo2Cap2[14]: left_foot     <- SMPLX[10]: left_foot
    ]
    
    mo2cap2_joints = smplx_joints[mo2cap2_from_smplx_mapping]
    return mo2cap2_joints
""")
