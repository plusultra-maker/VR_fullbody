# BEDLAM数据预处理 - 坐标系对齐修改摘要

## 修改日期
2025-10-23

## 修改目的
将BEDLAM数据集的3D关节坐标从SMPLX世界坐标系转换为下视鱼眼相机坐标系，以匹配模型训练时的坐标系统。

## 坐标系定义

### SMPLX世界坐标系（原始）
- **X轴**: 右方向（人体右侧）
- **Y轴**: 上方向（垂直向上）
- **Z轴**: 前方向（人体正面方向）

### 下视鱼眼相机坐标系（目标）
- **X轴**: 右方向（图像水平向右）
- **Y轴**: 下方向（图像垂直向下）
- **Z轴**: 光轴方向（朝下，垂直向下）

## 坐标系对齐算法

### 1. 平移对齐
以neck关节（Mo2Cap2的第0个关节）为新坐标系原点：
```python
centered_joints = joints_3d - joints_3d[0]  # neck作为原点
```

### 2. 坐标轴变换
应用以下变换公式：
```python
x' = x   # X轴保持不变（右方向）
y' = z   # Z轴（前）→ Y轴（下）
z' = -y  # Y轴（上）→ Z轴（光轴朝下，取负）
```

### 物理意义
- **X轴**: 保持不变，左右方向一致
- **原Y轴（上）**: 变换为Z'（光轴反向），人体上方对应远离相机
- **原Z轴（前）**: 变换为Y'（下），人体前方对应图像下方

## 代码修改

### 文件: `scripts/dataset_preprocess/preprocess_my_bedlam_data.py`

#### 新增函数
```python
def align_to_camera_coordinate(joints_3d):
    """
    将3D关节坐标对齐到相机坐标系
    
    Args:
        joints_3d: (N, 3) 原始SMPLX关节坐标
    
    Returns:
        aligned_joints: (N, 3) 相机坐标系下的关节坐标
    """
    # 1. 平移对齐（以neck为原点）
    neck_position = joints_3d[0].copy()
    centered_joints = joints_3d - neck_position[None, :]
    
    # 2. 坐标轴变换
    aligned_joints = np.zeros_like(centered_joints)
    aligned_joints[:, 0] = centered_joints[:, 0]   # x' = x
    aligned_joints[:, 1] = centered_joints[:, 2]   # y' = z
    aligned_joints[:, 2] = -centered_joints[:, 1]  # z' = -y
    
    return aligned_joints
```

#### 修改处理流程
在提取关节后立即应用对齐：
```python
# 提取关节
mo2cap2_joints = extract_mo2cap2_joints(smplx_joints)
renderpeople_joints = extract_renderpeople_joints(smplx_joints)

# 🔄 坐标系对齐
mo2cap2_joints_aligned = align_to_camera_coordinate(mo2cap2_joints)
renderpeople_joints_aligned = align_to_camera_coordinate(renderpeople_joints)

# 保存对齐后的坐标
data_item = {
    'renderpeople_local_joints': renderpeople_joints_aligned.astype(np.float32),
    'mo2cap2_local_joints': mo2cap2_joints_aligned.astype(np.float32),
    ...
}
```

## 验证测试

### 测试脚本
- `test_coordinate_alignment.py`: 基础功能测试
- `test_alignment_visual.py`: 可视化验证

### 验证结果
✅ **平移对齐**: neck关节位于原点 (0, 0, 0)
✅ **左右对称**: 左右肩膀的X坐标对称（一正一负）
✅ **上下关系**: hip在neck下方 → Z'更大（远离相机）
✅ **前后关系**: chest靠前 → Y'更大（图像下方）

### 示例输出
```
原始坐标（SMPLX世界坐标系）:
关节名称              X        Y        Z
neck                 0.000    0.000    0.000
right_shoulder       0.300    0.000    0.000
left_shoulder       -0.300    0.000    0.000
right_hip            0.150   -0.500    0.000

对齐后坐标（相机坐标系）:
关节名称              X'       Y'       Z'
neck                 0.000    0.000    0.000
right_shoulder       0.300    0.000    0.000
left_shoulder       -0.300    0.000    0.000
right_hip            0.150    0.000    0.500  ← hip在下方，Z'更大
```

## 影响范围

### 修改的数据字段
- `mo2cap2_local_joints`: (15, 3) - 对齐到相机坐标系
- `renderpeople_local_joints`: (55, 3) - 对齐到相机坐标系

### 保持不变的字段
- `smplx_params`: 原始SMPLX参数不变
- `img_path`, `depth_path`, `seg_path`: 路径信息不变

## 使用说明

### 重新预处理数据
```bash
python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
    --img_dir /path/to/images \
    --smplx_dir /path/to/smplx_gt \
    --smplx_model_dir /path/to/smplx_models \
    --output_pkl /path/to/output.pkl
```

### 验证对齐结果
```bash
# 基础测试
python test_coordinate_alignment.py

# 可视化测试
python test_alignment_visual.py
```

## 注意事项

1. **坐标系一致性**: 确保训练时使用的鱼眼相机模型与此对齐一致
2. **neck为原点**: 所有关节坐标都相对于neck关节
3. **单位**: 坐标单位为米（SMPLX输出单位）
4. **可逆性**: 如需转回SMPLX坐标系，应用逆变换：
   ```python
   x = x'
   y = -z'
   z = y'
   # 然后加上原始neck位置
   ```

## 相关文件

### 修改的文件
- `scripts/dataset_preprocess/preprocess_my_bedlam_data.py`

### 新增测试文件
- `test_coordinate_alignment.py`
- `test_alignment_visual.py`

### 相关配置
- 鱼眼相机标定文件需同步更新为1024×1024版本
- 训练配置文件保持不变（使用对齐后的坐标）

## 下一步

1. ✅ 坐标系对齐函数实现并验证
2. ⏳ 使用新脚本重新预处理BEDLAM数据
3. ⏳ 验证预处理后的PKL文件格式
4. ⏳ 启动训练并验证loss收敛

## 参考
- 鱼眼相机坐标系分析: `COORDINATE_SYSTEM_CORRECT_INTERPRETATION.md`
- 原始代码: `mmpose/models/egocentric/heatmap_3d_net.py`
