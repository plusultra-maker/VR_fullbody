# 3rd View 2D关节GT计算功能实现总结

## 概述

基于 `HAND_CROP_REPROJECTION_GUIDE.md` 的第1章节（3rd视角投影），在 `preprocess_bedlam_dual_with_bbox_with_2D.py` 中实现了从SMPLX 3D关节到2D图像坐标的完整投影流程。

## 实现的功能

### 1. 核心坐标变换函数

#### `smplx_to_unreal_coords(pos_smplx)`
- **功能**: 将SMPLX坐标系转换为Unreal坐标系
- **坐标系映射**: 
  - SMPLX: X=右, Y=上, Z=前
  - Unreal: X=右, Y=前, Z=上
  - 变换公式: `x'=x, y'=z, z'=y`（仅交换Y和Z）
- **输入**: (3,) 或 (N, 3) numpy array（米）
- **输出**: (3,) 或 (N, 3) numpy array（米）

#### `apply_yaw_rotation_lefthand(positions, yaw_degrees)`
- **功能**: 应用Yaw旋转（左手坐标系，绕Z轴）
- **说明**: Unreal使用左手坐标系，Yaw为俯视顺时针旋转
- **输入**: 
  - positions: (3,) 或 (N, 3) numpy array
  - yaw_degrees: float（度数）
- **输出**: 旋转后的坐标 (3,) 或 (N, 3)

#### `compute_3rd_view_world_coords(joints_smplx, init_position, init_yaw)`
- **功能**: 计算3rd view中每个关节的世界坐标
- **完整流程**:
  1. SMPLX坐标系 → Unreal坐标系
  2. 应用Yaw旋转（左手系）
  3. 添加初始化位置偏移
- **输入**:
  - joints_smplx: (55, 3) SMPLX关节（包含transl）
  - init_position: (3,) 初始化位置（米）
  - init_yaw: float Yaw角度（度数）
- **输出**: (55, 3) 世界坐标（Unreal坐标系，米）

#### `world_to_camera_coords_3rd(joints_world, camera_pos_3rd)`
- **功能**: 世界坐标转换为相机坐标系
- **相机坐标系**: X=右, Y=下, Z=前（OpenCV约定）
- **坐标轴映射**:
  - `X_cam = X_world`（右）
  - `Y_cam = -Z_world`（下）
  - `Z_cam = Y_world`（前/深度）
- **默认相机位置**: `[0.0, 0.0, 1.70]`（米）

#### `project_camera_to_image_3rd(joints_camera, camera_hfov, image_width, image_height)`
- **功能**: 相机坐标投影到2D图像坐标
- **投影模型**: 针孔相机模型
- **参数**:
  - 传感器宽度: 24mm (Unreal CineCamera默认)
  - 焦距: 从HFOV计算
  - 分辨率: 1280×720
- **输出**: (55, 2) 2D像素坐标，不可见关节标记为 `[-1, -1]`

#### `compute_2d_joints_3rd_view(joints_smplx, init_position, init_yaw, camera_hfov, ...)`
- **功能**: 完整的3D到2D投影流程
- **变换链**:
  ```
  SMPLX Coords (m) 
    → Unreal Coords (m) 
    → Yaw旋转 
    → 世界坐标 (m)
    → 相机坐标 (m) 
    → 2D图像坐标 (pixels)
  ```

### 2. CSV解析增强

#### `parse_csv_render_params(csv_path)`
- **功能**: 从CSV文件提取完整的渲染参数
- **提取信息**:
  - `yaw`: Yaw旋转角度（度数）
  - `init_position`: 初始化位置 [X, Y, Z]（米）
  - `camera_hfov`: 相机水平视场角（度数）
- **返回**: `dict[sequence_name] = {'yaw': ..., 'init_position': ..., 'camera_hfov': ...}`

### 3. 主处理流程集成

#### 在 `process_dual_view_data_with_bbox()` 中添加：

1. **参数更新**:
   - 新增 `render_params` 参数（完整渲染参数）
   - 保留 `yaw_map` 用于向后兼容

2. **2D关节计算**（在SMPLX FK之后、bbox处理之前）:
   ```python
   # 获取渲染参数
   if render_params and seq_key in render_params:
       seq_render_params = render_params[seq_key]
       init_position = seq_render_params['init_position']
       init_yaw = seq_render_params['yaw']
       camera_hfov = seq_render_params['camera_hfov']
       
       # 计算2D关节
       joints_2d_3rd = compute_2d_joints_3rd_view(
           joints_smplx=joints_3d[:55],
           init_position=init_position,
           init_yaw=init_yaw,
           camera_hfov=camera_hfov,
           image_width=1280,
           image_height=720
       )
   ```

3. **数据项添加**:
   ```python
   data_item = {
       ...
       'joints_2d_3rd': joints_2d_3rd.astype(np.float32) if joints_2d_3rd is not None else None,
   }
   ```

4. **统计信息**:
   - 包含2D GT的帧数统计
   - 平均可见关节数
   - 可见率分布（完全可见、大部分可见、部分可见、少量可见）

## 输出PKL格式更新

```python
{
    'data_list': [
        {
            'pov_img_path': 'seq_000000_frame_0002_ego.png',
            '3rd_img_path': 'seq_000000_frame_0002_3rd.png',
            'bbox_3rd': [x, y, w, h],
            'bbox_3rd_raw': [x1, y1, x2, y2, score],
            'depth_path': None,
            'seg_path': None,
            'mo2cap2_local_joints': (15, 3),
            'smplx_body_joints': (25, 3),
            'left_hand_local_joints': (15, 3),
            'right_hand_local_joints': (15, 3),
            'wholebody_local_joints': (55, 3),
            'smplx_params': {...},
            'global_orient_6d': (6,),
            'body_pose_6d': (126,),
            'joints_2d_3rd': (55, 2),  # ⭐⭐ 新增：2D关节位置GT
        },
        ...
    ]
}
```

### `joints_2d_3rd` 字段说明：
- **形状**: (55, 2) numpy array, dtype=float32
- **内容**: 2D像素坐标 `[u, v]`
- **范围**: 
  - 可见关节: `0 <= u < 1280, 0 <= v < 720`
  - 不可见关节: `[-1.0, -1.0]`（在相机后面或超出视野）
- **关节顺序**: 与SMPLX前55个关节一致
  - 0-24: 身体关节
  - 25-39: 左手关节
  - 40-54: 右手关节

## 使用方法

### 命令行参数

必须提供 `--csv_path` 参数以计算2D关节GT：

```bash
python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_2D.py \
    --pov_img_dir /path/to/pov_images \
    --third_img_dir /path/to/3rd_images \
    --smplx_dir /path/to/smplx_annotations \
    --smplx_model_dir /path/to/smplx_models \
    --output_pkl /path/to/output.pkl \
    --csv_path /path/to/be_seq_example.csv \
    --det_config faster_rcnn_r50_fpn_1x_coco.py \
    --det_checkpoint faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
    --batch_size 8
```

### CSV文件格式要求

CSV文件应包含以下列：
```
Index,Type,Body,X,Y,Z,Yaw,Pitch,Roll,Comment
```

- **Group行**: `Comment`列包含 `sequence_name=seq_XXXXXX;camera_hfov=XX.XX`
- **Body行**: `X,Y,Z,Yaw`列提供初始化位置和旋转

示例：
```csv
1,Group,None,0.0,0.0,100.0,0.0,0.0,0.0,sequence_name=seq_000000;frames=264;camera_hfov=65.470451
2,Body,male_37_nl_6248_0016,370.06,99.78,0.0,40.08,0.0,0.0,start_frame=1;texture_body=...
```

## 测试

提供了测试脚本 `test_2d_reprojection.py` 用于验证：

```bash
python scripts/dataset_preprocess/test_2d_reprojection.py
```

测试内容：
1. 坐标系转换正确性
2. Yaw旋转正确性
3. 相机投影公式
4. 完整投影流程

## 关键注意事项

1. **坐标系约定**:
   - SMPLX: X=右, Y=上, Z=前
   - Unreal: X=右, Y=前, Z=上（左手系）
   - 相机: X=右, Y=下, Z=前（OpenCV约定）

2. **单位转换**:
   - SMPLX使用米
   - CSV位置单位是厘米（自动转换为米）
   - 相机位置固定: `[0, 0, 1.70]` 米

3. **左手坐标系旋转**:
   - Unreal使用左手坐标系
   - Yaw旋转矩阵符号与右手系相反

4. **不可见关节标记**:
   - 关节在相机后面（`Z <= 0`）: `[-1, -1]`
   - 关节超出图像范围: `[-1, -1]`

5. **SMPLX关节使用**:
   - 仅使用前55个关节（身体+手部）
   - 包含transl的全局坐标
   - 需要正确的global_orient（包含Yaw修正）

## 参考文档

- `HAND_CROP_REPROJECTION_GUIDE.md` 第1章节：3rd视角投影
- 第3.1节：相机渲染参数
- 第4节：坐标系约定

## 向后兼容性

- 保留了 `parse_yaw_from_csv()` 函数（标记为过时）
- `yaw_map` 参数仍然支持（向后兼容），但建议使用 `render_params`
- 如果未提供CSV或渲染参数，`joints_2d_3rd` 字段为 `None`

## 性能优化

- 2D投影计算在SMPLX FK之后立即进行
- 不需要重新读取图像
- 向量化操作，支持批量计算
- 增量模式下仍会重新计算2D GT（确保一致性）
