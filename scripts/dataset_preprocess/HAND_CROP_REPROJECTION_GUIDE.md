# Hand Crop 2D Reprojection 指南

本文档总结了从BEDLAM渲染系统中提取信息，用于将3D关节位置投影到2D图像坐标的完整流程。

---

## 目录
1. [Third-Person View (3rd视角) 投影](#1-third-person-view-3rd视角-投影)
2. [Ego/POV View (第一人称视角) 投影](#2-egopov-view-第一人称视角-投影)
3. [相机渲染参数](#3-相机渲染参数)
4. [坐标系约定](#4-坐标系约定)

---

## 1. Third-Person View (3rd视角) 投影

### 1.1 CSV文件结构解析

**文件位置**: `images/test/be_seq_highbmi_example.csv`

**关键行类型**:
- `Comment`: 配置元信息（第0行）
- `Group`: 序列级别配置，包含相机参数（奇数行）
- `Body`: 单个角色的初始化位置和旋转（偶数行）

**CSV列定义**:
```
Index, Type, Body, X, Y, Z, Yaw, Pitch, Roll, Comment
```

### 1.2 Body初始化位置提取

**从CSV读取**:
```python
# 对于Type="Body"的行:
body_name = row["Body"]              # 例: "male_37_nl_6248_0016"
init_x = float(row["X"])             # Unreal坐标系X分量
init_y = float(row["Y"])             # Unreal坐标系Y分量
init_z = float(row["Z"])             # Unreal坐标系Z分量，通常为0
init_yaw = float(row["Yaw"])         # 度数制 (degrees)
init_pitch = float(row["Pitch"])     # 通常为0
init_roll = float(row["Roll"])       # 通常为0

# 从Group行的Comment字段读取sequence_name，定位对应的.npz动画文件
# 例: "sequence_name=seq_000000;frames=264;camera_hfov=65.470451"
```

**Comment字段解析**:
```python
# 例: "start_frame=1;texture_body=skin_m_asian_08_ALB"
comment_dict = {}
for item in row["Comment"].split(";"):
    key, value = item.split("=")
    comment_dict[key] = value

animation_start_frame = int(comment_dict.get("start_frame", 0))
```

### 1.3 坐标系转换逻辑

**SMPLX坐标系与Unreal坐标系的关系**:
- SMPLX: X=右, Y=上, Z=前, 
- Unreal: X=前, Y=右, Z=上, 

**坐标轴对应关系**:
```
Unreal.X = SMPLX.X  (X轴保持不变)
Unreal.Y = SMPLX.Z  (Z → Y)
Unreal.Z = SMPLX.Y  (Y → Z)

简记: z'=y, y'=z, x=x'
```

**旋转对应关系**:
- SMPLX global_orient[1] (Y轴旋转) ↔ Unreal Yaw (Z轴旋转)
- **方向相反**: SMPLX的Y轴旋转与Unreal的Yaw旋转方向相反
- Unreal使用**左手坐标系**，Yaw为绕Z轴的左手旋转

**初始化位置向量** (Unreal坐标系):
```
P_init = (init_x, init_y, init_z)
```

**初始化旋转** (绕Z轴的Yaw旋转，度数，左手系):
```
R_yaw = init_yaw  # 度数制，左手旋转
```

### 1.4 计算每帧每个关节的世界坐标

**推荐流程**: 先在SMPLX坐标系中完成所有animation本身的计算，最后再转换到Unreal坐标系

**步骤1: 获取SMPLX原始动画数据**
参考preprocessing代码，记得要包括trans的值。

**步骤2: 使用SMPLX库进行FK计算**
参考preprocessing代码：
根据带有global_orient的旋转（不需要像preprocessing一样叠加Yaw）进行FK，得到每帧每个关节的位置。具体流程:
1. 将global_orient和body_pose输入SMPLX模型进行前向运动学计算
2. 获得每帧所有关节的相对位置（相对于root）
3. 加上每帧的transl值得到SMPLX坐标系中的绝对关节位置
4. **仅保留前55个关节**（SMPLX的身体和手部关节，去除后续的表情等关节）

```python
# joints_smplx: (T, 55, 3) SMPLX坐标系
# T: 帧数, 55: 身体+手部关节数
```

**步骤3: SMPLX坐标系 → Unreal坐标系**

```python
# 对每一帧的每个关节应用坐标系转换
def smplx_to_unreal_coords(pos_smplx):
    """
    将SMPLX坐标系的位置转换为Unreal坐标系
    
    pos_smplx: (3,) [x_smplx, y_smplx, z_smplx]
    返回: (3,) [x_unreal, y_unreal, z_unreal]
    
    坐标变换: x'=x, y'=z, z'=y (只交换Y和Z)
    """
    x_unreal = pos_smplx[0]  # X保持不变
    y_unreal = pos_smplx[2]  # Z_smplx → Y_unreal
    z_unreal = pos_smplx[1]  # Y_smplx → Z_unreal
    return np.array([x_unreal, y_unreal, z_unreal])

# 转换所有关节位置
joints_unreal = np.zeros_like(joints_smplx)  # (T, 55, 3)
for t in range(num_frames):
    for j in range(55):
        joints_unreal[t, j] = smplx_to_unreal_coords(joints_smplx[t, j])
```

**步骤4: 应用Yaw旋转 (左手坐标系)**

```python
import numpy as np

# 将Yaw角度转换为弧度
yaw_rad = np.radians(init_yaw)

# 绕Z轴的旋转矩阵 (左手坐标系，顺时针为正)
# 注意: 这与右手坐标系的旋转矩阵符号相反
R_z_lefthand = np.array([
    [np.cos(yaw_rad),  np.sin(yaw_rad), 0],
    [-np.sin(yaw_rad), np.cos(yaw_rad), 0],
    [0,                0,               1]
])

# 应用旋转到所有关节
joints_rotated = np.zeros_like(joints_unreal)  # (T, 55, 3)
for t in range(num_frames):
    for j in range(55):
        joints_rotated[t, j] = R_z_lefthand @ joints_unreal[t, j]
```

**步骤5: 添加初始化位置偏移**

```python
# 初始化偏移 (Unreal坐标系)
P_init = np.array([init_x, init_y, init_z])

# 计算每帧每个关节的世界坐标 (Unreal坐标系)
joints_world = np.zeros_like(joints_rotated)  # (T, 55, 3)
for t in range(num_frames):
    for j in range(55):
        # 直接相加（无单位转换）
        joints_world[t, j] = joints_rotated[t, j] + P_init
```

**完整公式总结**:
```
完整变换流程:
1. SMPLX FK: 得到 J_smplx(t, j) 在SMPLX坐标系中
   包括相对于root的位置 + transl值
2. 坐标系转换: J_unreal(t, j) = CoordTransform(J_smplx(t, j))
   其中: [X', Y', Z']^T = [Z, X, Y]^T
3. Yaw旋转: J_rotated(t, j) = R_yaw_lefthand @ J_unreal(t, j)
4. 添加偏移: J_world(t, j) = J_rotated(t, j) + P_init

数学表达式:
P_world(t, j) = R_yaw_lefthand @ CoordTransform(J_smplx(t, j)) + P_init

其中:
- J_smplx(t, j): SMPLX FK输出加transl的第t帧第j个关节位置（前55个关节）
- CoordTransform: SMPLX → Unreal坐标系转换 (x'=x, y'=z, z'=y)
- R_yaw_lefthand: 左手坐标系绕Z轴的Yaw旋转矩阵
- P_init: (init_x, init_y, init_z) - CSV中的初始化位置偏移
```

**关键注意事项**:
1. **仅使用前55个关节** (身体+手部，不包括表情等)
2. **坐标系转换必须在旋转之前进行**
3. **Yaw旋转使用左手坐标系约定**
4. **坐标转换只需交换Y和Z**: x'=x, y'=z, z'=y

### 1.5 Third-Person相机参数

**相机位置** (固定，Unreal坐标系):
```python
camera_pos_3rd = np.array([0.0, 0.0, 170.0])  # cm
# X=0, Y=0, Z=170cm (相机高度1.7米)
```

**相机朝向**:
- 相机看向 **Y正方向** (Unreal: 前方)
- Yaw=0, Pitch=0, Roll=0

**从Group行获取HFOV**:
```python
# 从Type="Group"行的Comment字段:
# 例: "sequence_name=seq_000000;frames=264;camera_hfov=65.470451"
for item in row["Comment"].split(";"):
    if "camera_hfov" in item:
        camera_hfov = float(item.split("=")[1])  # 度数
```

### 1.6 计算相机坐标系位置

**步骤1: 世界坐标 → 相机坐标**
```python
# 相机坐标系: X=右, Y=下, Z=前(深度方向)
# Unreal坐标系: X=右, Y=前, Z=上

# 平移到相机中心
pos_cam_unreal = joint_world_pos - camera_pos_3rd  # (3,)

# 坐标轴映射 (Unreal → OpenCV相机系)
x_cam = pos_cam_unreal[0]   # X_unreal → X_cam (右)
y_cam = -pos_cam_unreal[2]  # -Z_unreal → Y_cam (下)
z_cam = pos_cam_unreal[1]   # Y_unreal → Z_cam (深度/前)

pos_camera = np.array([x_cam, y_cam, z_cam])
```

**完整流程总结**:
```
World Coords (Unreal) → Camera Coords → Image Coords (2D)
其中到2D投影的部分参考第3节的渲染设置
```

---

## 2. Ego/POV View (第一人称视角) 投影

### 2.1 POV相机绑定机制

**代码位置**: `create_level_sequences_csv.py` 第620-750行

**关键信息**:

1. **相机附加点**: `head` 骨骼/关节
   ```python
   attach_section.set_editor_property("attach_socket_name", "head")
   ```

2. **相机局部偏移** (相对于head关节的局部坐标系):
   ```python
   local_offset = unreal.Vector(0.0, 0.0, 0.20)  # (X, Y, Z)
   ```
   **注意**: 这是在head的**局部坐标系**中的偏移


   ```
3.相机的朝向
根据head的旋转和位置信息计算相机的位置和朝向，从而计算相机系下的3D 点位置具体实现上就是加一个点，它位于head的前方0.2m，而前方指的是跟随head所指向的“前方”即面朝的方向）这个东西如何算就要参考head的orientation本身，原生方法：使用 SMPL-X 库的 forward() 方法计算所有关节的全局变换（global transforms），然后提取 head 关节的orientation. 
由于smplx的Tpose中head的关键的朝向是(0,0,1)即z轴也就是向前，所以orientation head Z即z轴加上head的全局旋转就是前方，而头顶上方head Y就是Y轴加上head的全局旋转. 而我们的相机就位于head点向head Z方向offset 0.2m, 然后相机的光轴朝向是向身下也就是head Y的负方向。相机是方形横向的，所以传感器是上就是head z为照片的向上方向。这样你就可以得到相机的旋转

### 2.2 POV坐标计算流程

**⚠️ 重要警告：本节内容需要根据实际的FBX head骨骼定义和Unreal attach机制进行验证和调整**

**前提**: POV相机是在**head关节的局部坐标系**中定义的。该坐标系与SMPLX的root坐标系不同。

**步骤1: 通过SMPLX FK获取所有关节在SMPLX坐标系中的位置**

```python
# 使用SMPLX模型FK计算，包括global_orient和transl
# 得到所有关节在SMPLX坐标系中的绝对位置
# joints_smplx: (T, 55, 3) SMPLX坐标系，前55个关节
```

**步骤2: 获取head关节的位置和旋转 (SMPLX坐标系)**

```python
# head关节通常是关节索引15 (SMPLX标准)
head_joint_idx = 15
head_pos_smplx = joints_smplx[:, head_joint_idx, :]  # (T, 3)

# head关节的旋转矩阵 (从SMPLX FK中提取)
# 这是head相对于root的旋转
head_rotation_matrix_smplx = get_joint_rotation_smplx(body_pose, head_joint_idx)  # (3, 3)
```
然后我们就可以如前所述计算相机在smplx坐标系中的位置和朝向。
然后把所有的点转换到相机坐标系下，最后进行投影。
这里不需要进行任何有关Unreal坐标系的转换。


## 2.3 POV投影逻辑
假设前面我们计算的cam系的3D点位置以及完全正确
下面我们就直接用fisheye投影公式进行投影
核心物理模型：标准等距鱼眼 (Pure Equidistant Fisheye)这就变成了一个纯粹的几何问题：光轴对齐：相机坐标系下，光轴上的点 $(D, 0, 0)$ 必须投影在图像中心 $(512, 512)$。投影规律：偏离光轴的角度 $\theta$ 直接决定半径 $r$。模型公式：$r = f \cdot \theta$ (其中 $f=326$)。实现代码 (纯净版)既然你已经算出了相机系下的 3D 点，我们需要做的唯一件事就是轴向对齐（Unreal 系转光学系）。假设你的输入：points_3d_cam: 是在 Unreal 坐标系下的相对坐标。X 轴：正前方 (Depth)Y 轴：正右方Z 轴：正上方目标图像：标准光学成像（右边物体在图像右边，上面物体在图像上面）。Pythonimport numpy as np

def project_cam_points_to_fisheye_pure(points_3d_cam, img_size=1024, f=326.0):
    """
    纯净版鱼眼投影：将相机系下的3D点直接投影到鱼眼图像。
    不包含任何额外的旋转或翻转补丁。
    
    Args:
        points_3d_cam (np.array): Shape (N, 3)
                                  假设输入为 Unreal Camera 坐标系:
                                  X=前(Depth), Y=右, Z=上
        img_size (int): 图像尺寸，默认 1024
        f (float): 等效焦距，默认 326.0
        
    Returns:
        pixels (np.array): Shape (N, 2). 像素坐标 [u, v]。
                           不可见点(背后或超视场)的值被设为 [-1, -1]。
    """
    
    # 1. 提取坐标 (Unreal 定义)
    x_ue = points_3d_cam[:, 0]  # 前
    y_ue = points_3d_cam[:, 1]  # 右
    z_ue = points_3d_cam[:, 2]  # 上

    # 2. 转换为标准光学坐标系 (Optical Coordinate System)
    # 光学系定义: Z=前(光轴), X=右, Y=下
    z_opt = x_ue       # UE的前 -> 光学的前 (深度)
    x_opt = y_ue       # UE的右 -> 光学的右
    y_opt = -z_ue      # UE的上 -> 光学的下 (图像坐标系Y通常向下)

    # 3. 计算球面坐标
    # r_3d: 点到光心的欧几里得距离
    r_3d = np.sqrt(x_opt**2 + y_opt**2 + z_opt**2)
    
    # theta: 入射角 (与光轴 Z_opt 的夹角), 范围 [0, pi]
    # 防止除0
    safe_r = np.maximum(r_3d, 1e-6)
    theta = np.arccos(np.clip(z_opt / safe_r, -1.0, 1.0))
    
    # phi: 图像平面上的极角 (atan2(y, x))
    phi = np.arctan2(y_opt, x_opt)

    # 4. 应用等距鱼眼投影模型 (Equidistant)
    # r_2d = f * theta
    r_2d = f * theta

    # 5. 极坐标 -> 像素直角坐标
    cx, cy = img_size / 2.0, img_size / 2.0
    
    # u对应x方向(右), v对应y方向(下)
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)

    # 6. 可见性检查 (Visibility Check)
    # 条件1: 点必须在相机前方 (z_opt > 0 或 theta < 90度)
    # 条件2: 点必须在180度视场内 (theta <= pi/2)
    # 给一点极小的容差 1e-3
    is_valid = (z_opt > 1e-3) & (theta <= (np.pi / 2 + 1e-3))
    
    # 7. 组装结果并处理无效点
    pixels = np.stack([u, v], axis=1)
    
    # 将无效点的坐标设为 [-1, -1]
    pixels[~is_valid] = [-1, -1]

    return pixels

# ==================== 验证逻辑 ====================
if __name__ == "__main__":
    # 构造几个关键方向的点 (Unreal系: X前, Y右, Z上)
    test_points = np.array([
        [100, 0, 0],     # 1. 正前方 (光轴) -> 应该在中心 [512, 512]
        [0, 100, 0],     # 2. 正右方 (90度) -> 应该在右侧边缘 [1024, 512]附近
        [0, -100, 0],    # 3. 正左方 (90度) -> 应该在左侧边缘 [0, 512]附近
        [0, 0, 100],     # 4. 正上方 (90度) -> 应该在上方边缘 [512, 0]附近 (注意Y向下)
        [-50, 0, 0],     # 5. 正后方 -> 应该无效 [-1, -1]
        [100, 100, 0],   # 6. 右前方45度 -> 应该在右侧中间区域
    ])

    result = project_cam_points_to_fisheye_pure(test_points)

    print("投影结果检验:")
    names = ["正前", "正右", "正左", "正上", "正后", "右前"]
    for name, pt, res in zip(names, test_points, result):
        print(f"{name:4s} {str(pt):15s} -> 像素: {res.astype(int)}")

代码逻辑的关键点抛弃旋转：我们不再对点进行 225 度的旋转。因为你的 points_3d_cam 已经是相机系下的坐标了，正前方就是 (X>0, 0, 0)。抛弃翻转 (Flip)：代码中直接使用 $u = cx + r \cos(\phi)$。这意味着如果物体在相机的右边（Unreal Y+），它就会投影到图像的右边（Pixel u > 512）。这是符合物理直觉的。注意：如果你的原始脚本生成的 Fisheye 图片看起来是左右镜像的（左手系与右手系渲染导致的常见问题），那你可能需要在最后一步手动加回 u = 1024 - u。但从纯数学投影角度，上述代码是正确的。无效点处理：使用了 (z_opt > 0) & (theta <= pi/2) 作为判断条件。利用 Numpy 的 boolean indexing 直接将无效点赋值为 [-1, -1]，方便你后续过滤。轴向映射 (Swizzle)：Unreal (X-Front, Y-Right, Z-Up) $\to$ Optical (Z-Front, X-Right, Y-Down)。这步非常关键，否则你的“上”会变成“前”，或者“右”会变成“上”。你可以直接运行这段代码中的 __main__ 部分，输出结果应该完美符合你的直觉（正前在 512,512，正右在 1024 附近）。

## 3. 相机渲染参数

### 3.1 Third-Person View参数

**代码位置**: `create_movie_render_queue.py`

**分辨率**:
```python
# 第66-67行
output_setting.output_resolution = unreal.IntPoint(1280, 720)  # 非preview模式
# 宽×高: 1280×720像素
```

**焦距计算**:
```python
# 从camera_hfov计算焦距
sensor_width = 24.0  # mm (默认传感器宽度，Unreal CineCamera默认值)

focal_length = sensor_width / (2.0 * tan(radians(camera_hfov) / 2))

# 例: camera_hfov = 65.470451°
# focal_length ≈ 28mm (标准广角镜头)
```

**投影公式**:
```python
def project_3d_to_2d_third_person(pos_camera, focal_length, sensor_width, 
                                   image_width=1280, image_height=720):
    """
    将相机坐标系中的3D点投影到2D图像
    
    pos_camera: (3,) [x_cam, y_cam, z_cam] 单位=cm
    focal_length: 焦距 (mm)
    sensor_width: 传感器宽度 (mm)
    image_width, image_height: 图像分辨率 (像素)
    """
    x_cam, y_cam, z_cam = pos_camera
    
    # 检查深度
    if z_cam <= 0:
        return None  # 点在相机后面
    
    # 归一化坐标 (-1到1范围)
    x_norm = x_cam / z_cam
    y_norm = y_cam / z_cam
    
    # 转换为像素坐标
    sensor_height = sensor_width * image_height / image_width
    
    pixel_x = (x_norm * focal_length / sensor_width + 0.5) * image_width
    pixel_y = (y_norm * focal_length / sensor_height + 0.5) * image_height
    
    # 检查是否在图像范围内
    if 0 <= pixel_x < image_width and 0 <= pixel_y < image_height:
        return (pixel_x, pixel_y)
    else:
        return None
```

### 3.2 POV View参数

**代码位置**: `create_level_sequences_csv.py` 第640-660行

**分辨率** (正方形):
```python
# Cube map每个face
output_resolution = (720, 720)  # 宽×高
```

**传感器设置**:
```python
# 第653-658行
sensor_size = 24.0  # mm
filmback.sensor_width = sensor_size
filmback.sensor_height = sensor_size  # 1:1纵横比
```

**视野**:
```python
panoramic_hfov = 90.0  # 度
focal_length = sensor_size / (2.0 * tan(radians(panoramic_hfov) / 2))
# focal_length = 24.0 / (2.0 * tan(45°)) = 12mm
```

**投影公式** (每个cube face):
```python
def project_3d_to_2d_pov(pos_camera, face_id, 
                         focal_length=12.0, sensor_size=24.0, 
                         resolution=720):
    """
    POV cube map投影
    
    pos_camera: (3,) [x, y, z] 相机坐标系，单位=米
    face_id: 0-5 (front, back, left, right, up, down)
    """
    # 见2.3节的project_to_cube_face函数
    pass
```

### 3.3 渲染设置总结

| 参数 | Third-Person | POV/Ego |
|------|--------------|---------|
| 分辨率 | 1280×720 | 720×720 (×6) |
| 传感器 | 24mm×13.5mm | 24mm×24mm |
| HFOV | 可变(通常65.47°) | 90° (固定) |
| 焦距 | ~28mm | ~12mm |
| 纵横比 | 16:9 | 1:1 |

---

## 4. 坐标系约定

### 4.1 Unreal Engine坐标系

```
X轴: 右侧 (Right)
Y轴: 前方 (Forward/Front)
Z轴: 上方 (Up)
单位: 厘米 (cm)
旋转: 左手坐标系，Yaw-Pitch-Roll
```

### 4.2 SMPLX动画坐标系

```
X轴: 右侧 (Right)
Y轴: 上方 (Up) - 注意: transl[1]代表高度
Z轴: 前方 (Forward)
单位: 米 (m)
旋转: global_orient[1] (Y轴旋转) 对应水平面内的朝向
```

**关键对应关系**:
- SMPLX的Y轴(上) → Unreal的Z轴(上)
- SMPLX的Z轴(前) → Unreal的Y轴(前)
- SMPLX的X轴(右) → Unreal的X轴(右)
- 简记: 只需交换Y和Z维度的值 (z'=y, y'=z, x=x')

### 4.3 相机坐标系 (OpenCV约定)

```
X轴: 右侧
Y轴: 下方
Z轴: 前方/深度方向
原点: 相机光心
```

### 4.4 图像坐标系

```
原点: 左上角 (0, 0)
X轴: 向右 (列)
Y轴: 向下 (行)
单位: 像素
```

### 4.5 坐标转换矩阵

**SMPLX → Unreal (坐标轴交换)**:
```python
# 坐标轴对应关系
def smplx_to_unreal_coords(pos_smplx):
    """
    SMPLX坐标系 → Unreal坐标系
    
    SMPLX: X=右, Y=上, Z=前
    Unreal: X=右, Y=前, Z=上
    
    变换: x'=x, y'=z, z'=y (只交换Y和Z)
    """
    x_unreal = pos_smplx[0]  # X保持不变
    y_unreal = pos_smplx[2]  # Z → Y'
    z_unreal = pos_smplx[1]  # Y → Z'
    return np.array([x_unreal, y_unreal, z_unreal])
```

**Unreal → Camera (坐标变换 + 平移)**:
```python
# 假设相机位于(0, 0, 170)，朝向X正方向
def unreal_to_camera_coords(pos_unreal, camera_pos=np.array([0, 0, 170])):
    """
    Unreal坐标系 → 相机坐标系 (OpenCV约定)
    
    Unreal: X=右, Y=前, Z=上
    Camera: X=右, Y=下, Z=前(深度)
    """
    pos_unreal = np.array(pos_unreal)  # cm
    pos_cam_center = pos_unreal - camera_pos
    
    # 轴映射
    x_cam = pos_cam_center[0]   # X → X (右)
    y_cam = -pos_cam_center[2]  # -Z → Y (下)
    z_cam = pos_cam_center[1]   # Y → Z (深度/前)
    
    return np.array([x_cam, y_cam, z_cam])
```

**完整变换链**:
```
SMPLX Coords (m) 
    ↓ [坐标轴交换: x'=x, y'=z, z'=y]
Unreal Coords (m)
    ↓ [Yaw旋转, 左手系]
Rotated Unreal Coords (m)
    ↓ [×100 + 初始化偏移]
World Coords (cm)
    ↓ [平移到相机中心 + 轴映射]
Camera Coords (cm)
    ↓ [透视投影]
Image Coords (pixels)
```

---

## 5. 坐标系验证与调试

### 5.1 SMPLX与Unreal坐标系对应验证

**已验证的对应关系**:

1. **旋转对应** (已确认):
   - SMPLX的`global_orient[1]` (Y轴旋转) ↔ Unreal的`Yaw` (Z轴旋转)
   - **方向相反**: 需要取负号或使用左手坐标系旋转矩阵

2. **高度对应** (已确认):
   - SMPLX的`transl[1]` (Y维度) = 高度
   - Unreal的`Z` = 高度
   - 变换: `Unreal.Z = SMPLX.Y`

3. **完整坐标轴对应**:
   ```
   Unreal.X (前) = SMPLX.Z (前)
   Unreal.Y (右) = SMPLX.X (右)
   Unreal.Z (上) = SMPLX.Y (上)
   ```

### 5.2 验证测试用例

**测试1: 零位姿验证**
```python
# 使用全零的body_pose和global_orient
# 检查T-pose下的关节位置是否符合预期
body_pose = np.zeros((1, 63))
global_orient = np.zeros((1, 3))
transl = np.array([[0, 1.0, 0]])  # Y=1米高度

output = smplx_model(body_pose=torch.tensor(body_pose),
                     global_orient=torch.tensor(global_orient),
                     transl=torch.tensor(transl))

# 检查: 转换后的Z坐标应该约为100cm (1米)
pos_unreal = smplx_to_unreal_coords(output.joints[0, 0].numpy())
assert abs(pos_unreal[2] - 1.0) < 0.01, "高度转换错误"
```

**测试2: Yaw旋转验证**
```python
# 对比SMPLX的Y轴旋转与Unreal的Yaw旋转
# 例如: 设置init_yaw=90度，检查是否与global_orient[1]=-90度等效
```

**测试3: 关节投影验证**
```python
# 将计算的2D关节位置叠加到渲染图像上
# 检查是否与实际渲染的人体位置对齐
```

### 5.3 常见坐标系错误

| 错误现象 | 可能原因 | 解决方法 |
|---------|---------|---------|
| 人物倒立 | Y/Z轴混淆 | 检查坐标轴交换逻辑 |
| 人物镜像 | 左右手坐标系混用 | 使用左手旋转矩阵 |
| 高度不对 | 米/厘米单位错误 | 检查单位转换 |
| 旋转方向反 | Yaw符号错误 | 使用左手系旋转或取反 |
| 关节偏移 | 坐标系转换顺序错误 | 先转坐标系，再旋转 |

---

## 6. 实现检查清单

### 6.1 Third-Person实现步骤

- [ ] 读取CSV文件，提取Body行的X,Y,Z,Yaw
- [ ] 加载SMPLX动画的global_orient, transl, body_pose
- [ ] 使用SMPLX库进行FK，得到SMPLX坐标系中的关节位置
- [ ] **坐标系转换**: SMPLX (X右,Y上,Z前) → Unreal (X前,Y右,Z上)
- [ ] **应用Yaw旋转**: 使用左手坐标系绕Z轴旋转
- [ ] 添加初始化位置偏移 (米→厘米转换)
- [ ] 转换到相机坐标系 (Unreal → Camera)
- [ ] 使用针孔相机模型投影到2D
- [ ] 可视化验证（叠加到渲染图像上）

### 6.2 POV实现步骤

- [ ] 通过SMPLX FK计算局部关节位置（不用global_orient/transl）
- [ ] 提取head关节的位置和旋转
- [ ] 计算相机在局部坐标系中的位置和朝向
- [ ] 对每个关节判断属于哪个cube face
- [ ] 投影到对应的cube face 2D坐标
- [ ] 验证每个关节只出现在一个face上
- [ ] 可视化验证（6个方向的图像）

### 6.3 验证方法

1. **视觉检查**: 将投影的2D关节叠加到渲染图像上
2. **边界检查**: 确保所有可见关节的2D坐标在图像范围内
3. **深度检查**: Z值为正（在相机前方）
4. **遮挡检查**: 对比深度图验证前后关系
5. **对称性检查**: 左右关节在图像中应呈镜像对称（正面视角）
6. **高度验证**: 检查脚部关节的Z坐标应接近0（地面）
7. **旋转验证**: 对比不同Yaw值的序列，验证旋转方向正确

---

## 7. 代码参考位置

| 信息 | 文件 | 行号 |
|------|------|------|
| CSV解析 | `be_generate_sequences_crowd.py` | 451-510 |
| Body初始化 | `create_level_sequences_csv.py` | 900-980 |
| 3rd相机设置 | `create_level_sequences_csv.py` | 304-353 |
| POV相机绑定 | `create_level_sequences_csv.py` | 620-750 |
| 渲染分辨率 | `create_movie_render_queue.py` | 60-67 |
| 焦距计算 | `create_level_sequences_csv.py` | 299-301 |
| Yaw旋转应用 | `be_generate_sequences_crowd.py` | 108-118 |

---

## 8. 常见问题

**Q1: 为什么Yaw旋转只影响XY平面？**  
A: Yaw是绕Z轴（垂直轴）的旋转，只改变水平方向，不影响高度。

**Q2: POV模式下body的X,Y,Z是否有意义？**  
A: 是的，它们定义了body在世界坐标系中的位置，虽然相机是局部绑定的，但body的全局位置影响与环境的交互和可见性。

**Q3: 如何处理多个body的场景？**  
A: 每个body有独立的初始化位置和旋转，分别处理。CSV中的Index字段区分不同的body。

**Q4: camera_hfov在哪些情况下会变化？**  
A: 不同序列可以设置不同的camera_hfov模拟不同焦段。从Group行的Comment字段读取。

**Q5: POV的6个方向图像如何命名？**  
A: 序列名包含view描述，例如`seq_000000_pov_front`, `seq_000000_pov_back`等。

**Q6: 为什么要先做坐标系转换再做Yaw旋转？**  
A: 因为Yaw旋转是在Unreal坐标系中定义的（绕Z轴），所以必须先将SMPLX坐标转换到Unreal坐标系，然后再应用Yaw旋转。

**Q7: SMPLX的Y轴旋转为什么与Unreal的Yaw方向相反？**  
A: 这是因为两个坐标系的手性不同。SMPLX使用右手坐标系，Unreal使用左手坐标系。在进行坐标轴交换（Y↔Z）后，旋转方向也会相应反转。

**Q8: 如何验证坐标系转换是否正确？**  
A: 
1. 检查人物高度：脚应该在地面附近（Z≈0）
2. 检查朝向：Yaw=0时人物应朝向相机（X正方向）
3. 视觉验证：将计算的关节投影到渲染图像上，应该完全对齐

---

## 9. 下一步行动

1. **编写CSV解析器**: 提取初始化位置、旋转和相机参数
2. **实现坐标转换函数**: 
   - SMPLX → Unreal (坐标轴交换)
   - Yaw旋转 (左手坐标系)
   - Unreal → Camera (坐标映射)
3. **SMPLX FK计算**: 使用官方SMPLX库获取关节位置
4. **验证投影精度**: 对比ground truth logger导出的相机参数
5. **处理边界情况**: 关节在图像外、遮挡、depth<0
6. **批量处理**: 自动化处理所有序列
7. **调试工具**: 编写可视化脚本叠加2D关节到图像

---

**文档版本**: 2.0  
**最后更新**: 2025-11-15  
**对应代码版本**: bedlam_render main branch  
**变更记录**: 
- v2.0: 修正SMPLX与Unreal坐标系对应关系，明确坐标轴交换和左手系旋转
- v1.0: 初始版本
