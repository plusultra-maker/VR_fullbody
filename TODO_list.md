## TO DO in the future
- camera & render
  - fisheye的数学模型确认，和real camera的对齐
  - domain adaptation
    - 2D loss
    - 3D loss
- model

## 1.27-1.28
- data preprocess
  - 加上hand tip vertex
  - 搞定pca表示
- render
  - 发现pov的cam rand的xyz和yaw pitch roll的定义可能与一般的理解不同（指的在unreal里）
    - x是往人的左为正，y是往下为正，z是往前为正
    - rot以front为例(front指的是垂直向下的视角，基础的旋转是(0,0,90))：
      - roll是画面旋转，画面逆时针转为正（也就是cam是俯视的顺时针）
      - pitch是光轴向前向上仰为正
      - yaw就是向右转为正
  - 范围--为了与现实对齐
    - delta x: 0 +- 3 cm
    - delta y: 0 +- 3 cm
    - delta z: 22 +- 3 cm
  - 要把synthetic data的裁切也跟现实对齐
  - 看了一下jian wang之前的external view的数据集，画面质量对于进行whole body的mocap有点太差了, 可能比较难以使用

## 1.25
- configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py
  - bedlam_dual_view_joint_train_with_hand_IKNet_equidistant/20260124_225547效果很好
MPJPE_body: 0.026379482820630074
MPJPE_end: 0.05434984341263771
MPJPE_left_hand: 0.017493560910224915
MPJPE_right_hand: 0.017579730600118637
    - 手部有细节
  - 只有一个问题./test_for_output_full_sequence_npz.sh显示出来的gt是左右颠倒的，注意debug一下--发现是可视化脚本的坐标系的问题，已经修改
    - 感觉有些手部的FK后的细节也不对，比如right hand finger（pinky显著曲折）
      - sample_highbmi_5000_seq_004035_frame_0085 -- 可能只是奇怪的个例
      - 


## 1.23
- model要改的
  - dataloader ppl
    - ✅ jpg格式支持
      - 适应jpg格式的img读取（双视角全部为jpg格式）
      - 预处理已改为支持.png和.jpg，确保dataloader也兼容
    
    - ✅ 新字段读取
      - `gender`: 'male' or 'female' (用于SMPLX模型选择和IKNet)
      - `ego_camera_pose`: dict包含position(3,), rotation_w2c(3,3), rotation_rotvec(3,), translation_w2c(3,)
      - `bbox_3rd_norm`: dict包含center_x, center_y, width, height (归一化到0-1)
      - `left_hand_bbox_3rd_norm`, `right_hand_bbox_3rd_norm`: 归一化的3rd view手部bbox
      - `bbox_ego_left_hand_equid`, `bbox_ego_right_hand_equid`: Equidistant球面bbox
    
    - ✅ Equidistant Hand BBox Crop (关键实现)
      - **已实现**: `CropHandImagesEquidistant` 类 in `mmpose/datasets/pipelines/hand_transforms.py`
      - 输入: ego图像 + bbox_equid (theta_center, phi_center, delta_theta, delta_pixel_radial, delta_pixel_perp)
      - 输出: 正方形crop图像 (128x128)
      - **朝向规则**:
        - Up方向 = 沿半径向外 (远离图像中心，对应theta增大)
        - Left/Right方向 = 垂直于半径方向
        - 使用cv2.remap进行球面坐标到像素坐标的映射
      - Fallback: 如果bbox无效，使用pixel_bbox进行常规crop
    
    - ✅ 可见性过滤（已修正）
      - **错误理解已修正**: 不应在数据集层面过滤samples
      - **正确实现**: 
        - `CrossViewFusion`: 在attention计算时mask掉visibility < 0.25的view的tokens
        - `BodyJointNetWithIKNetGender.get_loss()`: 对visibility < 0.25的手部mask掉loss
        - `BedlamDualViewHandEquidistantDataset`: 只记录统计信息，不过滤samples
      - 阈值设为0.25，控制attention masking和loss weighting
  
  - model本身（part1：简单的改动）
    - ✅ FisheyeViT预投影验证
      - 确认fisheye_vit的pre projection是否被正确使用了（之前运行的时候有某些缺失的warning）
      - 检查投影方式是否为Equidistant模型 (r = f * theta)
      - 验证焦距f=326.0是否正确传递
    
    - ✅ Gender处理 (IKNet + FK)
      - **已实现**: `BodyJointNetWithIKNetGender` 类 in `mmpose/models/heads/body_joint_net_with_IKNet_gender.py`
      - **IKNet输入**: gender作为额外输入传入IKNet (通过`prepare_iknet_input()`方法)
        - Body IKNet: input包含joints + gender_token (99D = 10+87+2)
        - Hand IKNet: input包含hand_joints + elbow + gender_token (60D = 10+48+2)
      - **FK验证**: TODO (后续实现)
    
    - ✅ BBox Embedding Module (新增)
      - **已实现**: `DualViewJointPoseWithHandEquidistant` 类 in `mmpose/models/detectors/dual_view_joint_pose_with_hand_equidistant.py`
      - **3rd Human BBox Embedding** (4维 → 768)
        - `BBoxEmbedding` MLP: Linear(4→64) → ReLU → Linear(64→128) → ReLU → Linear(128→768)
      - **3rd Hand BBox Embedding** (4维 → 768)
        - 同样结构
      - **Equidistant Hand BBox Embedding** (7维 → 768)
        - 输入: theta_center, phi_center, delta_theta, delta_pixel_radial, delta_pixel_perp, r_center, cos_theta
      - **Neck Input Concatenation**:
        - Body: body_token + bbox_3rd_human_embed → proj(768*2 → 768)
        - Hand: hand_token + bbox_3rd_hand_embed + bbox_equid_embed → proj(768*3 → 768)
    
    - Ego Camera Pose应用 (可选，后续优化)
      - 可用于几何一致性验证
      - 可用于2D重投影loss的辅助计算
      - 暂时不作为model input，仅作为验证信息
      - **已实现**: 存储在 img_metas 中供后续使用
  
  - model本身（part2：后续优化，暂不实现）
    - FK验证 (使用gender-specific SMPLX模型)
    - 2D重投影loss (基于ego_camera_pose)
    - Hand joint表示优化 (PCA, local coordinates)
    - 更新的backbone (替代ViT)

### 实现文件总结
详见 [EQUIDISTANT_MODEL_INTEGRATION_SUMMARY.md](EQUIDISTANT_MODEL_INTEGRATION_SUMMARY.md)

---

## 1.22
- preprocess还需要改的
  - 首先把ego img的路径改为带equidistant的, 并把预处理脚本的ego view的joint等投影方式改回为equidistant model  
  - 加上数据里的male female，存储下来，从而在model里使用正确的smplx model，和标签
  - bbox
    - 改变ego view即fisheye img的hand bbox的计算方式，基于equidistant投影，用theta和phi来计算更合理的bbox（即径向为直线切向为圆弧的bbox, 且通过数值计算保证其delta theta=deta phi即在球面上等价于正方形. 同时在model的数据加载ppl环境进行crop使用的时候，按一个合理的映射把crop的区域规整化为一个正方形。
      - 注意用两个半径不对，并不是delta theta=deta phi是正方形。fisheye的投影是把一个半球映射到一个圆上，因此在球面上delta theta和delta phi相等的区域投影到图像上并不是正方形，而是一个径向为直线切向为圆弧的区域
      - 请看更新后的设计，应该是两个平行的直线和两个圆弧围成的区域
      - 并把bbox以其中心位置的theta和phi存下和其的size（delta theta和delta phi）存下
    - 把3rd view的human bbox也按其中心位置和size存下(注意归一化，现在的所有3rd img的原图分辨率是2560x1440，而我们读取的bbox pkl中的bbox也是基于这个分辨率的，因此要归一化)
    - 确定3rd view的hand bbox的计算方式，我不确定现在的pixel的位置是基于crop image的还是原图的，最好把它统一为基于原图的pixel位置，然后也按其中心位置和size存下
    - 后续这些信息都要分别作为model的input，各自通过mlp embedding成token然后concat进各自的neck的input
  - visibility的计算和舍弃，根据joints计算包含的vertex那个像素采样率更高，然后model里舍弃该view的阈值设为0.20
  - 把ego cam的角度和位置（与smplx joints 3d的gt信息坐标定义一致）也存下来作为gt信息


## 1.21
- debug ego view的投影问题
  - 现象
    - 有偏差的地方是，我们计算的2D joints position看起来和图像有比较小的偏差(尤其是手部的因为手部细致，所以看起来比较明显)，结果都是计算的joints位置相对图像上的手部关节是向fisheye图片的中心偏移的
      - 且不知道是由于近处的手会比较大的原因还是本身的机制，总之在离ego cam比较近的这个手部的关节和图像的偏差是相对小的，反而是离cam远的看起来偏差更明显（比如手臂伸直的时候，但这个观察从pixel level来说不一定可靠，因为离cam近的手部在图像上占的pixel更多，即使有偏差也不明显）
  - 可以确定的
    - joint的FK的计算的3D结果一定是准确的，因为在3rd的projection上现在得到的结果和图像是非常对齐的
  - 三种可能
    - fisheye的投影计算和image的转换过程对应不上
    - 我们在preprocess中计算ego cam的位置有问题
      - 一个是我们的计算的问题
        - 看起来没有问题，而且我目测和unreal看起来逻辑上也是对的，fbx的skeleton位置就是smplx fk的head的位置
      - 本身fbx和abc有一定误差，导致unreal中的ego cam位置不是我们预期的那个位置
        - 经过检查不是，本身rp的质量很高，很多没有误差的，有也不是这个程度
  - 解决！
    - 实际上简单的说就是omnicv的fisheye投影本身就不是一个普通的Equidistant model，它有一个自己的算法。其特点是在边缘比较接近equidistant model，但逐渐靠近中心部分反而有偏差
    - 因此为了给当前的data做annotation，就使用omnicv的投影来打表来计算投影位置得了。这样主要是为了获取一个好的annotation，具体现实的fisheye相机是如何来对齐，这时候我们就需要进行一个现实的fisheye相机的标定了，比较理想的情况还是用最简单的Equidistant model来找到一个比较好的对应，然后就可以进行后面的优化了。我们还是希望我们的模型比较robust，不需要完全准确的fisheye模型
- 数据的修改
  - 我们的visibility的估计结果也不是非常理想，见比如data/bedlam_dual/vis_test_200_crop_method_b_final/index.html，还是比较偏高，很多bbox截下来已经是相当没有意义的clip了
  - fisheye--还是应该和现实的对齐，把它裁剪为圆形范围，再进行后面的投影，这样才更符合现实。圆形外的应该是超出180°fisheye的

## 1.20 
- 目前的model的问题 （以work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped_0115/20260116_215958和work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped_continue_to_100/20260120_013038）
  - body的泛化性还可以，但是mpjpe_end还是metric和loss都比较高，在0.07左右，不知道这个对teleop是否够好； 或许可以加上bbox信息
  - 手部无论是train set的解析还是val的泛化性仍较为局限
    - 主要体现在train上的输出只有一个相对正确的手部朝向，以及一个大致的抓握程度（也不是特别明显），具体每个手指
      - 我仍然觉得应该考虑一下手部的joint loss要不要换一个表示，加强其中的手指的姿势的表示
        - 比如做每个手指自己的local角度表示（其实从简单的rot角度看，我们每根手指只有现实里只有2+1+1的四个自由度（或2-3个就足够正常manip的质量），因此要计算local joint loss最简单的方法就是对每根手指进行local的loss计算，(以index为例）把index1到wrist的连线旋转到竖直轴上并以index1为原点，计算index2和index3的local的joint pos loss)
            - 有个更简单的做法，就是把整个手旋转到一个标准朝向的姿势以把middle1-wrist连线旋转到竖直轴（比如z），且index1-pinky1连线与x轴垂直，然后计算每个joint的local pos loss，这样就避免了手部整体的朝向影响
          - 甚至于我们可以尝试一下类似hamer的去直接输出手指的pca表示而不是输出joint，这样更符合手部的逻辑
            - 可以再看看相关的paper是如何讨论这一点的
        - 另外我们可以选取一个vertex的点作为手指尖的joint来加强监督（很重要！）
      - 现在从metrics上看hand iknet要比hand的joint mpjpe的泛化性更差，也跟这个有关，因为当手指的joint预测的没有细节的时候，iknet看不到这些细节自然就无法正确预测
- 这两天要做的
  - [ ] debug ego view的投影计算问题
  - [ ] 完善model
    - [ ] 简单的可以很快实现的
      - [x] 验证fisheyevit的pre projection是不是work的
      - [x] 要在iknet中加上对性别的已知，并在数据中加上gender的信息
      - [ ] IKNet 后要FK 得到最后的joints mpjpe loss (注意这里也是需要知道性别的)
      - [x] 在body neck加上一个bbox位置的embedding token，在hand neck加上各自view的bbox位置embedding token
      - [ ] 看看有没有比vit更新的backbone
    - [ ] 有关手部的相对复杂的改动
      - [x] fisheye的hand bbox能不能把它类似的规整后再给vit
      - [ ] 手部添加一个手指尖的vertex作为joint（称之为index4 例如）
      - [ ] 手部的数据调整为pca表示
      - [ ] 添加手部更为local化的joint loss表示
      - [ ] 两次计算joints loss的时候加上3rd projection 的 2D loss
      - [ ] 手部也加上2D loss 
  - [ ] real world data collection and annotation
    - [ ] annotation
      - [ ] 详见docs/real_world_annotation_idea.md

## 1.16
- render
  - [ ] 我们先测试一下衣服和hdri环境能不能正常用
  - [ ] domain randomization
    - 3rd cam高度和角度（小范围），ego vam的trans和角度（小范围）
      - 这些在渲染里都是可以知道的，并可以在数据预处理阶段作为信息来帮助计算，但不可能作为model的input
    - 
    - 
- model
  - [ ] debug ego view的投影计算问题
  - [ ] 完善model
    - [ ] 要在iknet中加上对性别的已知
    - [ ] IKNet 后要FK 得到最后的joints mpjpe loss (注意这里也是需要知道性别的)
    - [ ] 两次计算joints loss的时候加上3rd projection 的 2D loss
      - TODO: 计算3rd view的2D joint gt
    - 

## 1.13
- model
  - 进展
    - [x] iknet之前的问题fix了，记得下次要引用iknet来训练，而不要resume整个model，最多就是load之前的前半段的model (还米有把之前的grab的整个数据都整过来来训练，注意就是把它们那个旋转对齐就可以，平移我们这里应该不需要管)
    - [ ] 在处理2D reprojection的问题
      - [x] 先focus 3rd的问题
        - 发现一部分好一部分坏，坏的普遍都是往右侧偏？且是整体平移的那种偏，说明是错在根节点上
        - 发现一个seq的内部便宜基本是一致的，怀疑应该是与seq的一些初始化计算的内容有关（比如root的初始位置漏计算了）
        - 发现与character无关，即anim name只有最后的数字后缀不同的情况，也有可能是有的好的，有的坏；说明只于具体的animation的那个npz有关
        - 现在看来可能仍是那个trans和pelvis本身有offset的问题（trans_vs_pelvis.txt）
          - 因此我们的旋转逻辑是对trans进行yaw旋转，然后再进smplx，那么这个可能是不对的
            - 我现在无法确定的就是你对trans，global_orient的值进行yaw旋转和(x,y)平移，再进行FK得到的joints pos；是否等同于你先用原始的trans进行FK得到joints pos，然后再对这些点的3D位置进行平移和yaw旋转，这样两者是否等同
          - 显然上面的后者是一个更保险的逻辑，就是原版的FK逻辑，先FK出来所有的joints位置，然后我们再对所有的joints的那个绝对位置进行换坐标系什么yaw旋转之类的（然后先不去管那个trans的fixed值，暂时不知道怎么存）
          - 下面我们就是要验证上面两者是不是是等价的，目前看来不是
        - 很好我们找到问题了！！！
          - 原因是smplx的定义里trans的值和pelvis的位置有一个offset，这个offset应该是只与beta有关，而且在smplx的params无论是trans/global ori/body pose的任意变化下这个值都是不变的。也就是说无论你的motion是什么，这个offset都是固定的，不随着你的motion进行旋转的
          - 而区别就在于，当我们在ue里使用外加yaw旋转的时候，我们本质上是对所有的body上的点进行的yaw旋转，从FK的角度来说这个offset应当是被一起旋转的。而我们之前的逻辑是直接对trans/global ori进行yaw旋转后FK，这样就导致了这个offset没有被正确旋转，从而导致了整体的joints位置可能是偏移的
  - 见上文
    - 我们要重新思考一下从这里到可以被protomotion用的正常的npz要如何转换
  - IKNet pretrain
    - 丰富一下，可以随机更多的yaw旋转

## 1.12
- 这里我先写一下能实现这个用dual view real image进行pseudo gt生成的思路
  - 首先egopw这个数据集是可以用的，有双视角的，可以直接拿来用试试
  - 一个角度是follow 之前的(https://arxiv.org/pdf/1909.12828)这种基于好的初值，来进一步根据2D reprojection loss来优化的思路
    - 类似jian wang本质上使用了比较靠谱的部分是3rd view 2D joint，来作为重投影后的2D joint的优化目标。这个显然是我们需要做的
      - 当然他们使用了一个外部的模型对3rd view的3D joint进行了估计，然后直接作为优化监督，这个我们不要
    - 下面的问题就是如何利用ego view的图像来辅助
      - 一个方法是我们也训练/找到一个好的ego view的2D pose estimation模型，然后提取出一些有意义的关键点来作为额外的2D监督（还没想到什么好的方法）--这个似乎比较难
      - 或者就是用Silhouette-Based来辅助优化（甚至如果其准确率优于2D且不太慢，我们可以两个视角都用silhouette-based的方法来优化）
        - 这个需要我们先实现silhouette-based的优化方法
        - 然后我们需要对ego view的图像进行segmentation，得到人体的mask
          - 这个可以用一些foundation model来做，比如segment anything model (SAM)--https://arxiv.org/pdf/2509.23888 这个是可以做的
- 重新一下现在的test结果， 在phys上

## 1.9
- 首先先解决一下显著的loss_ik_body这个metrics看起来在train和eval的时候显著不统一
- 然后整理一下model，清理之前不合理的部分
  - fisheye model每次在import的时候会有报错，解决一下
  - 调整cross-view neck的input，加上bbox位置信息（具体就把bbox用mlp embedding成一个token，然后concat进input）
    - body的那个，要加上3rd bbox的信息
    - hand的两个，各自加上各自双视角的bbox位置信息
      - 考虑一下能不能把hand的crop给展平，使其变得更贴近真实的手部图像
  - [x] 改一下joints output set结构
    - body的部分不加finger tips，这部分就完全由body的model来预测（因为后期反正要拼起来，所以没必要）。
    - 然后hand的部分就是去预测手的上的15个，以wrist为原点，不需要加elbow了
    - 为了后面的iknet处理方便，可以先把他们拼为一个整体whole-body joints, 且这样是没有冗余的（不像之前有重复的elbow和个别手的joints预测）
  - [x] 改一下iknet的结构
    - 由于前面把hand和body的joints 输出拼在一起为whole-body joints了，因此iknet的input就可以根据下面的需求对这个whole-body joints进行拆分
    - 然后iknet改为分开的3个网络，其中body iknet接受的input joints set是：仍是25个body部分的，外加每只手的index1和pinky1. 共29个。输出就是body的global ori和21个joint的rot（即所有body部分的params）
    - 左右手的iknet则是各自接受15个joint pos外加一个elbow（wrist为原点的local化的表示），输出各自的hand 45维表示（下面的pca的数据准备好后再改为pca 12维表示）
  - 最后如果2D projection的问题解决了，那么就加上2D loss
    - 这个2D loss要有两次，一个是在body joint output之后直接进行2D投影然后计算2D loss；第二个是在iknet输出smplx参数后进行FK得到3D joint pos然后投影计算2D loss
- 清理数据
  - [x] 先清理所有数据集里的坏file
  - [x] 把highbmi_5000的数据也改为high-res的
  - 我先去确认投影为什么不准的问题
  - 然后是pipi说的手腕少一个自由度的问题，看看这个数据里如何
  - 最好去洗一下数据，改成neutral的，这样iknet更有道理，因为anyway我们的那个physics character是没区别的
  - 然后验证一下hand的多样性问题，最好转换为pca表示（当然也要看后面的protomotion那里好不好支持）

## 1.5
- 考虑修正一些东西
  - bbox能input到model，iknet的input表示（关节数手和身体独立，独立网络输出），loss权重，男女的shape问题（最好换成统一的smplx模型）
- 数据
  - 继续验证手的多样性
  - 3rd的手的分辨率需要更高，并且多使用GRAB

## 1.4
- 帧对齐
  - 例如rp的seq_000741, npz和blender都是162帧，unreal只有0-158共159帧
    - 初步判断是unreal id+2=blender id，也就是image 121对应的是blender 123, 但blender是从1开始编号的，因此实际上blender的123对应的是npz的122
    - 从头看也是对的 unreal的-1对应blender的1, 即npz的0
    - 用了另一个例子也是这样的，即image的0对应blender的2, 即npz的1
- 投影的问题
  - 首先crop要再大一点，需要cover手指尖端，然后最好告诉其手的位置

## 12.23
- check render 
  - 首先是用3D check id对齐的问题
  - 然后是两个view 2D投影为什么有时候对不齐
  - 第三是衣服和环境，如何更diversity能贴近现实，动态模糊，曝光
  - fisheye的视角， 两个相机的random. 
  - 然后是组会讨论一下我想用real data再render另一个视角来finetune的事情

## 12.22
- 今天在这个repo里，主要需要做的就是两件事
  - 把IKNet接入model
    - 但要确保train iknet的数据（即smplx FK后的操作得到的数据形式）与preprocess中的joint pos的处理是完全一致的
    - 然后检查是不是两部分预训练被正确load了，

## 12.18
- 投影严格性的问题未解决
  - frame id对齐最好是对着unreal和blender的画面进行严格看
  - 保证了这个再来检查投影的问题
- 之前使用visibility对hand token进行加权的实验(20251211_131842)
  - 导致了左手不收敛，右手收敛，但右手结果也不如之前
    - 我分析可能在于并没有必要去影响那些包含了大部分手的情况，比较我们的遮挡计算本身并不严谨
    - 因此如果加权导致attention的过程被外部的结果影响 反而不稳定
  - 我们现在检查一下数据，如果数据看起来相对可靠，那么就只去把那些被完全挡住的情况进行mask，从而不影响其他情况
    - 数据的情况是大概每个视角60%-70%的手是完全可见的，但3rd的手是完全不可见的比例大概在20%左右，而ego的手完全不可见的比例大概在7%左右。这也说明partial可见在ego中很多，要到35%，但实际上可能没有这么高而是我们不严格的visibility计算导致的
    - 我们怀疑是这部分partial可见的情况把这个值交给model反而干扰了，因此去掉这些应用
    - 20251218_225753
      - 这个结果似乎是更好的，收敛的更好，且20个epoch看起来也还没完全训完，说明比较稳定

## 12.11 TODO
!!!!!!!!  2d projection still并不准确 为什么？
- double check fisheye/ 3rd camera model
- 用3D 来验证是不是数据真的对齐了

## 12.8-10
- 试了一下最简单的不用label直接随机灰度mask input
  - 似乎是有帮助的，只是
  - 进一步我们加label处理（我觉得应该不太复杂），要不然就不管让模型自己学（或者再搜一搜更靠谱的方法）
  - 明天上午加一下label，进行训练
  - 另外更重要的关注的点：既然现在的问题在于它能很好的表示手的方向，只是手指动作总是不对
    - 一是可能是数据的表示问题，就是这种global的3D points表示并不适合手部的细节，global的朝向主导了优化而手指的细节被忽略了（就像之前在body那里发现的那样）
    - 另一个更有可能就是data distribution本身的问题，就是数据本身手部的动作变化不够丰富，大都以放松为主
      - 这个有个方便的解决，就是我们拿mano渲染，来特别的训练这个hand部分
  - 我发现之前看错了
    - 实际上noise 结果的是用vitpose去初始化hand backbone的,而不是mask的
    - 因此首先说明我们单独处理hand的这个ppl肯定是非常有意义的，而且使用的这个ckp也确实是比较合适的
  - 现在我做一个对比实验，就是hand部分不引入任何body的那个token，纯hand单独处理，看看结果如何
    - work_dirs/bedlam_dual_view_joint_train/20251210_150618
    - 如果结果差不多的话，那么我们完全可以分离的看这个问题，直接用mano渲染来训hand部分
    - 实验结果
      - 如果不加body token, hand的结果再次不收敛了
      - 可能的原因在于我们没给过hand crop的位置信息给model
        - 这样model其实完全不懂hand在图像中的位置，而fisheye 图片中位置会严重影响hand的投影，而又有很大比例3rd view中hand是看不到的，所以崩掉了，因此我猜测其实只需要给出hand crop的位置信息就可以了
      - 明天试一下给hand crop位置的实验
- 加labeled hand visibility的实验
  - 

TODO:
- hand label加入transformer
- 去问kemeng要机器渲染，再问它们disk的事情
- 看一下那个讨论sim 2 real的问题paper https://arxiv.org/pdf/2312.02672
- 再查一下hand pose estimation中有没有讨论表示的问题，比如hamer等都是直接输出params的，是不是说明输出3D joint pos不好呢
  - hand 这篇 45d到12d pca的问题
- 检查一下fisheye，我们到底用没用对那些重投影之类的，之前model报缺的是什么


## 12.1
- 实验
  - 发现其实前面在改了model初始化后，body和hand的结果都还不错（有时候的确不能只看前几个epoch的结果）
    - 大概val集合上body和hand的mpjpe都在0.06左右，数据上看比之前稳定了很多
    - 可视化一下
      - body的部分基本看不出问题了，下一步就是拿一个连续的动画序列来看看，然后track一下
      - hand的部分，结果上看 大部分时候能正确的给出手的整体方向（但手心朝上的测试例就不行，手心还是朝下
      - 而具体的手部姿势则仍不行，基本给出的都是手偏伸直的姿势
  - 总结：
    - hand的问题的可能原因很多
      - 我认为最主要的是三点
        - 第一就是缺乏对occlusion的特别处理
          - 过多的无意义数据混杂，会导致cross-view的部分被干扰而变得保守
        - 第二就是数据集的问题，bedlam的数据手部动作其实并不丰富.还有部分原因是当前的highbmi数据集本身也是容易导致手部遮挡的
        - 第三就是pretrained backbone，不清楚现在这个backbone是否work的很好，需要找一个更稳定的backbone
          - hamer问题是vit-h太大，jianwang的不是vit-based的

## 11.27
- 确认一下我们的更改有没有什么问题
  - 先检查一下hand crop现在的情况，以及resize的逻辑
  - token哪里，现在的token从neck那里就不同了，检查一下是不是按我想的进行的
  - 刚刚的commit 
    - 称为hand/body separated cross view neck v0 
      - > 5b61e7023156f185123e17cc8c66cc58f93ab08 ）
      - 方法是全图cross view仍是四个task token一起过whole neck, 然后body token.detach()， hand token分别过各自的hand neck
    - 下面写一个v1 , 让hand token不过whole neck，只过hand neck
    - 再搞一个v2，就是hand token都不在3rd view vit那里初始化，而是只在hand neck前初始化
- 问题应该没有 就是需要优化手部的内容
  - bbox，我进行了改动，还是把hand的bbox弄小一些，以手的中心为中心而不是手腕为中心，这样hand占crop的比例会更大一些:bedlam_dual_highbmi_full_global_hand_dual_2D_1127.pkl
    - 我们先试一下这样会不会好一点
  - hand vit backbone--之前用的vitpose显然不合适，domain差的太大
    - 我先看一下hamer是什么size的
  - 如果都不行 那考虑是不是因为遮挡的问题导致model混乱了
- 发现初始化可能有问题

## 11.25
- 我觉得需要放大一些手部（用手部的那些点计算个bbox再略微放大），大不了upscale（以及分辨率换成128），而不是用现在的大bbox中很小的hand部分
  - 这样可以让vit更好地capture手部的细节
- find a fit vit backbone checkpoint for hand
  - Jian wang egowholemocap
    - check their hand estimation part
    - btw Zhiyang said we can talk with Jian wang to give some suggestions, I can get some problem I think
      - The important one is how we can trans knowledge from synthetic data to real image, they have some experience on this. What I am thinking is we could use light vision foundation model to help this, like SAM 3D pose
  - 

## 11.24
- data
  - [x] 注意IKNet确认坐标系使用的是什么系，我觉得smplx的系比较方便，因为后面还要FK，而unreal系更直观
    - 还是先smplx系吧，这个对mlp来说无所谓的
  - [x] 发现了重要的问题，就是帧id匹配
    - 实际上画面n帧对应的smplx gt数据是n+1帧
    - 只是个别场景发现可能还有点问题，就是vis_seq_001452_img0100_gt0101_offset+1这个大拇指对应上了，应该时间是正确对应的，但不知道为什么手gt看起来是很直的，而画面不是，晚点检查一下 _TODO_
  - [x] 改变了3D joints pos的点集合范围
    - 如前面所说，我添加了各两个手指到body内，这样应该适合IKNet的输入；手上加入了elbow
  - [x] 计算完成了3rd的2D joint pos gt
  - [ ] 计算ego的2D joint pos gt
    - 我想直接使用fisheye的投影模型来计算
    - 首先我们仍是参考scripts/dataset_preprocess/HAND_CROP_REPROJECTION_GUIDE.md中相关的渲染设定（比如图像的尺寸，包括pov cam attach到head的方式，但计算ego view的2D joint pos的逻辑完全改变，我们不再需要计算6个cube view的投影坐标然后转换，而是直接使用fisheye的投影模型来计算
      - 具体分两步走
      - 第一步我们要计算获取ego cam系下的joint 3D pos
        - 首先这里与global trans和global ori以及任何的初始化位置旋转都无关，所以在FK时将其设为0即可
        - 我觉得这里只需要保持在smplx的坐标系定义下计算即可，只需要正确的转换到opencv的图像坐标系即可
        - 具体我们现在FK是没问题的（仍参考原来的可视化脚本scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_2D.py），我们也有scripts/dataset_preprocess/visualize_dataset_joints.py这样的可视化脚本来将这些地面系的3D joints pos可视化，因此我现在需要的是确认如何获取这个理应attach到head的cam的实际的位置和朝向，从而计算其在cam系下的3D joint pos
          
- IKNet 
  - pretrain
    - 先用我们有的amass来训吧，暂时用rot表示的手部pose，明天确认一下如何用pca；更丰富的smplx数据在/home/boyang_intern/images/gendered_ground_truth里（当然子文件夹结构略复杂，读取的逻辑参考/home/boyang_intern/images/extract_bedlam_npz_from_csv_highbmi.py，这里我们不需要将其进行对应存储而只需要能正确的读取到npz文件从而获取有效的smplx参数数据）
  - pretrain的逻辑
    - IKNet的用于处理三个集合body和left hand, right hand的网络相互独立
    - 首先逻辑是我们要训练后面可以被load进去作为整个pipeline的最后一步，接在现在的BodyJointNet的各个head的输出的后面，利用各个joint集合来预测smplx的旋转参数
    - 具体的结构是各自都是独立的MLP
      - 输入是shape参数（来自已有的shape head）+对应的joint pos（来自BodyJointNet的对应的head输出）
      - 输出是对应的smplx旋转参数的6D表示，具体就是参考preprocess里存的各个集合的6D连续表示的形式
        - 我们不预测global trans，因此body部分输出就是global ori的6D表示+其他21个joint rot的6D表示，应该也是与preprocess里存的形式对应一样
      - 内部结构参考IKNet原论文,但我们先使用简单版本3层hidden(512d) mlp，输出就是类似preprocess中我们存的6D连续表示的各个部分的旋转参数
        - 为了方便暂时仍使用hand的rot表示，之后再改成pca
      - loss是对应的这些旋转参数的mse loss
    - 具体实现:
      - 获取input joint pos:我们的preprocess里已经有从最原始的smplx参数数据，计算出各个集合joint pos的方法, 因此现在只需要从更丰富的smplx数据文件夹中读取npz文件读出帧的smplx参数，然后用preprocess的代码计算出joint pos即可（注意为了提高泛化性，我们这里不再需要从csv获取原始的Yaw旋转，而可以直接随机生成一个yaw旋转，然后记得仍要叠加到smplx的global ori上，并确保记录这个新的global ori作为gt的一部分）
      - 获取gt：如前所述，类似preprocessing记录各个集合的smplx旋转参数的6D连续表示作为gt
      - 网络部分: 只需确保可以与configs/egofullbody/bedlam_dual_view_joint_train.py中描述的pipeline的head部分兼容，在预训练完成后可以在BodyJointNet的各个head的输出的后面加上同样的初始化定义后进行load就可以了
      - 训练：
        - 就是普通的从文件夹读数据计算需要的内容然后训练这些mlp网络
        - 具体的代码形式，我觉得由于这个应该比较好实现，不需要完全归类到mmpose的框架里，因此单独一套代码实现并能保证存储的模型兼容后面load进我们的mmpose中的dual view pipeline即可

## 11.15
- data
  - 需要再次确认一下smplx的global ori和FK结果，是不是能比较好的与至少是3rd的image的坐标系对应上
    - 这件事本身可能没有任何影响，但对我们理解可视化结果比较重要
  - 目前在计算3rd的相机系joint位置，因为涉及到smplx的坐标系转换到unreal的渲染系，以及仍是初始化位置和旋转与animation本身旋转的叠加，问题比较复杂，详见文档
  - 有关render的坐标系的xyz如何与smplx的global ori以及trans对应还需要进一步确认。global ori与Yaw的对应之前已经对应上了，渲染环境里的初始化Yaw旋转和global ori的第y维度（共3维度）旋转是对应但方向相反的。而我发现smplx的trans实际上第2维度即y维度代表上下，同样smplx FK过后也是Y代表上下，这与渲染环境中的z代表上下高度不同。因此总需要一个坐标系转换的步骤。我觉得我们的计算的逻辑应该是这样比较好，就是我们先完全通过smplx的库，以及完全使用smplx的npz文件的trans和旋转的原数据，进行FK计算和trans叠加得到在smplx的坐标系定义下，每一个帧的每个joint的绝对位置。然后我给出smplx的坐标系xyz相对unreal的渲染坐标系x'y'z'的值的变换：“z'=y;”。 先把前面得到的joint位置变换到渲染坐标系，然后再叠加整体yaw旋转（即绕z轴旋转），然后再加初始化的位置偏移，再减去相机位置，得到相机系坐标。
请你把这些内容补充修正在文档里。

## 11.12 
- hand crop
  - 我们先处理一下reprojection来获取2D gt
  - 3rd view 部分
    - 相机的位置是可以固定的，人物的位置也是可以从csv得知的
    - 因此可以求出所有点相对于相机系的坐标，然后从render的设置上得到焦段和图片尺寸 (1280*720)，就可以把所有的3D joint pos投影到2D图像上
  - ego view 部分
    - 相对tricky 一点
    - cube阶段:原始数据是6个方向的图像，首先我们需要求出所有的3D joint pos会投影到哪个方向的图像上，以及它们的投影坐标
      - 相机的offset在render的设置里，下面就是需要知道这个attach head的操作的头部位置和orientation
        - 头部位置应该就是head这个joint的pos, 那加上这个offset就可以得到相机的pos
        - 相机的orientation（因为相机相当于取6个方向的图像，这里说的就是front的方向）就是head joint的global ori的负方向
          - 其他5个方向的相机ori可以就是再加上对应的旋转（注意正方向）
        - 相机就是720*720的90度视角的cube视角图像，需要把每个joint 3D pos分别来计算它们在每个方向的投影坐标，判断它们是否在这个方向的图像上，以及它们的投影坐标（注意理论上每个joint 只会投影到一个方向的图像上）
        - 这时候就可以可视化检查一下
    - cube to 全景阶段以及全景到fisheye阶段
      - 由于都是靠一些库实现的，这些cv库应该可以得知它们对某个像素位置的投影坐标是如何计算的，因此只要把前面得到的在6视角cube图像上的投影坐标转换为全景图像上的投影坐标，然后再转换为fisheye图像上的投影坐标就可以了
  - 然后得到了这些2D joint pos的投影坐标后，由于手一般小于vit的256*256的分辨率，因此我们可以直接用这些2D joint pos为中心位置来计算一个256*256的bbox

## 11.10
- dataset
  - 刚刚解决了手部FK不对的问题，注意之后使用bedlam数据的时候，无论是preprocess还是model中涉及到使用smplx来FK的时候，都要把flat_hand_mean设置为True
    - 这样才能保证手部的姿态是正确的
  - 下面要在preprocess中增加一些数据预计算
    - 把smplx的hand pose多存一个PCA版本(这个好像没那么简单的实现，需要手动从那个12*45的矩阵逆变换回来），以便后面训练IKNet使用 （ _TOBEDONE_ 暂时跳过）
    - 我觉得应该再额外存一个完全无global旋转的手部joint pos, 用于详细的优化手部pos，这个可能可以用mano的模型，每只手的单独实现
      - 注意smplx的手部的pose是不是和mano是相同的，以及smplx的shape和mano的shape如何转换，也注意flat_hand_mean的设定
    - 同时需要把所有的body旋转参数（外加global ori）都额外存成6D连续表示, 应该是21个joint加一个global ori
  - 预处理双手的bbox
    - 发现我能找到的模型效果比较差
    - 最快最稳定的方法还是从数据的3D joint pos出发，投影到image plane上，然后根据这些2D joint pos来生成bbox
      - 3rd的比较好办，就是ego的image这要求我们能准确的知道我们那个fisheye的变换模型
- 测试6D连续表示的效果
- model 改为 predict joints positions + IKNet，建立一个新的
  - 简单的说，dataset和pipeline的相关内容只需要检测是否适配上面的修改，6D连续表示
  - model的部分则是backbone和neck的部分都不变，只是head和相应的loss计算需要变
    - 原来的head是直接输出smplx的params（当然two hands, body pose, global ori, shape等部分是根据各自的task tokens分别过head输出的）, 然后计算各个参数的loss，后面再用smplx的FK得到3D joint pos来计算joint pos的loss
    - 现在我们改为仍是这些heads, 只有shape的head直接输出shape参数（以及计算参数loss）, 剩下的都直接输出joint pos
      - body pose head: 输出smplx body的25个joint pos (75维) 
      - left hand pose head: 输出left hand local的15个joint pos (45维)
      - right hand pose head: 输出right hand local的15个joint pos (45维)
      - 并且直接计算这些joint pos的mpjpe loss，没有参数loss
    - 显然我们目前configs/egofullbody/bedlam_dual_view_train.py中指出的整个流程中有些需要修改，有些不要修改。请把需要修改的复制命名一个新版本从而不干扰之前的版本正常运行。比如应该基于mmpose/models/heads/body_rotation_net_v2.py重新复制并命名一个mmpose/models/heads/body_joint_net.py修改来实现这个head功能，比如mmpose/models/detectors/dual_view_pose.py整个描述整个model的流程的文件也要复制命名一个新的版本来修改，可以命名为dual_view_joint_pose.py，包括我们的config也要新建一个版本

## 11.9
- preprocess
  - 重新检查trans ,目前应该是没问题是0的
  - 重新检查FK的代码和结果，确保现在的输出确实是我们想要的样子（根据grok说FK应该得到手是21个joint，但我们现在的代码好像是15个joint
    - 经过漫长的搜索和确认，我们发现smplx的FK输出就是15个hand joint, 没有hand tips.
    - 而mano的FK输出才是21个hand joint, 包括hand tips
    - 这说明如果要pretrain IKNet以及缝合grab的数据，要注意这一点
    - 同时smplx原始数据，目前的amass一个是45维度，而不是PCA 12维度，在引入其他数据集时要注意
    - 最后我们的IKNet输出要是PCA 12维度，因此我们要在preprocess时把smplx的hand pose多存一个PCA版本
    - SMPLX的init和FK的可设置参数我们应该全部check一遍，比如flat_hand_mean=False,因为我们不确定bedlam的数据对应的应该是什么结果
      - 我把flat_hand_mean设置为True了，得到一个新结果看看如何bedlam_dual_highbmi_full_with_global_hand_mean_true.pkl
      - 确定了，我们的bedlam数据就是需要flat_hand_mean=True的时候才是对的，要不然FK的结果和照片动作对应不上

## 11.8-9
- 首先SMPLer-X的所有head输出都是6D连续表示，而我们用原始的欧拉角，可能就是为什么训练不稳定
  - 把所有的pelvis pose 和 body pose都改成6D连续表示
  - 手部用所谓的PCA参数表示
- 之前我们对wrist和hand的旋转的理解还是有很大问题 _重要_
  - 首先从smplx的params角度讲
    - body pose: 3+63维 (global ori + 21个关节*3维)；除了pelvis外所有的joint的旋转都是相对于parent joint的
      - 其中第0个关节是pelvis, 即global ori
      - 第1个关节是left_hip, 它的旋转是相对于pelvis的
      - 第2个关节是right_hip, 它的旋转是相对于pelvis的
      - ...
      - 20: left_wrist (左手腕关节，相对于 left_elbow)
      - 21: right_wrist (右手腕关节，相对于 right_elbow)
      - 也就是说这些joint的global position给定了，那么这里所有的body pose parameters都可以唯一确定
        - 其实可能不是，因为手部的问题。现实中所谓手的轴向旋转本质上是手腕相对肘关节的轴向旋转。如果只给出手腕相对肘关节的position，那么只能确定一个2D的旋转，没有法确定轴向旋转
        - 
      - 当然实际上smplx的FK给出的body joint pos是25个joint, 因为加了jaw和2个eye
    - hand pose：以left hand为例, 我们的原始数据是15个关节*3维的rot表示
      - 首先先说其mano意义上的hand global ori，实际上它就是以小臂即left_wrist的global ori为基础的，因此从joint pos意义上这个hand global ori是由left_elbow和left_wrist的position唯一确定的
        - 而我们现实世界里理解的手腕屈伸旋转，这个在rot参数上其实是被手部这些params中的各个关节1共同决定的（由于其实手掌没有那么高的自由度，因此这些关节1的rot参数实际上是有很强的correlation的，是冗余的，包括更远的finger joint rot也不是3D自由度的，所以PCA是有意义的）
      - 
    - shape
    - [x]再检查一下smplx的FK，尤其是手哪里，我怎么感觉这些数据都过度的屈曲了.大拇指感觉也不对
      - done， 见11.9有关flat_hand_mean=True的设定
- 另一方面，我觉得我们用IKNet也可以缓解这个问题
- 现在仍是两方面
  - 先是把pose相关的head输出都改为预测所有的3D joint pos，然后用IKNet来得到smplx的旋转
    - 可以先简单的维持目前的task tokens的设计,删去global ori的token，使用4个token
      - shape token (1个)
      - body pose token (1个)
      - left hand pose token (1个)
      - right hand pose token (1个)
    - 删去shared mlp的设计。先计算shape，shape token仍由一个单独的shape head直接输出shape参数
      - shape正常用参数loss计算loss
    - 然后为剩下的3个task token分别设计一个head，输出对应的3D joint pos. 这些head接受的输入是对应的task token
      - body pose head: 输出smplx body的25个joint pos (75维) 
      - left hand pose head: 输出left hand local的15个joint pos (45维)， 只平移以left wrist为0点，且不进行旋转变换 (即我们目前的pkl里记录的形式)
      - right hand pose head: 输出right hand local的15个joint pos (45维)，同上
      - 这里各部分直接拿pkl记录的每个部分3D joint pos作为gt来计算loss (mpjpe)
    - 接下来添加新的功能，就是对每部分的输出的3D joints pos添加对应的IKNet来得到smplx的旋转参数. 这些IKNet输入是对应的各自3D joints pos的集合以及前面得到的shape参数，输出是对应的smplx的6D旋转
      - 注意，由于wrist的rot实际上很大部分是由手部的pose来影响的，因此这里的IKNet input需要特别的设计一下
        - 每个hand pose IKNet的input除了hand local joint pos外，wrist已经为原点，但还需要加上对应的elbow joint pos (即left_elbow或right_elbow), 以及对应的wrist joint pos (left_wrist或right_wrist)
        - body pose IKNet的input则是是25个body joint pos,外加每只手的index1和pinky1, 因为它们表现出了手部的轴向旋转
      - body pose IKNet:  输出body pose的21* 6维的6D连续旋转参数，外加一个global ori的6D连续旋转参数，总共22*6维
      - left hand pose IKNet:  输出left hand pose的PCA参数
      - right hand pose IKNet:  输出right hand pose的PCA参数
    - 最后把shape参数和得到的这些smplx旋转参数拼接起来，送入smplx的FK得到最终的3D joint pos
      - 然后计算最终的3D joint pos与pkl中的3D joint pos的mpjpe loss
      - 以及各个参数的loss
    - 但注意这里有关键的问题
  - 然后把hand crop出来
    - 先使用HRNet来detect hand bbox -- egowholemocap进行了finetune, 不知道我们需不需要
    - 如果这样，考虑hand是不是local化，或者hand的cross-view的时候加上body task token

## 11.6
- [ ] bug fixing
  - 看实验结果，global ori的预测可能很差，因此我们要确认一下gt是不是正确的
    - 确认了，gt的global ori是正确的, 面朝x轴负方向是面对镜头
  - 似乎test还不兼容新的数据集形式，同时test对model的load也有一大堆不对应的

## 11.5
- [x] bug fixing
  - 目前改的split hands joints 版本
    - validation在tensorboard里根本没有新增的三个joint set的mpjpe记录 (smplx body joint, left hand local joint, right hand local joint)
      - 我的需求是对validation set把所有这些joint set的mpjpe都记录在tensorboard里，就像是之前记录mo2cap2 joint mpjpe一样
    - 在test的时候，因为test原来的代码是记录wholebody joint pos output, 现在我们的代码改成了3种joint set的output, 因此test代码也要改
      - 我希望是他可以仍然像是之前一样输出一个wholebody的55joints pos output（就是直接从smplx FK得到的，不需要后面的split hand处理）， 然后单独输出两个hand local joint pos output（纯smplx body的就不需要输出了）
      - 同时要修改visualization脚本，来分别visualize这mo2cap2 joint, wholebody joint, left hand local joint, right hand local joint
- improvement
  - [x] get more data 
    - [x] 恢复global ori的gt计算和输出，目前的data preprocessing中我们把global ori都设置为0了，首先global ori的gt除了平面旋转的维度都是应该可以直接从data获取的。而global的平面旋转的gt也可以用data+csv存储的屏幕旋转初始化来确定。
      - csv 中的yaw rot正方向是俯视顺时针
      - smplx global ori的第二维的正方向是逆时针，因此我们需要把csv中的yaw rot取负号
        - 并且单位为rad，要取余数到[-pi, pi]
      - 后面可以可视化检查一下
        - 看实验结果，global ori的预测可能很差，因此我们要确认一下gt是不是正确的 
          - gt是正确的, 面朝x轴负方向是面对镜头
    - [x] 恢复model中global ori的预测输出，目前我们把global ori的预测输出给忽略了
      - 这样我们就可以让model学习到更合理的global ori预测，从而让body pose的预测更加准确
      - 再确认一下下巴和眼球共9维度是不是被我们的model预测了，是不是参与了FK计算，得到的joint里是不是包括
        - 没有被预测，要在preprocess里把这些参数也设为0（因为反正我们不关心这些参数）
  - [x] positional embedding
  - [x] check grad_norm的意义
  - data usage
    - [ ] 目前smplx FK中我们使用的是male，我觉得我们需要在训练中增加一个性别参数的输出，从而让FK可以根据性别和body shape params来更准确的计算3D joint pos
    - [ ] 怀疑我们需要像之前deepmimic一样去着重优化末端关节的准确性，尤其是脚步，因此我们对mpjpe loss应该特别的select 出一个joint set来进行更高权重的loss计算（主要是脚和wrist）
      - 涉及到的joint是 (10,11,20,21) 即左右foot和左右wrist，可以直接从joint_body获取，其实就是计算loss_joint_body的那25个joint里选出这4个joint来计算一个单独的end joint loss，单独乘以一个更高的权重（写在config里）
  - hand
    - 首先目前hand的问题我觉得主要在两方面
      - [ ] hand pose representation (具体解释见grok:"https://grok.com/project/e653ad18-a25c-40ee-9702-4616ac2d3fdb?chat=a5b197bd-b6a2-4808-8286-adf4b6b71aaf" )
        - 结果(20251104_015040)来看，hand的global ori很明显不对，而且内部结构很可能overfitting，但因为我们的数据的hand variation本来就不多,所以其实比较难分辨
          - 理论上说，hand pose estimation从mano的角度来想应该先由body image来大致确定hand的位置和朝向，然后再由hand的crop image来确定更精细的hand pose
          - 这就需要我们再去思考smplx params是如何表达hand的（包括PCA是不是有帮助）
      - data--本身variation就不多
        - 虑还是多去用grab的数据（ check bedlam给出的另一部分rr的内容）
    - hand bbox preprocess (去了解一下先，尤其是没有)
    - IKNet
    - 首先可以先训一个hand的IKNet, 这个

## 11.4
- 新的3种joint set的
- check grad_norm的意义
- positional embedding还没加上，加了拿新的试一试

## 11.3
- 实验
  - old method (smplx params direct output)
    - 首先之前的方法scale up看起来效果不错
    - 但hand的方面在val上表现还是比较差
    - 首先一部分原因是因为wholebody 3D joint的写法很难指导精准的hand
    - 因此一个简单的尝试是把whole body 3D joint 换成 hand local 3D joint
      - 其实就是简单的在pkl data里分别存 hand local 3D joint，然后计算的loss和val的hand mpjpe都减去hand root joint的位置
      - 所以说把现有的whole body 3D joint拆分开， 第一部分就是所有的smplx body joint(0-24), 第二left hand local joint(25-39)(要减去left_wrist(20) joint位置), 第三right hand local joint(40-54)(要减去right_wrist(21) joint位置)
        - 然后分别保存为smplx body joint, left hand local joint, right hand local joint
        - 保留已有的mo2cap2 3D joint不变(为了与baseline对比)
    - 然后之前说的cross-view的positional embedding考虑加上
      - 最好体现出两个view的区别，task token就不加了（因为本身是可学习的）
    - check grad_norm的意义
  - IKNet
    - 首先目前的body pose的准确性其实还是不错的了，不过不妨试试IKNet,这可以允许我们用更多数据
    - hand 部分
      - 首先要加上一个preprocess过程，来detect hand bbox。
      - 这时候hand部分就可以改成还原为pca参数

## 10.29
- code
  - 再对比一下和SMPLer-X的loss，看看有没有什么方法来减少过拟合程度
  - hand部分我们确认还是要单独裁剪后单独处理，直接过vit分辨率太低了
    - 再参考smpler-X的做法
    - 可能IKnet还是更好的，而且可以单独训练
      - 因此实际上我们可以通过自己训练或者in-the-wild来获得更丰富的纯手数据，这样数据量会大幅度增加而且disk space也不会太大
  - 再对照一下smpler-X， ego-mesh, 以及其他mesh base工作的代码吧
    - 主要是对token到head得到smplx params以及之后参数的处理
  - hand部分，改成pca
  - 可能需要用smpler-X的checkpoint来初始化3rd view的vit backbone,然后与它们做一个对比
- render&data
  - 在scale到更大的数据集之前，还是要检查一下fisheye的数学模型和我们从全景图像生成fisheye图像的model可以多大程度的对应，以及和我们有的这个相机
    - 如果空间足够的话，我们就保留下所有的全景图像数据，以便后面来继续调整fisheye的transformation
  - sequence数量和fps
    - 可以再去follow一下bedlam2的animation数量。fps需要权衡一下
  - render高效率
    - 由于传输的速度可能和render差不多快，所以我希望边render边传输
      - 3rd view的部分比较简单，如果之后还需要render的话我们就写个脚本检查以及render的文件夹然后传输就可以了
    - ego view
      - 因为ego view需要先渲染6个方向的图像，然后一个脚本生成全景图像，再一个脚本生成fisheye。
      - ue内部的render过程我们手动实现，所以在file层面就是可以看到一些seq_id_viewname的文件夹不断的出现
        - 因此我的计划是写一个脚本，不断监控一个seq_id的6个view文件夹是否都已经render完成
        - 如果完成了就立刻进行全景图像的生成（确认ok后就删除6个view的原图像，节省空间），然后用全景图像进行fisheye图像的生成
        - 之后立刻把fisheye图像传输到server上（现在那个to_fisheye的脚本生成的结果应该是一个文件夹内有所有的生成的fisheye image，没有子文件夹结构，所以具体以什么方式打包和传输再具体讨论），然后删去本地中已经传输的fisheye图像，节省空间。
          - 而且传输的过程可以用多线程来进行（如果这样速度更快）
          - 再次强调全景图像不需要传输也不删除，因为它相当于原始数据
      - 这样就可以大幅度减少等待时间
## 10.27-28
- 重新生成baseline数据集
  - 重新运行baseline训练
- dual view check
  - check 代码
    - 首先我们觉得在cross-view neck前应该给各个视角的tokens（除了task tokens外）加上一个view positional encoding, 以便让transformer更好地区分不同视角的tokens
    - rerun with body task token num=1
  - check how smpler-X 处理hand
    - Frank says the hand we can use PCA space
    - Iknet, HybriIK+, 都是对hand进行单独处理
  - global ori也不应该全为0，只需要xy平面为0即可，否则会导致弯腰等动作还原的不合理
  - 检查dual view的params only 结果
  - 检查dual view的3D joint loss 流程是不是合理
## 10.25
- code
  - [x] *重要* 修改一下preprocess dual view的脚本，保证它的global ori都是被设置为0后再计算FK
    - 
  - [x] *重要* 修改一下preprocess ego的脚本，保证它的global ori都是被设置为0后再计算FK的，同时重新检查其朝向与fisheye的那个重投影角度的一致性，从而计算正确的gt
  - 修改完之后，重新生成baseline的bedlam ego pkl，并且保持分割一致
  - 重新跑一下baseline的训练
    - 观察一下结果，看看mpjpe确实比较低了，但也还是overfitting
- 实验
  - [x] 发现之前的global ori没有被设置为0，因此FK得到的3D joint pos有问题，已经解决
  - 目前的结果是
    - 并不是FK之类的问题，就是现在这个整套代码会很可能导致collapse，即对于任何输入task tokens都为0
## 10.24
- 合理化一下server disk space
  - 合并一下image里baseline和dual view的重复的部分
    - 只需要把ego view的删了 改一下preprocess脚本就可以了
  - [x] 检查为什么现在一个dual view的checkpoint 要2GB, 一个baseline的也要1.3GB, 而vitpose的初始化只有350MB？
    - 因为是不是保存了optimizer的状态，所以大概打了3-4倍
    - 这个可以之后通过选择性保存optimizer状态来减少checkpoint的大小
  - [x] 更改save checkpoint的机制，要求每个epoch都更新那个最新的checkpoint，并只在隔一定epoch数时保存一个历史checkpoint
- code
  - 首先FK可能受到smplx中的性别影响，因此我们应该在shape参数中加入性别参数输出
  - 下一步
    - 考虑把手的部分仿照smpler-X来单独处理,而不是只用task token
- 实验
  - 我已经有了baseline的结果
    - 显然是过拟合了
      - 在loss上有个明显的拐点，loss下降比较缓慢，而eval的mpjpe反而缓慢上升
      - 由于我们的split是按sequence split的，因此这表示了过拟合
      - 显然500个sequence完全不能覆盖住所有的姿态变化
  - dual view进行三个训练
    - loss只使用smplx params
    - loss只是用smplx params的body pose和shape部分以及mo2cap2的3D joint pos,即只训练和全身相关的
    - loss使用smplx params的body pose+hand pose+shape部分以及smplx wholebody的3D joint pos，全部训练
  - 主要就是看结果，看看问题在哪
- render
  - 计划一下数据量，先查看一下我们先在已经加载了uasset的包括多少sequence数量，然后尽量让它们全部被渲染
    - 并且

## 10.21-23
- fisheye model
  - 我们要检查它们提供的fisheye的math model和我们从全景图像生成fisheye图像的model是不是一致的，最好可以做到一致，方便我们进行2D loss的计算
- data
  - baseline和dual view的data生成方法是共用的，只是dual view中保证third view是和ego view同一时间戳的，以及保证我们生成的bbox是合理的
  - [x] smplx params与双视角照片
    - 目前我只是印象里检查了双视角照片是相互对应的，再double check
    - smplx params的时间戳和双视角照片的很可能不是对应的
      - 一个是render的时候有一些前后1帧的截断，要再确认是什么情况
      - 另一个就是下面的目前的可视化结果，看起来它们的确是同一个sequence的，但具体是不是对应的时间戳还需要确认(也可能是可视化脚本的问题) 
    - 结果： 目前看起来是足够对应的，最多就是一两帧的区别无法分辨，更严谨的我们要在ue里放大检查sequence被blender里的可视化对齐，但目前这点误差完全可以接受
    - **✅ 可以确定smplx params和双视角照片是对应的 (验证完成 2025-10-22)**
      - 随机抽取2个序列(seq_000327, seq_000057)各5帧
      - 对比Blender中NPZ姿态与双视角图像完全一致
      - 验证文件: verification_samples/
  - [x] baseline 
    - 我们用smplx params生成的3D joints至少在可视化脚本：scripts/dataset_preprocess/test_joint_mapping.py中看有一些问题
    - [x] smplx参数到smplx 3D joints的转换，目前看起来有问题 
      - 得到的3D joints位置大致对，但仔细看有反关节
        - 根据代码里fk得到的127个关节，而name里则有140多个，mapping可能还是不对
        - 还是要再检查FK
        - **✅ 确定了是FK的代码在读的时候错误的读了global ori (验证完成 2025-10-22)**
      - x,y,z轴的方向，何为上方
        - 这个是因为smplx参数导入blender后人就是倒的，Y轴朝上
        - smplx的FK自动给出的也是Y轴朝上
      - root joint的位置--在baseline中要应该是要把neck作为原点，具体的身体朝向计算方式应该与后面的3D heatmap的计算方式一致
      - 这个可视化看不全，看不到脚
    - 从smplx 3D joints 到 mo2cap2 3D joints的mapping
      - 目前基本是对的
      - 只有左脚的反过来的
    - **✅ 可以确定现在给出的3D joint pos都是正确的**
  - [x] dual view
    - 在解决了baseline后我们就可以用完全一样的方法来处理dual view的数据，给出里面的3D joint gt
      - 可以考虑3D joint loss使用更多的joint，但暂时无所谓
    - head
      - 在从smplx得到3D joint的时候，只要保证和preprocess是完全一致，就可以了
      - 之前的batch问题可以看看smpler-X以及ego smplx那个是怎么处理的
    - **✅ 可以确定现在给出的3D joint pos都是正确的**
    - 由于这里我们主要关注的是3D joint pos用于loss计算，因此不需要考虑数据的原点等，只要在code里保持和preprocess一致就可以了
  - [x] 最好让dual view和baseline的测试集等是对齐的
    - 我们应该dual view的bbox会帮助扔掉一些数据，目前还是专注人仍出现在3rd view的情况
      - 这个暂时觉得没有去掉，后面再说
    - **✅ 两个split script保证其是对齐的**
      - 而且目前是按sequence split的,这样更有意义
  - [ ] dual view这边还要再重新处理一下 *TODO*
    - 我希望我们生成的pkl里不止包含mo2cap2的15个joint 3D pos，而也包含smplx FK直接给出的所有身体+手的3D joint pos，也就是前55个
    - 这样允许我们做两种实验，一种只关注以mo2cap2可以表示的body pos,另一种就是关注全身（身体+手）的相关smplx参数以及3D joint pos
    - 完成后进行一下可视化验证
      - 还是有一点问题，首先为什么有的smplx得到的是
- code
  - [x] baseline的head 里的reprojection 去确认一下数学形式
    - 需要再看的是baseline的heatmap中涉及到的投影，比较适合的数据形式是什么（比如是否应该以neck为原点）
      - 以neck为原点会很容易导致报错，因为其数值太小在投影上容易爆，因此我们也是遵从物理事实，大致的设置了一个合理的pov的root位置
    - 再次确认一些mpjpe loss的计算形式
      - 应该没问题
  - dual view需要完整的再确认一边整个的流程
    - bbox功能添加上, 重新确认pipeline阶段的正确处理
      - pov的原始分辨率是1024*1024，直接resize到256*256
      - 3rd的原始分辨率是1280*720，根据bbox 截取后得到的应该比例就是3:4（目前还没有这个功能需要添加）,然后resize到256*192 （我不太确定横竖的像素数量顺序，总之应该就是resize为一个竖版的图像给到其对应的3rd view vit)
    - 删除pipeline中目前的任何2D投影计算
    - backbone
      - 3rd vit部分：task tokens
        - 检查3rd view的vit前的task tokens的添加是不是正确的, 是不是符合我们的分各个部位不同task的预期，以及是不是可学习的
        - 目前我们的实现就是简单的给出三类，剩下的之后再说
          - body pose tokens用于之后经过body pose head输出smplx中有关body pose参数的参数,18个
          - hand pose tokens分别过两个hand pose head输出两个手的hand pose参数，2个
          - shape token用于shape head输出shape参数，1个
      - 再次确认两个vit backbone的得到的token dimension是一致的
    - neck
      - 确认一下参数量是不是合适（考虑对比一下经过vit和经过这个cross-view neck的时间）,以及attention的形式是不是正确的，应该是一个全体的self-attention
    - head&loss 
      - 首先检查head有哪些，是不是和tasks tokens的类别是对应的
      - 然后我们需要分别为每个head确定其输出的smplx参数类别和对应的维数
        - 一个body pose head: 输出body pose参数
        - 两个hand pose head: 分别输出左右手的hand pose参数
        - shape head: 输出shape参数，这个直接和data里的'betas': betas,对应计算loss就可以了
        - 维数对应原smplx的poses部分参数中的idx,详见preprocess中的方法
          - [3:66]      body_pose (21个关节 × 3 = 63维)
          - [66:111]    left_hand_pose (15个关节 × 3 = 45维)
          - [111:156]   right_hand_pose (15个关节 × 3 = 45维)
      - 检查head后从smplx regression得到的3D joint pos的方式是不是和preprocess里一致


## 10.20 code building
- baseline
  - 之后确定fisheye camera的参数（参考原论文的参数设置形式），具体来对齐我们的render和我们的camera
  - pipeline
    - 暂时在训baseline的时候，先不crop circle(因为我们的鱼眼图像已经是正方形)
    - 而且在loss里不使用任何2D loss, 因为不确定我们的鱼眼的数学模型, 这里generate 2D的结果可能不准确
  - ViT backbone
    - 初始化使用ViT发布模型的权重（与egowholebody一致），路径是pretrained_models/vitpose_base_coco_aic_mpii.pth
    - undistorted部分保持与原代码一致
  - key&loss
    - 只使用3D joint loss，不用人任何2D loss
    - key也是Heatmap3DNet，应该是只输出3D joint位置，与源代码保持一致
- dual view
  - 对于ego view image 
    - pipeline
      - 基本保持和我们的baseline完全一致, 不进行crop circle
    - ego的fisheye vit backbone
      - 同样初始化使用ViT发布模型的权重，路径同上pretrained_models/vitpose_base_coco_aic_mpii.pth
      - undistorted部分保持与原代码一致
      - 得到fisheye tokens
  - 对于third view 
    - pipeline
      - 显然因为这个就是正常的相机照片, 所以不需要crop circle（TODO:检查）
      - resize:由于通常人物在第三视角图像中占比较小, 而且后面我们回resize到256*256或 256*192进vit，人体太过模糊
        - 因此正常情况我们需要mmdectect，参考来自smpler-X的文档
        - 可以先忽略这部分，先保证我们的pipeline跑通
        - 目前我们的做法就是先让其被resize为256*192就可以
      - 其他to-tensor, normalize等保持一致,也便于后面concat tokens
    - 3rd vit backbone
      - 添加可学习的task tokens，参考文档的内容，并且我们这次也是添加很多个tokens,分别用于不同的部分（TODO:检查实现的是不是对的）
        - 注意我们想要做包含不同预测参数的实验（比如只包括身体，包括身体和shape和手），因此task tokens包含哪些tokens是应该可以在config中设置的（对应的后面提到的head输出部分也要对应）
        - 比如文档中所说shape token就用一个token表示，body pose token用18个token表示，手和脸也分别用对应数量的token表示，详见文档
      - 这里我们使用标准的vit backbone，不进行任何undistort处理，并且同样使用预训练权重初始化pretrained_models/vitpose_base_coco_aic_mpii.pth。并且明确这里的参数和ego view的vit backbone是完全独立的
      - 得到的tokens应该包含了task token和image tokens
    - 注意一定要保证两者产生的token的dimension是一致的 （TODO:检查）
  - dual view fusion
    - 把ego view的tokens和third view的tokens（包括task token）进行concat
    - 然后送入transformer进行融合，参数量我就先设定如下： 4-6 层编码器，特征维度 d=256-384（匹配 ViT-Base 输出），注意力头 8 个，融合方式（把所有的两个image的tokens和task tokens放在一起的transformer encoder）。参数量控制在 500-1500 万（ViT-Base 的 2-5%）
    - TODO, 检查我们的实现是不是对的，是不是符合目的
  - output
    - 总的目的是输出smplx参数
      - 如前所述，我们希望可以做不同版本的输出，因此我们要根据task token的不同，给出不同的head来输出不同的smplx参数（可以理解为每个task tokens对应一个head）
    - 但今天可以训两个版本
      - 一个是只包括body pose task tokens(18个)以及一个body pose head输出smplx参数中有关body pose 部分的参数（即不含手和脸的参数），同时计算3D joint pose（只有body pose的smplx参数应该足够计算3D joint pose了）与baseline进行对比
      - 另一个是加上hand tokens（2个） 和shape token（1个），然后有三个head分别输出body pose参数，hand pose参数，shape参数，然后计算3D joint pose与baseline进行对比
  - Loss （TODO:检查具体实现是不是对的）
    - 暂时不使用2D loss, 只用smplx pose param loss，以及用这个pose计算的3D joint loss（3D joint的计算方式和我们预处理时用的方式一致，从而与pkl文件中的3D joint对齐）
    - evaluation
      - 主要看3D joint的MPJPE(即保持与baseline一致，与baseline进行对比）
    - 