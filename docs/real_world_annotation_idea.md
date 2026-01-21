- real world annotation idea
=========================

- 最简单的方法
  - 基于已有的结果和2D annotation进行优化
    - 跟https://arxiv.org/pdf/1909.1282和jianwang的那篇一样，主要就是基于一个比较好的初始的3D pose, 然后基于sparse 2D keypoint的误差进行优化
    - 主要就是了解一下如何控制优化的步长，从而保证从初始pose出发不会跑偏，结果稳定  
    - 就是少量步骤的优化
      - 包括2D keypoint的loss, 包括一些限制关节角度的loss, 还有一些什么guassian的先验loss，还可以有temporal的smooth loss
  - dense 2d supervise
    - https://arxiv.org/pdf/2411.08128和SAM 3D训练了一些先验的dense model可以predict dense 2d keypoint, 然后用它们来进行优化的监督，显然是比那种手动标记的比较稀疏的keypoint要好
    - https://arxiv.org/pdf/2411.08128比较有意思的一点就是，它们的这个dense 2d keypoint detector就是直接是在BEDLAM上训练的（当然它们有simulated cloth），然后就直接用在real world的image上了，效果很好
    - 也许就是说高质量的synthetic data至少在2D层面上是很有意义的：但我不知道这是否会有效果，如果没办法，那单独训练一个dense/sparse 2d keypoint在fisheye view上也是一个选择
      - 实际上我们可以只标注手臂上的一些，从而训练一个fisheye的2d keypoint detector，因为我们主要期望fisheye提供手臂的细节
  - 但不妨说我们假设没有一个很好的2D的fisheye的model（假如），我们就像试试能不能直接用mesh的silhouette-based optimization来做
    - 主要是基于silhouette的某种面积相关的误差（而不是点的）来进行优化（https://arxiv.org/pdf/1904.01786，https://arxiv.org/pdf/2509.23888）
    - IoU-based loss, 把smplx的mesh用differentiable renderer渲染到2D图像（这是一个2D像素上的概率图），可以和mask给出的2D mask进行比较
     - 我们可能要看看SAM的效果，看能给出什么程度的mask，比如能否给出单个手臂的mask
   - 实现上：
     - import soft_renderer as sr