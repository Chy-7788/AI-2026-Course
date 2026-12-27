# 071 方法与配置

A提供表情与头姿，内部固定B01提供新外观。已有LivePortrait制造X′，其冻结动作和stitching组件形成E。最终条件c为21点驱动坐标减B源坐标的63维向量，按固定TRAIN66统计标准化。教师生成时还使用外观形变与RGB解码，学生推理不运行这条教师图像渲染链。

G0为CLFA所用SD2 inpainting。G内四个Linear(63,2C)把c映射成FiLM缩放和偏移，h′=(1+γ)h+β。LoRA rank4/alpha4以低秩矩阵增量适配注意力Q/K/V/out。只更新8个FiLM和256个LoRA张量，共1,280,512参数。E、UNet原权重、VAE与文本参数冻结。

教师latent加已知噪声，标准epsilon监督：

L071 = MSEw(epsG, noise) + 0.1 MSEw(epsG, stopgrad(epsG0_same_state)) + 0.01 RFiLM

RFiLM = (1/4) Σs [mean(gammas(c)^2)+mean(betas(c)^2)]

自身教师嘴眼粗区域相对权重4、其余1，再按全图均值归一化。远眼按原冻结记录排除额外强调。FiLM正则惩罚当前条件输出的系数，不是参数矩阵weight decay。最终没有LPIPS、可微动作／身份／FaceQnet反传项。

8组×128曝光=1024次AdamW，batch1/accum1/FP32，FiLMlr1e-3、LoRAlr1e-4，betas(0.9,0.999)、eps1e-8、weight_decay0、clip1。原始详细recipe和1024日程随configs及原plan提供。

067→071同数据、初始化和噪声顺序，只加FiLM正则，从G0重新训练。选择依据是减少严重折叠，同时维持动作收益。开发VAL4头姿约10.5638°→10.5562°，不能声称全面上涨。正式2000测试相对G0头姿、嘴、表情余弦改善，眼部与表情MSE退化。见FORMAL_METRICS.md。

评估以MediaPipe表情与嘴眼几何、DECA头姿为动作代理，ArcFace/FaceNet作身份代理，LPIPS作教师感知距离，FaceQnet作识别适用性代理。自然度还需真实结构观察。071未证明完全身份无关条件或泛化隐私保证。
