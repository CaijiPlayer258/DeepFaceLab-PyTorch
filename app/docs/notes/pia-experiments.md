# PIA 实验记录（SimSwap 结构 / 模板匹配器）

日期：2026-12-17　分支：本地 master（pia-exp），**未推**；生产 1217 只含 HRFFA + 空批次修复。

## 目标
把 PIA 换成 SimSwap 的 Generator_Adain_Upsample（无 mask 输出），
用 **haixiu7** 当 src 训练出一个能用的模型。设计里可训的不是生成器而是一组
"身份" 参数：先 id 向量，后 dst 条件化映射。

## 做了什么（按顺序）
1. **网络**：`SimSwapGenerator`（键名和官方 simswap_256.pth 一致，可直接 load_state_dict）。
   首次运行从 `weights/simswap_256.pth` 灌预训练权重（`_try_load_simswap_pretrained`）。
2. **数据管线对齐 SimSwap**：官方 data_loader 只有 ToTensor → PIA 关掉 rotation/scale/平移/flip/warp/ct。
3. **预训练 = SimSwap 配方**（`options.pretrain`）：
   - 同身份配对：`app/tools/pia_identities.py` 用 ArcFace embedding 给 pretrain_pak(20872 张)
     建 top-16 余弦≥0.6 近邻表 → `workspace/pretrain_pak_nn.npz`（93.5% 有近邻）
   - 判别器 = `ProjectedDiscriminator`（pg_modules 原样搬，timm tf_efficientnet_lite0 冻结
     特征 + 随机投射 + 4 尺度，权重本地 `weights/tf_efficientnet_lite0.in1k.pytorch_model.bin`；
     timm 1.0.27 的 EfficientNet 只有 7 block 没有 act1 → `_make_efficientnet` 按分辨率重映射）
   - 损失照 train.py：hinge GAN + feat['3'] L1×10 + ID(1−cos)×20 + Rec L1×10（偶数步）
   - Adam lr 2e-4 β1=0.5；每 step 1 次 G + 1 次 D；奇数步打乱 batch 内 latent
   - 跑到 iter 29279 停 → 备份 `workspace/model/pia_haixiu_PIA_pretrain_bak`
4. **正式训练**（`pia_train_generator=False`，生成器冻结）：
   - id 向量：`IDVector`（`id_src`/`id_dst`），`F.normalize` 输出单位向量
   - **IDAdapter**（dst 条件化，后废弃）：latent = normalize(id_src + MLP(ArcFace(dst)))
   - **IDMatcher**（现在用）：haixiu7 全部 8866 张 ArcFace → k-means 64 个模板
     （`workspace/haixiu7_templates.npz`）；e_dst → Linear(512→64) → softmax → 模板加权 → 归一化
     = latent。模板是 buffer（固定），只训 score 线性头
   - 损失：swap ID 1−cos(ArcFace(swap), 选中模板) ×10；**SS 也走 matcher**，再加
     1−cos(ArcFace(SS), ArcFace(src)) ×10（src 也要跟自己匹配得上）
   - Adam lr 1e-3；数据 src=haixiu7, dst=data_dst/aligned(40646)

## 踩过的坑（结论）
- **生成器可训 + swap 只有身份损失 → 换脸塌成固定一张脸**（ArcFace 两两余弦 0.983，L1 0.09
  vs dst 0.33）。PIA 原意就是冻结生成器，别动。
- **ID 损失作用在三条支路会互相打架**（src-src/dst-dst 把 id 向量往"重建最优"拉）→ 只对 swap。
- **lr 热改成不生效**：`/config` 返回 hot_applied=true 但日志还是旧 lr——`src_dst_opt.pth`
  里的 `lr_cur` 加载时把新 lr 盖回去了；删掉优化器状态才生效（现在要停→改→启）。
- **IDVector 范数会被拉到 7.2**（靠范数换 ArcFace 相似度）→ AdaIN style 放大 → 画面过饱和。
  修：forward 里 F.normalize（SimSwap latent 本来就是单位向量）。修后颜色正常。
- **模板被做成 Parameter + 目标是 lat.detach() 自指 → 训练塌**（idcos 0.15）。模板固定 buffer、
  重置 score 头恢复。
- 正式训练 loss 当时是 1-cos×10 → 日志两个数 `src_loss` 就是 src 身份项，`dst_loss` 是 swap。
- 空批次崩（`生成器返回空数据`）：SampleGeneratorV2 的 `_aug_fut.result()` 异常被
  `except: prev=None` 吞 → 返回 None；修成打日志+同步重算+重试（已进 1217）。
- 频繁重启会攒 orphan sample-loader 进程（50+ 个、内存 0.3~0.5GB）→ 训练卡在加载或进程死。
  清理办法：按 parent_pid 死掉就杀 spawn_main 子进程。

## 有效果的数字（4 张 dst：fs[100], fs[12000], fs[24000], fs[36000]）
- 未训练/均值 latent：swap cos to 源均值 0.36~0.69
- matcher + SS src 损失后：**cos(swap, haixiu7 均值) 0.63/0.61/0.41/0.58**
- **加入「SS 也走 matcher + src 身份损失」之后身份替换肉眼可见变好**（用户观察）：src 支路有了直接约束（重建身份要匹配自己），matcher 泛化到 dst 更顺；iter 147525 测得 swap cos 源均值 0.62/0.59/0.40/0.60、对 dst 0.45/0.64/0.62/0.42。此前只有 swap 一条损失时 matcher 效果弱（0.48/0.42/0.29/0.55）。
- cos(swap, 选中模板) 0.80/0.74/0.37/0.72
- dst 选到模板 [17,10,2,17]，权重 0.33/0.73/0.996/0.53
- Laplacian 方差：dst 257/468/925/1040 → swap 110/445/600/947（软 30~60%）

## 没解决的
- **质感**：224 生成器的细节上限 + AdaIN 会带 src 风格 → 脸"像纸一样平/皱"。
  试过 dst 高频回贴 / unsharp（`_x7.jpg`）略好、治不了根；真正要改得继续预训练生成器或 512 版网（官方 512 权重结构对不上）。
- **遮罩 src 模板实验**：用 xseg 遮罩过 haixiu7 重算模板（`haixiu7_templates_masked.npz`，
  与旧模板均值 cos 0.70）→ A/B 对比几乎一样，**反而额头变暗** → 已改回未遮罩
  （备份 `haixiu7_templates_unmasked_bak.npz`，masked 文件还留着备查）。当前训练用的是未遮罩版。
- **遮罩版 Rec 预训练实验**（2026-12-17）：给 pretrain 的 Rec 项加 xseg 遮罩（只在脸区算 L1），
  备份 formal 状态到 `pia_haixiu_PIA_formal_bak`，pretrain=True、lr 2e-4 跑了 ~28k 步（iter 148398→178430）。
  A/B（同 matcher、同 dst）：锐度 110.3/489.5/585.9/912.9 → 111.4/520.2/609.7/988.2（+3~8%）；
  身份匹配 0.700/0.750/0.385/0.711 → 0.663/0.722/0.348/0.687（略降）；额头那块影子没变。
  预训练预览是重建图，肉眼看不出差别。**结论：不解决伪影，已改回正式状态继续训练**。
- 模板选得很集中（3/4 选同一个）——还没加多样性正则。
- 正式训练/匹配器在 142k~145k 附近重启过几次，score 头与优化器状态重置过，迭代数不连续。

## 文件
- 模型：`workspace/model/pia_haixiu_PIA_*（generator/id_src/id_dst/id_mlp/id_matcher/netD/data.dat）
- 模板：`workspace/haixiu7_templates.npz`（当前 = 未遮罩）、`..._masked.npz`、`..._unmasked_bak.npz`
- 预训练备份：`workspace/model/pia_haixiu_PIA_pretrain_bak`
- 近邻表：`workspace/pretrain_pak_nn.npz`；haixiu7 embeddings：`workspace/haixiu7_embs.npy`
- 实验拼图（根目录，未提交）：`_x3.jpg` `_x5.jpg` `_x7.jpg` `_y3.jpg` `_y4.jpg` …

## 相关提交（本地未推）
9779655(HRFFA) 之后：68f3831 → … → 708b846 → 0ec9006（SS 走 matcher + src 损失）。
生产 1217 分支：release-1217 → 8b0feda（version.txt=4.1-1217-b0），已推 origin/master。
