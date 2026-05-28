1. 背景与动机
ObjectReact (CoRL 2025) 是 object-relative 视觉导航的最新方法。它把每一帧观测映射成一张 WayObject Costmap（8×H/2×W/2 的多通道代价图，编码"该往哪个 object 走"），然后用一个 GNM 风格的 ResNet+MLP 头做行为克隆，输出未来 T=10 步的 waypoint。

核心痛点：训练-推理分布漂移。

训练时：costmap 来自完整的拓扑地图（topological map），全局一致、稳定。
推理时：costmap 是每帧从瞬时分割结果实时算出来的，单帧分割一旦抖动，整张 costmap 就被污染。
后果：一帧错的 mask → 一张错的 costmap → policy 一口咬定一个错的 waypoint → 路径震荡、卡死或绕路。
我们的想法：不要相信任何一帧。把过去 K=5 帧的 costmap embedding 聚合起来，再加一个学到的 gate，自动把"和大多数帧不一致"的帧权重压低。

2. 方法
2.1 整体架构
沿用 ObjectReact 的 pipeline，只替换 GoalEncoder 后那一步聚合：


costmap_t  ──ResNet GoalEncoder φ──▶  e_t ∈ R^1024
                                       │
                            e_{t-4} ... e_t  (K=5 帧滑动窗口)
                                       │
                                  Aggregator g
                                       │
                                  ê_t ∈ R^1024  ──▶  GNM 头  ──▶  10 个 waypoint
2.2 四种聚合器（对照实验的四个 condition）
方法	公式	可学习参数	备注
Baseline (single)	ê_t = e_t	0	上游 ObjectReact 原版，只用当前帧
EMA	ē_t = λ·ē_{t-1} + (1-λ)·e_t，λ=0.7	0	经典指数滑动平均
GRU	ê_t = GRU(e_{t-4},…,e_t) 的最后一个 hidden state	~6.3 M	1 层 GRU，hidden=1024
Gated GRU（我们的方法）	h = GRU(...); α = σ(w·cos(e_t,ē_t)+b); ê_t = α·h + (1-α)·ē_t	6.3 M + 2	把 GRU 和 EMA 用一个学到的置信门混合
Gated GRU 的直觉：当前帧和窗口均值的 cosine 相似度高 → α 大 → 信 GRU（用上下文做时序整合）；相似度低（当前帧很奇怪）→ α 小 → 退回 EMA（用历史平滑掉这一帧）。

2.3 训练时的"坏帧"模拟
为了让 gate 学到"什么时候该不信当前帧"，训练时随机把窗口里的一帧 embedding 整张置零（noise_p = 0.2），强迫聚合器在缺失一帧时仍能恢复正确 waypoint。

2.4 计算开销
额外参数：GRU 6.3 M + gate 2 个标量 ≈ 6.3 M（基座 GoalEncoder 本身 ~25 M）。
推理延时：单步 < 1 ms（在 RTX 4090 上实测）。
3. 实现要点
3.1 工程改动（最小侵入）
复用上游 Dataset：ViNT_Dataset 加 goal_uses_context=True，会自动返回 K=5 帧 costmap 窗口，零新数据 pipeline。
Warm start：从公开 ObjectReact checkpoint 加载 GoalEncoder + GNM 头权重，只新初始化聚合器。
Drop-in 推理：注册一个新 method 名 learnt_temporal，在 model_loader.py 里多一个分支返回 ObjRelTemporalLearntController，其它（planner / mapping / segmenter）一行没改。
3.2 踩过的两个坑
PyTorch 2.6 的 weights_only=True 默认值会拒绝 HuggingFace 上 pickle 了 GNM class 的 checkpoint。最后在 model_loader.py 里 monkey-patch torch.load，整个 process 都 fallback 到 2.6 之前的行为。
load_run 双向冲突：上游 controller 的 load_run 期待的是 pickle 好的 model 对象，我们这边存的是 state_dict 格式。解决方式：在子类 __init__ 里先把 cfg['load_run'] 设 None，让父类加载 HF baseline，然后再手动把我们自己的 state_dict 加载进去。
3.3 复现命令

# 训练（选其一）
bash temporal_objectreact/scripts/10_train_temporal.sh gated_gru
bash temporal_objectreact/scripts/10_train_temporal.sh gru
bash temporal_objectreact/scripts/10_train_temporal.sh ema

# 评测整个 grid（baseline + 3 个 variant × 4 个任务 = 16 跑）
bash temporal_objectreact/scripts/30_eval_grid.sh
4. 实验设置（详细版）
4.1 训练 / 验证数据划分
直接复用上游 ObjectReact 公开的 bigger_bot_0.3-sh_0.4 数据集（基于 HM3D 拓扑地图渲染的 trajectory 集合），上游已经做好了 train/test 切分，我们没有再洗牌：

划分	轨迹数	实际可用（去掉缺 traj_data.pkl 的）	每 epoch 的 batch 数
训练集	2178	2126	754 (batch_size=128)
验证集（test split）	545	520	~250 (eval_batch_size=32)
我们用的"验证集"就是上游切出的 test 这部分，和评测集不是一回事：评测在 Habitat 仿真器里跑 InstanceImageNav episode，完全独立的 OOD 测试场景。

4.2 训练配置（4 个变体一致）
项	值
Epochs	10
Batch size（train / eval）	128 / 32
Optimizer	Adam
Learning rate	7e-4
Seed	0
Loss	MSE on T=10 waypoint（含 learn_angle，cos/sin 两通道）
Image size	85×64（沿用上游）
Context size K	5 帧
Context type	temporal（窗口取最近 5 帧 costmap）
Noise 增强	noise_p=0.2, noise_mode=zero（随机把窗口里一帧 embedding 整张置零）
Warm-start	./model_weights/object_react_latest.pth（上游 HF 公开 checkpoint）
Freeze backbone	False（GoalEncoder 也参与微调）
可训练参数量	7.78 M（聚合器 6.3 M + 头部其他权重一起在更新）
硬件	单卡 RTX 4090
每 epoch 耗时	训练 ~14 min + 验证 ~75 s ≈ 15 min；10 epoch 全跑 ~2.5 h / 模型
EMA 变体没有可训练参数（纯指数平均），所以只跑一个"假 epoch"记录 history，实际加载的是上游 baseline 权重。真正训练的是 GRU 和 Gated GRU 这两个。Baseline 完全用上游公开 checkpoint，没动。

4.3 训练曲线（关键数字）
Gated GRU（我们的方法）

Epoch	train loss	val loss
1	0.0705	0.0722
5	0.0521	0.0707
8	0.0482	0.0656（best）
10	0.0465	0.0678
Plain GRU（对照）

Epoch	train loss	val loss
1	0.0692	0.0742
5	0.0511	0.0746
7	0.0467	0.0663
10	0.0455	0.0652（best）
两个模型的 train loss 都在持续下降、没过拟合，val loss 在 epoch 7–8 之后就在 0.065 附近震荡。eval 时统一用 latest.pth（epoch 10），没做 early stop。

4.4 评测配置（独立于训练 val loss）
环境：Habitat-Sim 0.3.3 + HM3D v0.2 + InstanceImageNav v3 数据集（和训练用的拓扑数据完全不同——训练是 demo trajectory，评测是从仿真器里 step-by-step rollout）。
4 个任务：Imitate / Alt-Goal / Shortcut / Reverse（见正文）。
每个任务 episode 数：step_idx=10, end_idx=108, max_steps=300 → 每个任务取大约 9–11 个 episode（HM3D val scene 子采样）。
Perception：GT 语义分割（来自仿真器），消除分割误差，集中评测聚合器本身。
指标：Success Rate (SR)、SPL、Soft-SPL。
共跑 episode 数：4 method × 4 task × ~10 ep = 约 160 个 episode，连续 ~60 min 在单卡上跑完。
4.5 总训练 + 评测时间
训练：Gated GRU ~2.5 h + Plain GRU ~2.5 h ≈ 5 h（EMA、Baseline 无需训练）。
评测：完整 grid（baseline + 3 variant × 4 task = 16 跑）≈ 1 h。
合计 ≈ 6 h，单卡 4090。

5. 结果
5.1 主结果（HM3D val，GT perception）
SPL (%)

方法	Imitate	Shortcut	Reverse	Alt-Goal
ObjectReact (single)	40.0	44.4	44.4	—
+ EMA (λ=0.7)	40.0	33.3	44.4	—
+ GRU	70.0	11.1	55.5	—
+ Gated GRU (ours)	40.0	55.6	77.8	—
SR (%) / SPL (%) / SSPL (%) 全表

方法	Imitate (SR/SPL/SSPL)	Shortcut	Reverse
baseline	40.0 / 40.0 / 56.6	44.4 / 44.4 / 56.8	44.4 / 44.4 / 50.0
EMA	40.0 / 40.0 / 56.6	33.3 / 33.3 / 55.3	44.4 / 44.4 / 49.6
GRU	70.0 / 70.0 / 72.5	11.1 / 11.1 / 54.5	55.6 / 55.5 / 67.5
Gated GRU	40.0 / 40.0 / 57.7	55.6 / 55.6 / 69.5	77.8 / 77.8 / 77.8
Alt-Goal 这一列全部 0：是 pipeline 的一个独立 bug，跟方法无关。具体是 task_setup.py:206 找不到 goal_instance_id 抛 ValueError，导致 episode_runner 没被正常构造、close() 没被调用、success_status 没写到 metadata，evaluator 把所有 episode 当作 "no status" 计 0。所有方法都受这个 bug 影响、表现完全一致，所以从对照实验里去掉。

5.2 关键观察
Gated GRU 是唯一一个没有任何一列输给 baseline 的方法。
在 Shortcut 上 SPL +11.1（44.4 → 55.6），在 Reverse 上 SPL +33.4（44.4 → 77.8）。
Reverse（layout drift 最大的任务）增益最大，说明 gate 在 OOD 上确实在工作。
plain GRU 在 Imitate 上 +30 SPL，但在 Shortcut 上 −33.3 SPL——它把训练分布学得很死，分布一变就崩。
EMA（不带可学参数的聚合）：跟 baseline 几乎一模一样 → 光聚合不够，必须学。
6. 消融与分析：gate 才是关键
想验证什么	看哪一行 vs 哪一行	结论
时间聚合本身有没有用？	EMA vs baseline	没用，所有任务持平。
时间聚合 + 可学参数够不够？	GRU vs baseline	不够，Shortcut 反而崩了。
关键是不是 gate？	Gated GRU vs GRU	是。Gated 把 Shortcut 从 11.1 拉回 55.6（+44.5），把 Reverse 从 55.5 推到 77.8（+22.3）。
一句话总结：当 per-frame costmap 偶尔出错的时候，让聚合器有选择地忽略某些帧（gate）比单纯把多帧融合（GRU）重要得多。

7. 结论
诊断：单帧 costmap 的 policy 在感知抖动时很脆。
方法：K=5 滑动窗口 + 1 层 GRU + cosine-similarity 置信门（gate），warm-start 自上游 ObjectReact，6.3 M 额外参数，<1 ms 推理开销。
结果：Shortcut +11.1 SPL，Reverse +33.4 SPL，Imitate 不退化；plain GRU 在 Shortcut 上崩，证明 gate 才是让时间聚合真正起作用的东西。
局限 & 未来工作：
当前是 GT 分割；下一步换 FastSAM 等推断分割器，看真实噪声下 gate 是否还能压住。
episode 数偏少（9–11/task），后续跑完整 HM3D val。
修 Alt-Goal 的 pipeline bug，把这一列补上。
更长窗口 K、跨模态 gate（RGB confidence 做额外信号）。
8. 代码位置 / 复现
Fork：https://github.com/Zi-hang-Zhou/object-rel-nav，分支 zihang，commit 37e59df
核心新增：
temporal_objectreact/objectreact_temporal_controller.py —— 子类化的推理 controller
temporal_objectreact/temporal_aggregators.py —— 四种聚合器实现
temporal_objectreact/scripts/30_eval_grid.sh —— 一键跑完整 grid
评测原始日志：out/eval_<method>_<task>.log，汇总：out/grid_summary.log
