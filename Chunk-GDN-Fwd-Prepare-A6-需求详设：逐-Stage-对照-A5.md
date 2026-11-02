# Chunk GDN Fwd Prepare A6 需求详设：逐 Stage 对照 A5

方案设计规则版本：V2（平台映射按本次 A6 需求调整，偏离项见 §1.4）。

日期：2026-11-02。状态：**迁移设计稿，未实现，未做 A6 编译、精度、MSS 或性能验收**。
最近更新：2026-11-03，逐 Stage 强化 A5/A6 差异、修改依据及必要适配与待测优化的区分。
本文以用户指定聊天 `01a19c09-eeb2-7c81-bbc0-16cf7b3b6659` 产出的
[A5 详设](../a5/design.md)为对照基线；核对本地源码 HEAD
`064935fc372f43435cae4d53cf80a289d789422f`。
接口语义和已知限制引用 [A5 接口基线](../a5/api.md)，本次不改变公开签名、输出顺序或数学支持域。
验证计划与本次静态检查见 [validation.md](validation.md)。

本版独立存放，避免覆盖已有 A6 功能恢复稿。旧稿的“单 task、全 GM 中转、376 KiB”不作为本版结论；
本版依据本次指定的 **1:1、384 KiB、完整 tile 片上交接**设计，保留多 head 复用及同 pack 内 Cube/Vector 重叠。

## 1. 目标

### 1.1 迁移结论与范围

本次最主要的变化是：**将 A5 两个 AIV 的任务与数据所有权收敛到一个 AIV，重新规划驻留区和生产/消费顺序。**
不是把 `248` 改成 `384`，也不是简单删除奇数 task。

| 重点         | A5 原始实现                               | A6 本版方案                                            | 修改依据                                                   |
| ------------ | ----------------------------------------- | ------------------------------------------------------ | ---------------------------------------------------------- |
| 协作比例     | 1 AIC + 2 AIV                             | 1 AIC + 1 AIV                                          | 本次硬件输入；下文比例统一按 AIC:AIV，写作 1:2→1:1         |
| task 分配    | AIV0:t0/t2，AIV1:t1/t3                    | 唯一 AIV 顺序处理 t=0…r−1                              | 去掉 subBlock 分工及 `t+=2`，所有有效 head 仍须计算        |
| pack         | flat `(chunk,hv)`，可能跨 chunk；G=2 重排 | 一个 chunk 内连续 CG 个 hv；G=3 用 CG=3，其余暂用 CG=4 | 保持同 pack 的 M 一致，KKT 共享与尾部所有权更清楚          |
| UB           | 每 AIV 248 KiB，各自两 task               | 单 AIV 384 KiB；最高地址 368 KiB                       | 用生命周期复用容纳四 task，不能把两套 A5 地址直接拼接      |
| Khat         | S1 后释放，S6 从 GM 重读                  | 按 hk 驻留 UB，直至最后一个 sibling 的 S6              | 节省 S6 每 hv 的 Khat GM 读，且不引入跨组生产依赖          |
| KKT→Vector   | 部分 GVA 路径向两个 UB 完整双写           | 每个 hk 向唯一 UB 写一次，所有 sibling 读同一份        | 不再需要选择 AIV0/1 或为广播执行两次 Fixpipe               |
| W/U 输出     | 每 AIV 两槽；U256 直写 GM                 | W/U 按 CG 预留完整结果；U256 可走统一 UB→GM 路径       | 384 KiB 下容量成立；是否比直写快待测                       |
| 流水         | 同 pack 重叠 + 跨 pack 重叠，延迟 drain   | 保留 S2∥S1 后半段、S4/S5∥S6；pack 结束先 drain 再复用  | KKT/W 复用同址，必须有明确释放点；首版以易核对的同步为起点 |
| Y 中转       | L0C→GM→L1                                 | 首版保留                                               | 1:1 只消除双 AIV 分片，不自动证明 FP32 L0C→L1 目标格式可用 |
| 叶子逆与舍入 | 两个 32×32 叶子；A/RHS 均有 BF16 舍入     | 保持公式及舍入位置，单独审查平台指令差异               | 先隔离平台迁移误差，再考虑算法演进                         |

Prepare 仍覆盖 Q/K L2Norm、gate/beta、chunk cumsum、KKT、三角求逆和 W/U；
不包含 FwdH/FwdO 或反向。调用链仍为 Python→Stable-ABI/ctypes→ACLNN→L0/tiling→融合 MIX kernel。
A6 平台分派、MIX 1:1 启动、数据搬运封装及同步须独立适配；A5 分支继续保留。

没有用户指定的模型时延目标，本文不设加速比承诺。CG、跨 pack 流水和输出路径均需要同一 A6 环境下比较，
不能用 A5/A6 不同机器的时延直接归因于本版设计。

### 1.2 硬件假设、容量与比例

| 项目                 |                    A5 代码预算 | A6 设计输入 / 待核实项                                       |
| -------------------- | -----------------------------: | ------------------------------------------------------------ |
| AIC:AIV              |                            1:2 | 1:1，来自本次需求                                            |
| UB / AIV             |                        248 KiB | 按本次“384KB”解释为 384 KiB=393216 B                         |
| 每协作组 UB 总量     | 2×248=496 KiB，分属两块独立 UB | 384 KiB，一块连续 UB；总量减少 112 KiB，约22.6%              |
| 单 AIV UB 增幅       |                              — | +136 KiB，约54.8%；不代表 Vector 算力同幅增加                |
| L1 / L0A / L0B / L0C |        512 / 64 / 64 / 256 KiB | 本版暂按 A5 同容量预算；落实时查询 A6 实际可用值             |
| UB→L1、L0C→UB        |  A5 helper 含双 AIV 目的端参数 | 采用本次提供的完整 tile 单目的端通路；具体 SDK 类型、stride、对齐、事件仍须验证 |
| 核数                 |                     由平台查询 | `C=min(可用1:1协作组数,Nwork)`，不写死物理核数               |

旧资料存在 `385024 B=376 KiB` 的口径。本版不将其解释为“384 KiB 减去固定8 KiB系统预留”，
因为没有该证据。当前布局最高为 368 KiB：384 KiB 下尾部16 KiB，若实际可用376 KiB则为8 KiB；
两种口径下静态布局均能放入，但仍须加上真实 SDK scratch，不能默认余量全部可用。

**“没有半 NZ 分核问题”不等于“没有格式转换”。** 当前 A5 实现已通过整 task 分工、单目的端全 tile 写入和必要的双写规避部分分片问题；
不能把所有 A5 搬运都描述为半矩阵。A6 消除的是两个 AIV 之间的切片所有权、拼接/广播和同步分支；
ND↔NZ、FP32 C0=8 与 BF16 C0=16、转置视图、尾块、32 B 对齐仍需处理。
`isChannelSplit` 等名称还可能涉及 dtype/物理格式转换，不能仅因 1:1 就一律置零。

### 1.3 首版与后续演进的边界

首版采用 CG=4（G=3 时 CG=3）、pack 内共享 Khat/KKT、全 task 结果驻留、单 pack bank、pack 间排空。
这是容量和同步可解释的**暂定迁移方案**，不是性能最优结论。

```text
A5：AIV0 [S1(t0,t2)] [S3(t0,t2)] [S6(t0,t2)] [下一pack / drain旧W,U]
    AIV1 [S1(t1,t3)] [S3(t1,t3)] [S6(t1,t3)] [下一pack / drain旧W,U]
    AIC  [    S2   ] [    S4/S5 与 S6重叠    ] [ S7 ]

A6：AIV  [S1所有K] [S1的Q/G/β] [S3所有t] [S6所有t] [等待结果 / drain]
    AIC  [等待K ] [  S2所有hk ] [等待叶子] [ S4/S5 ] [S7所有t]
                         ↑可重叠                 ↑可重叠
    下一pack：必须等本pack所有结果写GM完成，再复用KKT/W及L1各槽。
```

该图只表达依赖，方框长度不表示测得耗时。在相同单 AIV 吞吐的假设下，A6 一组的 Vector 工作量约为 A5 两 AIV 工作量之和；
即使通知更少、缓存更大，也可能更容易由 S1/S3/S6 限制 Cube。不能据核比直接推断端到端加速或减速。

以四task的S3为例，A5两个AIV各做两次叶子求逆；A6唯一AIV做四次，若单次吞吐相同，
这一段的Vector计算时长会增加。S1因K按hk共享、S6因免GM重读，不能简单套用同一个倍数。
用`Tv`表示全部Vector工作及其串行搬运关键路径、`Tc`表示Cube/输出关键路径，理想重叠下
`Tpack ≥ max(Tv,Tc)`；本版还受聚合ready和pack尾drain约束，实际值通常更高。
UB增加能够减少重读、延长驻留或容纳预取，但不能恢复另一AIV的并行执行能力。

### 1.4 与仓库设计规则的对应

沿用 V2 的单类型 Stage、完整活跃集核算、HV 分组、唯一 writer、生命周期与数值门禁。
R01/R04/R05 中“双 AIV 各半片”按本次用户指定的 1:1 改为单 AIV 完整任务；
R06 的 GM 交接按本次指定片上通路设计为 UB→L1。此为本次目标平台需求带来的适配，不修改仓库全局规则。
S4/S5 保留 A5 编号用于逐阶段比较，执行时属于同一个连续 Cube 求逆阶段，允许按 t 执行 S4(t)→S5(t)。
S1/S3/S6 首版复用已核对的数值子过程，尚不能宣称满足 R12“一次 VF”的要求；VF 合并属于后续实验。
R20 的 CG 选择暂无性能证据；R21 的既有 clip/舍入差距及硬件事件上限也未闭合。
本文可作迁移需求评审输入，不标记为全部 V2 门禁或设备验收已通过。

## 2. Stage 0–7 完整详设

### 2.1 符号、任务映射与数学边界

地址采用绝对半开区间 `[起点,终点)`，单位 KiB；大小为终点减起点，1 KiB=1024 B。
“最高地址368 KiB”是地址上界，不是每阶段有效数据之和。UB 属于唯一 AIV，L1/L0 属于同组 AIC。

| 符号       | 含义                                                        |
| ---------- | ----------------------------------------------------------- |
| BT、M      | 物理 chunk=64；有效 token 行数1…64                          |
| HK、HV、G  | Q/K head数、value head数、G=HV/HK；hk=floor(hv/G)           |
| K、V       | K=128，V=128/256；接口其它约束引用 api 基线                 |
| CG、r、t   | pack容量；本pack有效head数；pack内task索引0…r−1             |
| H、j、f(j) | 本pack不同hk数量；其局部索引；该hk在pack内首个task索引      |
| C、p、e    | 启动协作组数、全局work编号、同组pack代次                    |
| Γ_i、β_i   | 本hv的chunk累计gate和effective beta，避免与head ratio G混淆 |
| E(x)       | use_exp2 时2^x，否则exp(x)；实现可用exp(ln2*x)，误差须检查  |

```text
CG = 3 if G==3 else 4                       # 本版暂定
Nh = ceil(HV/CG)
Nchunk = B*ceil(T/64)                       # fixed
Nchunk = Σseq ceil(length(seq)/64)          # varlen；合法chunk_indices对应此数
Nwork = Nchunk*Nh
C = min(运行时可用1:1协作组数,Nwork)
p = core + e*C
chunk = p//Nh; head_group = p%Nh
hv0 = head_group*CG; r = min(CG,HV-hv0)
hv(t) = hv0+t; hk(t) = hv(t)//G
j(t) = hk(t) - hk(0)
f(j) = min {t | hk(t)==hk(0)+j}
```

本版 CG=4 对 G=1/2/4、CG=3 对 G=3 均不切开 hk 共享组；G=2 不再使用 A5 的 `[0,2,1,3]` 重排。
唯一 AIV 负责每个 t 的全部行列。每个 j 只读/归一化 K 一次、只做 KKT 一次；公开 Q/K hats/rstd 只由唯一所属 work 写。
G/β/N/叶子/A/RHS/W/U 按 t 独立，不能因共享 KKT 就共享这些量。

fixed 的 batch/local_chunk 解码及 varlen 的 sequence/local_chunk 解码保持接口约定，
`token_start=sequence_start+64*local_chunk`，`M=min(64,sequence_end-token_start)`。
GM 4D 元素偏移为 `((batch*Haxis+head)*T+token_start)*D`；Haxis分别取HK/HV，D取K/V/64。
每个 work 不跨 chunk，r 个 t 具有相同 M。无效 t 不产生数据、通知或等待。
Nwork=0 在 host 按接口约定返回/拒绝，不启动 blockDim=0 的 kernel；零长 sequence 不产生 chunk。

**代入例（A5 文档中的 ATK case24，仅为任务算例）**：B=1、HK=4、HV=8、T=2112、V=128。
G=2、CG=4、Nchunk=33、Nh=2、Nwork=66；假定可用64组，则C=64、wave=2，core0/1各2个work，其余各1个。
若可用32组，则C=32、wave=3，core0/1各3个work，其余各2个。workspace分别4 MiB/2 MiB。
另取HK=HV=5、T=129：Nchunk=3、Nh=2、Nwork=6，每chunk两个work分别r=4/1，M依次64/64/1。
这与 A5 flat pack 的4个pack不同，是任务边界重整的明确代价。

数学目标与 A5 相同：

```text
Khat、Qhat = BF16(x * rsqrt(sum_d FP32(x)^2 + 1e-6))  # norm开启
g_tok = -exp(a_log)*softplus(g+dt_bias)               # gate开启；否则原g
Γ_i = scale * prefix_sum(g_tok)[i]                   # 每chunk重置
β = sigmoid(beta)*(allow_neg ? 2 : 1)                # sigmoid开启；否则原beta
S = Khat @ Khatᵀ                                    # [64,128]@[128,64]
L_ij = β_i*S_ij*E(Γ_i-Γ_j), i>j；否则0
N = -L
P0=(I32-N00)^(-1); P1=(I32-N11)^(-1)
D0=diag(P0,0); D1=diag(0,P1)
Y=I64+D1@N
Afp=D1+Y@D0; Ab=BF16(Afp)
Kbg=BF16(FP32(Khat)*(E(Γ)*β)[:,None])
Vb=BF16(FP32(Vraw)*β[:,None])
W=BF16(Ab@Kbg); U=BF16(Ab@Vb)
```

`sum_d`、prefix_sum和叶子递推均为Vector操作；`@`为Cube矩阵乘。
S3 的 A5 实现使用 `clip(Γ_i−Γ_j,−50,50)`，不等于上面的未裁剪数学式；本版迁移保留该行为作比较，
不把它悄悄写入 CPU 数学标杆。风险与舍入边界见 §2.13。

### 2.2 Stage 结果与空间策略总表

| Stage | 类型   | 结果             | A6修改重点                             | 主要地址 KiB                         |
| ----- | ------ | ---------------- | -------------------------------------- | ------------------------------------ |
| S0    | Vector | I/零象限/indices | 一个AIV初始化全部t；取消双核协作初始化 | UB[0.5,9)、[144,160)；L1常量与叶子   |
| S1    | Vector | Khat/Qhat/G/β    | Khat按hk驻留；先全部K发布，再Q/g/beta  | UB[9,11)、[16,80)、[144,192.5)       |
| S2    | Cube   | KKT              | 唯一UB单次完整发布，每hk一份           | UB[80,144)；L1 K槽                   |
| S3    | Vector | N、P0/P1         | 一个AIV依次求所有t；完整矩阵上传       | UB[144,192)；L1[64,256)              |
| S4    | Cube   | Y                | 保留GM中转，独立评估直达优化           | L1[0,256)、[480,496)；Y workspace    |
| S5    | Cube   | Ab               | 保持BF16时机；满块/尾块分支不变        | L1[0,64)、[128,288)、[480,496)       |
| S6    | Vector | Kbg/Vb           | 从驻留Khat生成；和S4/S5重叠            | UB[16,80)、[144,192.25)；L1[288,480) |
| S7    | Cube   | W/U              | 唯一UB完整输出；W复用已释放KKT区       | UB[80,144)、[240,368)；L1[256,480)   |

S0为launch初始化，之后按pack重复S1–S7；S7的UB→GM drain归为输出搬运尾声，不新增计算Stage。
S4/S5为连续Cube子阶段，保留编号用于A5对照，并非要求新增一次全局屏障。

### 2.3 全局 UB / L1 / L0 地址与生命周期

**UB全局分配（单AIV，CG最多4）**：

| 地址 KiB             | 对象 / dtype-layout / 大小                    | 首次生产、最后消费和复用                                |
| -------------------- | --------------------------------------------- | ------------------------------------------------------- |
| [0,0.5)              | 空闲，无数据                                  | 保留                                                    |
| [0.5,1)              | indices，uint32，512 B预留                    | S0→所有S3；仅两个有效索引占8 B，不能把512 B说成最低需求 |
| [1,9)                | I_vcs=[I32\|I32]，32×64 FP32 ND，8 KiB        | S0→所有S3，launch常驻                                   |
| [9+0.5t,9.25+0.5t)   | Γ[t]，64 FP32，256 B                          | S1→S3/S6；四份占1 KiB                                   |
| [9.25+0.5t,9.5+0.5t) | β[t]，64 FP32，256 B                          | S1→S3/S6；四份占1 KiB                                   |
| [11,12)              | 小量/metadata预留1 KiB                        | 若参数向量化缓存须在此登记；基础方案标量可在寄存器      |
| [12,16)              | 空闲，无数据                                  | 4 KiB连续孔洞                                           |
| [16+16j,32+16j)      | Khat[j]，64×128 BF16 ND，16 KiB×H，最多64 KiB | S1→该hk全部S6；不可原位改成某个hv的Kbg                  |
| [80+16j,96+16j)      | KKT[j]，64×64 FP32 ND，16 KiB×H               | S2→全部S3；最后消费后整[80,144)释放                     |
| [80+16t,96+16t)      | W[t]，64×128 BF16 ND，16 KiB×r                | S7覆盖已释放KKT→本pack drain；不得与下一pack KKT并存    |
| [144,240)            | 单task scratch，96 KiB预留                    | S0/S1/S3/S6分时复用；详细活跃切片见各Stage              |
| [240+32t,272+32t)    | U[t]，64×256 BF16 ND，32 KiB×r                | S7→本pack drain；V128只使用每槽前16 KiB                 |
| [368,384)            | 空闲，无数据                                  | 16 KiB连续尾部；不得默认用作隐式库scratch               |

所有边界满足32 B对齐；跨task存储使用固定stride。S1/S3/S6 **没有两task scratch ping/pong**：
单AIV一次执行一个task，复用scratch前等其最后一次MTE3读完。CG指pack内逻辑任务数，
不等于scratch深度，也不等于L0 bank数。

按全局槽位预留（含暂时未生产的槽），V256占用363.5 KiB，空闲20.5 KiB，最大连续空闲16 KiB；最高地址368 KiB。
V128还存在四个16 KiB U槽后半孔洞，但不把它们计为一块连续64 KiB。
按真实阶段活跃集计算，峰值明显小于预留总量；§2.11给出S7有效存储量。
CG=3或r不足时尾部槽未激活，仍保持最大模板地址，不启动对无效槽的等待。

**L1沿用A5四task骨架（单AIC）**，可避免同时改变Cube寻址和Vector归属：

| 地址 KiB          | 对象、大小、layout                 | 生命周期                                           |
| ----------------- | ---------------------------------- | -------------------------------------------------- |
| [16t,16t+16)      | Y[t]，64×64 FP32 NZ C0=8；共64     | S4写→S5读；下pack覆盖前排空                        |
| [64+16t,80+16t)   | S1的Khat[仅t=f(j)]；之后N[t]，各16 | BF16 64×128 NZ→FP32 64×64 NZ；全部S2结束后S3才覆盖 |
| [128+16t,144+16t) | D0[t]，64×64 FP32 NZ；共64         | S0全零、S3写TL叶子→S5末读                          |
| [192+16t,208+16t) | D1[t]，同上；共64                  | S0全零、S3写BR叶子→S4/S5末读                       |
| [256+8t,264+8t)   | Ab[t]，64×64 BF16 NZ；共32         | S5→S7                                              |
| [288+16t,304+16t) | Kbg[t]，64×128 BF16 NZ；共64       | S6→S7                                              |
| [352+32t,384+32t) | Vb[t]，64×V BF16 NZ；共128预留     | S6→S7；V128每槽仅前16有效                          |
| [480,496)         | I64，FP32 NZ；16                   | S0→全部S4/S5                                       |
| [496,512)         | 空闲，无数据；16                   | 不参与本版分配                                     |

L1最高496 KiB，V256最大模板占496 KiB，剩余连续16 KiB；V128另有64 KiB孔洞。
S3只覆盖D0/D1的目标32×32象限，其它象限从S0起始终为0；每个pack目标象限必须完整重写，包括padding对应部分。

**L0沿用资源上界，重新封装事件**：L0A/B各四个16 KiB槽 `[0,16)、[16,32)、[32,48)、[48,64)`，
前两槽为pair bank，后两槽为P bank。L0C四个64 KiB对齐bank `[64t,64t+64)`。
S2和S4/S5结果每矩阵16 KiB；S7每个64×128 FP32结果32 KiB，U256拆两个128列块。
相同物理槽的FP32/BF16视图不重复计容量。本版Cube阶段不并发执行S2、S4/S5、S7，
局部LoadData/MMAD/Fixpipe复用必须等待完成；资源峰值保持A5上界，不由UB扩容推导L0可扩容。

### 2.4 Stage 0：Vector，辅助量初始化

**A5→A6差异：两个AIV各自初始化所属task，改为唯一AIV初始化全部task。**
A5两个AIV各自生成I_vcs并清零所属t，AIV0另上传I64；A6仅生成一份I_vcs，清零四个t的D0/D1并上传一份I64。
**删除 `subBlock==0` 的双AIV分工及`t+=2`循环，改为`t=0…3`。** 初始化仍只执行一次，后续S3完整覆盖目标叶子象限。

**修改依据：1:1下已不存在第二个AIV，原奇偶分工会遗漏task，因此收敛初始化所有权是必要的平台适配。**
唯一AIV可以共享一份I_vcs；但四个task仍各需D0/D1，**不能据AIV数量减半就将L1叶子槽或清零字节数减半。**
S0只需16 KiB临时矩阵，UB扩大本身不要求改变初始化算法；首个K_READY须覆盖初始化上传完成。

- 公式/顺序：`indices={0,32}`、`I_vcs=[I32|I32]`；scratch先生成零64×64上传D0/D1，再生成I64上传。
- UB活跃：`[0.5,1)`indices、`[1,9)`I_vcs、`[144,160)`FP32临时；`[11,12)`为小量预留。
  `[0,0.5)、[9,11)、[12,144)、[160,384)`无有效矩阵。活跃数据24.5 KiB，最高160 KiB。
- L1活跃：`[128,192)`D0、`[192,256)`D1、`[480,496)`I64，共144 KiB；其余无有效数据。L0不用。
- GM/workspace：0读0写。局部顺序为V完成→MTE3上传→MTE3读完，之后才改写临时UB。
- AIC不提前消费常量。首个K_READY必须覆盖S0上传和S1 K上传的完成，不能只表示指令已下发。

**后续演进**：可只初始化CG有效槽、压缩叶子存储；后者会改变S4/S5 GEMM形状，单独评审，不与核比迁移混改。

### 2.5 Stage 1：Vector，K/Q归一化、gate与beta

**A5→A6差异：取消双AIV奇偶task分工及G=2重排；新增“按hk将Khat驻留UB至S6”，并改为pack级K_READY。**
A5已按hk读取/归一化K、共享KKT，但S1的Khat是临时UB结果：上传L1供S2使用，norm开启时另写公开GM输出，S6按hv重新读取GM。
**A6不是新增“按hk计算一次”，而是延长同一份BF16 Khat的UB生命周期，避免后续重复搬入。**
本版先完成全部hk的K上传、发布K_READY，再处理Q及各hv的gate/beta，保留S2与S1后半段重叠。

**修改依据：全部task由唯一AIV处理是必要适配；Khat驻留和聚合通知是本版可选设计，不能由1:1直接推出。**
Khat在S1到S6之间数值不变，且多个hv可共享；独立的`[16,80)`最多64 KiB驻留区与scratch分离，
整体最高地址368 KiB，静态上符合384 KiB预算。**这是“可复用且放得下”的依据，不是已测得加速，也不证明A5无法做类似驻留。**
聚合K_READY减少通知和槽位管理，但延后首个KKT启动；先采用易核对的整pack交接，再以profiling判断是否改回逐hk发布。

norm、softplus、cumsum、sigmoid公式沿用§2.1，计算FP32、hat舍入BF16。
norm关闭时仅把K原值放入驻留区并上传，不读Q，不产生rstd；Q不参与后续Prepare矩阵计算。

| UB活跃地址 KiB                | 对象/操作                  | 最后消费              |
| ----------------------------- | -------------------------- | --------------------- |
| [0.5,9)、[11,12)              | 常量、小量预留             | 常量保留；小量按需    |
| [9,11)                        | Γ/β四份，按t生产           | S6                    |
| [16,80)                       | Khat最多四份，按j生产      | 各hk最后一个S6        |
| [144,160)                     | 当前K原始BF16 64×128       | norm/upload完成后释放 |
| [160,176)、[176,192)          | 当前Q原始值/Qhat，各16 KiB | Qhat写GM完成后释放    |
| [192,192.5)                   | Q/K rstd，各256 B          | 写GM后释放；每hk复用  |
| [80,144)                      | 并发S2写KKT，按j激活       | 全部S3                |
| [0,0.5)、[12,16)、[192.5,384) | 空闲，无有效数据           | 后续Stage可用         |

L1：Khat写`[64+16f(j),80+16f(j))`，S0的D0/D1/I保持原址；
`[0,64)、[256,480)`尚未生产。AIC S2读取K期间，AIV不得改写该L1槽。
无本Stage L0使用；并发S2使用其独立L0资源。

GM每hk读K一次`2MK`字节；norm时读Q一次`2MK`，写两hat共`4MK`、两rstd共`8M`。
每hv读g/beta各一次，写Γ `4M`，有效beta输出存在时写`4M`；gate参数按hv读取标量。
workspace=0。每次scratch覆盖都等MTE3完成；g/beta原dtype装入后按安全加载→FP32写回顺序处理。
tail先把Khat、Γ/β的无效行写零；所有GM输入仅读M行，不能跨到下一chunk/sequence。

**后续演进**：在同一A6调度下比较Khat驻留与S6重读GM，隔离这一变量；再按S1关键路径试验逐hk K-ready、预取、VF合并。
驻留占用的空间也可能用于双缓冲，需比较实际收益；Q/K归一化归约顺序需保持或重新验证。

### 2.6 Stage 2：Cube，KKT一次计算、一次发布

`S[j]=Khat[j] @ Khat[j]ᵀ`：`[64,128]@[128,64]→[64,64]`，BF16输入、FP32累加。
L1 BF16 NZ C0=16经LoadData进入L0A/B；数学右操作数转置，具体helper的transpose参数按其物理加载约定核对，不能机械翻转bool。
Fixpipe以FP32 ND向唯一AIV的`[80+16j,96+16j)`写完整16 KiB。

**A5→A6差异：KKT从按AIV归属发布，改为向唯一UB发布一份完整矩阵，所有对应hv共享。**
去掉AIV0/1目的端选择、shareBothAiv分支及需要广播时的第二次完整Fixpipe；KKT按j存储，不按t复制。
**G=3/4原来需要的双写由32 KiB/hk降为16 KiB/hk；G=1和A5 G=2完整pack本来就是单写，不存在同样的减半收益。**

**修改依据：1:1下所有Vector消费者位于同一UB，无需再将同一KKT送到两个AIV。**
这是消除双目的端/广播分支的直接依据；数学KKT及按hk共享规则保持。
**取消双核半片所有权不等于取消NZ→ND转换。** A5当前代码已使用完整tile发布规避分片，A6简化的是目的端和重复写，
不是把原本必然只有半份的KKT变完整。整pack KKT_READY是可选的同步简化，代价是S3等待全部hk完成。

- L1活跃：`[64+16f(j),80+16f(j))`Khat，及`[128,256)`叶子零槽、`[480,496)`I。
  `[0,64)、[256,480)`未生产；非owner K槽此时无有效数据。
- UB：`[0.5,11)`常量/Γ/β、`[16,80)`Khat、`[80,144)`KKT；S1尚在执行时其scratch `[144,192.5)`可同时活跃；`[11,12)`小量预留。
  其它区间无数据，生产KKT和Q/g不重叠地址。
- L0A/B使用pair bank b=j%2的`[16b,16b+16)`，L0C使用对应64 KiB bank前16 KiB；上一矩阵Fixpipe完成才复用。
- GM/workspace=0。全部KKT Fixpipe完成后发送一次KKT_READY；之后S3可覆盖L1 K槽为N。
- tail使用S1的零行，仍计算完整64行；无效j不发通知，聚合通知每有效pack恰好一次。

**后续演进**：可改逐hk KKT-ready以提前S3，需要增加已读引用计数/槽释放记录，防止S3覆写尚未用于KKT的L1 K槽。

### 2.7 Stage 3：Vector，N与两个叶子逆

保持A5计算顺序：门控系数`F=-β_i*E(clip(Γ_i−Γ_j,−50,50))`、三角mask、`N=S⊙F`，
再对N00/N11执行单位下三角逆递推。对每个32×32叶子：

```text
P[i,i]=1
P[i,j]=sum_{k=j..i-1} N[i,k]*P[k,j], j<i     # FP32 Vector reduction
P[i,j]=0, j>i
```

**A5→A6差异：满四task时由两个AIV各处理两个task，改为一个AIV依次处理全部四个task；两套task scratch改为单套复用。**
两个32×32叶子仍在同一VF中打包求解，每个task仍上传完整N及两个叶子；叶子packed/transposed view继续保留。
**A5当前实现已经按完整task求两个叶子，本版不引入或删除并不存在的“两个AIV各求一个叶子”分工。**
通知改为全部task上传完成后的一次LEAF_READY；Khat独立驻留，不能被S3 scratch覆盖。

**修改依据：唯一AIV必须覆盖所有task，才能保持输出完整；顺序执行允许在上传完成后复用同一套scratch。**
聚合LEAF_READY使AIC只在全部N/叶子就绪后读取，并给出KKT区最后消费的明确边界，供S7改作W。
**单scratch和pack级屏障是空间/同步取舍，不是1:1的唯一方案；代价是减少task间重叠并推迟S4启动。**
384 KiB预算优先用于Khat驻留与完整输出，未直接扩大叶子或改求逆算法；若单次吞吐相同，四task串行S3会比两AIV并行更长，需实测。

| UB活跃地址 KiB              | 对象 / 生命周期                                         |
| --------------------------- | ------------------------------------------------------- |
| [0.5,9)、[9,11)、[11,12)    | indices/I、四份Γ/β、小量预留                            |
| [16,80)                     | Khat保持原址，S3不覆盖，供后续S6                        |
| [80,144)                    | KKT按j保留，直到所有t的S3结束                           |
| [144,160)                   | 当前t的N，64×64 FP32；先F后原位乘KKT，上传完成才释放    |
| [160,168)                   | LPacked，32×64 FP32，两个对角叶子                       |
| [168,184)                   | ResVcs预留16 KiB，实际packed结果8 KiB；保持A5结果槽余量 |
| [184,192)                   | 8 KiB叶子layout临时预算；未使用时无有效数据             |
| [0,0.5)、[12,16)、[192,384) | 空闲，无数据                                            |

L1写N `[64+16t,80+16t)`、D0 TL `[128+16t,144+16t)`的对应象限、D1 BR `[192+16t,208+16t)`的对应象限。
`[480,496)`I保持；`[0,64)、[256,480)`未生产。L0不用，GM/workspace=0。
每task顺序：读取本t Γ/β与KKT[j]→生成N→pack叶子→N上传与叶子递推可局部重叠→上传两个叶子→等scratch读完→下一个t。
VEC_STORE→VEC_LOAD局部屏障保留；N与ResVcs上传完成后才能切到S6的scratch布局。

所有t完成后发送LEAF_READY，同时**释放整个KKT区[80,144)**，允许S7将其改作W。
tail令N在无效行列为0，逆的padding对角为1；公开输出仍只写M行。上述中性扩展以中间值有限为前提。

**后续演进**：S3是AIV数量减少后需重点profiling的阶段，串行叶子递推可能成为Cube等待来源。
先测叶子计算、gate、pack和上传各占比；再试双scratch预取或更大Vector融合。
矩阵倍增/Neumann形式即使有限项代数等价，也会改变运算量与舍入传播，必须另设精度与性能实验。

### 2.8 Stage 4：Cube，Y桥接矩阵

`Y=I64+D1 @ N`，64×64 FP32输入/累加；保持A5用`I64 @ I64`初始化L0C、再累加`D1 @ N`的序列。
若`N=-L`，则`Y=[[I,0],[-P1@L10,P1]]`。L1输入均FP32 NZ C0=8，经目标LoadData进入对应L0布局。

**A5→A6差异：带AIV1偏移的逐task叶子通知改为唯一AIV的pack级LEAF_READY；取消跨pack的S4-free。**
A5在S4释放K/N槽后允许下一pack S1提前上传K；A6首版等当前pack结果排空后才复用。
**Y公式、FP32计算和L0C→GM→L1中转保持；S4/S5与当前pack S6的重叠也保持。**

**修改依据：去掉AIV1通知映射是必要适配；取消S4-free源于本版主动选择pack间排空，并非硬件禁止跨pack流水。**
S6写RHS区，与S4的N/叶子/Y区不重叠，且无计算依赖，所以仍可并行。
**1:1与UB扩容不能证明FP32 Y能按正确NZ格式直接写L1，因此首版保留已知GM中转路径。**
这是隔离平台迁移变量的选择，不是已证明A6必须经GM；代价仍为每task16 KiB写+16 KiB读，后续依据目标通路和性能证据决定替换。

- L1活跃：Y `[0,64)`逐t生产，N `[64,128)`、D0 `[128,192)`、D1 `[192,256)`、I `[480,496)`保持；
  并发S6写Kbg `[288,352)`、Vb `[352,480)`；A `[256,288)`由后续S5生产。
- UB活跃按并发S6：`[0.5,11)`常量/Γ/β、`[11,12)`预留、`[16,80)`Khat、`[144,192.25)`scratch；
  `[80,144)`已释放，`[240,368)`尚无U。S4不新增UB。
- L0A/B：I初始化用pair，D1/N用P bank `[32+16b,48+16b)`，b=t%2；L0C在`[64t,64t+16)`。
  LoadData→MMAD→Fixpipe均完成后才能复用；FP32数据类型不等于已证明硬件全尾数运算。
- Y Fixpipe→GM NZ16 KiB，完成后MTE2→L1同格式16 KiB，再发布本地Y-ready。

**唯一user workspace定义**（U0为GetUserWorkspace返回起点，非公开U输出）：

```text
core_base = U0 + core*65536
Y_record(t) = [core_base+t*16384, core_base+(t+1)*16384)
record = 64×64 FP32 NZ C0=8，16384 B，至少32 B对齐
records/core = 4；pack bank = 1
user_ws = C*65536 B
总申请 = 平台lib workspace + user_ws，按实际SDK布局计算
```

本版CG=3仍预留四record，无效record不读写。每task16 KiB写+16 KiB读。
GM记录在MTE2读完后释放；L1 Y在S5最后load后释放；下一pack只在PACK_DONE及drain后开始。
无workspace不得借用公开U空间兜底。tail仍写完整物理Y，不能用M行公开tensor替代满tile中转。

**后续演进**：优先验证FP32 L0C→L1的正确NZ布局，或完整L0C→UB→L1桥接。
后者需为Y独立分配UB接收区、避免与S6共用scratch，还会占用唯一AIV的搬运/通知资源；
节省GM往返不必然降低关键路径。采用后同步更新workspace、Stage活跃集和同步表。

### 2.9 Stage 5：Cube，完整逆A与BF16落点

`Afp=D1+Y @ D0`，先`I64 @ D1`初始化，再累加`Y @ D0`；输入与累加FP32，最后`Ab=BF16(Afp)`。
块形式为`Afp=[[P0,0],[-P1@L10@P0,P1]]`。S4/S5可按每个t连续执行，保留两套编号便于对应源码。

**A5→A6差异：A5调度先完成整个pack的S4再处理S5；A6本版按task执行S4(t)→S5(t)，并调整旧跨pack事件封装。**
**完整逆公式、FP32累加、A的BF16舍入位置和output_a满块/尾块分支均保持，不因核比变化而改变。**
S5继续与S6并行；本阶段无新增UB需求，384 KiB扩容不直接改变Cube矩阵形状或L0用量。

**修改依据：Y[t]只供同一task的S5使用，S4(t)完成后即可消费，无需等待其它task的Y。**
首版按task完成Y回装与A写出，简化局部生命周期；**这可能减少A5原有的跨task计算/搬运重叠，不能预先判为更快。**
保持数值和公开A分支可隔离平台迁移误差；tail公开A只有M行，内部仍需完整64行，不能从未写满的公开A回装padding。
S5只依赖逆矩阵路径，不依赖S6的RHS，因此保留两者并行的依据仍然成立。

- L1活跃：Y `[0,64)`、D0 `[128,192)`、D1 `[192,256)`、Ab `[256,288)`、I `[480,496)`；
  并发S6 RHS `[288,480)`保持；N `[64,128)`各t经S4末读后可释放，本版不用于下pack。
- UB活跃与S6相同，S5不分配额外UB；已释放KKT区不得当作仍有效的KKT使用。
- L0A/B第一次MMAD用pair，第二次用P；L0C仍`[64t,64t+16)`；写出结束后释放。
- output_a=True且M=64：写公开Ab 8 KiB，再GM ND→L1 NZ读8 KiB，保持A5基线。
- output_a=True且M<64：只写公开M×64 BF16；内部完整Ab另由Fixpipe→L1。
- output_a=False：内部Ab直接Fixpipe→L1，不写公开A，不消费其占位内容。
- 各分支选择对应MTE2_MTE1或FIX_MTE1完成事件，只等实际发生的那个；workspace额外为0。

**后续演进**：验证目标FP32→BF16 Fixpipe→L1后，
可统一“内部Ab直写L1+可选公开输出”，消除满块output_a路径每task8 KiB GM回读。
这与核比变化相互独立，也不意味着已取消S4的FP32 Y中转。

### 2.10 Stage 6：Vector，利用驻留Khat生成RHS

`Vb=BF16(FP32(v)*β)`；`fac=E(Γ)*β`后`Kbg=BF16(FP32(Khat)*fac)`。
保留A5 FP32乘法顺序及BF16落点，不把`β*Khat`提前舍入，也不改用未舍入的norm结果。

**A5→A6差异：A5对每个hv从GM重读Khat，A6直接读取S1按hk驻留的UB副本，并将Kbg写到独立缓冲。**
Khat源为`[16+16j,32+16j)`，Kbg目的为`[176,192)`；**禁止原位缩放共享Khat，否则后续hv会读取被修改的输入。**
两AIV分担task改为唯一AIV依次处理全部t；S4/S5与S6重叠保持，逐task RHS通知改为pack级RHS_READY。

**修改依据：S1生成的BF16 Khat在S2–S5之间数值不变，同hk多个hv只在β、Γ上不同，因此可复用同一份Khat。**
S1的独立驻留区与S3/S6 scratch不重叠，支持将生命周期延长至最后一个sibling的S6。
满块CG=4、G=2时，保留两份Khat占32 KiB，省去四次读取共64 KiB；G=1时保留四份占64 KiB，同样省去四次读取。
**这是省去GM逻辑读取的静态依据，不是硬件强制改动，也不是已证明的加速；收益取决于L2命中、搬运等待及UB空间机会成本。**
聚合RHS_READY避免leaf/RHS事件复用歧义，但S7需等全部RHS；保留乘法顺序与BF16落点，保证驻留优化不额外改变输入数值。

| UB活跃地址 KiB                           | 对象 / 生命周期                                 |
| ---------------------------------------- | ----------------------------------------------- |
| [0.5,9)、[9,11)、[11,12)                 | 常量、Γ/β、小量预留                             |
| [16,80)                                  | 按j驻留Khat，最后一个sibling完成后才可释放      |
| [144,176)                                | 当前Vraw→Vb，最大64×256 BF16；V128只用[144,160) |
| [176,192)                                | 当前Kbg，64×128 BF16；独立于驻留Khat            |
| [192,192.25)                             | 64 FP32 fac预算，可在VF寄存器内消费             |
| [80,144)、[192.25,384)及[0,0.5)、[12,16) | 空闲，无有效数据；W/U尚未生产                   |

L1写`[288+16t,304+16t)`Kbg和`[352+32t,384+32t)`Vb；
并发Cube的Y `[0,64)`、N `[64,128)`（S4未读完时）、D0/D1 `[128,256)`、Ab `[256,288)`、I `[480,496)`保持原址。
S6不使用L0。GM每hv只读V一次`2MV`字节；Khat GM读=0；无公开输出，无额外workspace。

顺序：一次搬入当前task完整有效V→MTE2_V→VF缩放V/K（可保留两个VF子过程）→V_MTE3→完整RHS上传L1→MTE3完成→复用scratch。
ND→NZ仍需适配目标API；不再有双AIV半片拼装，但不承诺必然只需一条DataCopy。
tail先零填V/Kbg物理tile，Γ/β无效行安全处理，不读M以外token；上传仍为完整物理tile。
全部t上传完成后发一次RHS_READY。

**后续演进**：先在相同A6调度下单独比较“驻留Khat”与“S6重读GM”，核对总时延和MTE等待；不把GM逻辑流量减少直接当作同等HBM流量减少。
再比较“全部S3后S6”与“按t S3→S6立即发布”。后者能提前某些RHS，但共享scratch、KKT引用生命周期和AIC执行顺序要一起重排。
可以合并两个VF、预取V、增加双scratch；只有测得MTE/V空泡才进入实验，不能只因UB变大就增加bank。

### 2.11 Stage 7：Cube，完整W/U输出与pack排空

`W=BF16(Ab @ Kbg)`，`U=BF16(Ab @ Vb)`；BF16输入、FP32累加。
W矩阵形状`[64,64]@[64,128]`；U256保留两个128列GEMM，不能用UB增大推导Cube tile也应翻倍。

**A5→A6差异：按task选择两个AIV的输出目的端，改为所有W/U写唯一UB；U256由AIC直写GM改为可经UB统一drain。**
W使用已释放的KKT区`[80,144)`，U用`[240,368)`，四个task的W/U256分别占64/128 KiB。
**A5把W/U128留到下一pack再drain；A6本pack收到PACK_DONE后即drain，全部完成才进入下一pack。**
矩阵乘公式及U256分两个128列块计算保持，UB扩容不等于L0扩容。

**修改依据：单目的端是1:1的直接要求；U256经UB和pack间排空是本版可选的空间/流水策略。**
384 KiB布局最高368 KiB，已能容纳完整输出，消除A5现有U保留区放不下两份U256的容量限制；
全r结果槽允许Cube连续发布，不依赖AIV逐份即时排空。**但增加UB中转可能比Fixpipe直写GM更慢，必须实测比较。**
W与KKT同址，且只有一个pack bank，所以本版要求旧W写回完成后才允许下一pack S2覆盖；
**该等待保护别名生命周期，代价是失去A5的跨pack重叠，不能将其描述为1:1必然要求或无代价优化。**

- L1输入Ab `[256,288)`、Kbg `[288,352)`、Vb `[352,480)`；I `[480,496)`仍常驻。
  `[0,256)`旧Y/N/叶子本pack已无消费者，可保留旧值但不计活跃矩阵。
- L0A/B用P bank `[32,48)`/`[48,64)`分别处理W/U；Ab占8 KiB，RHS块16 KiB。
  L0C使用bank0/1各前32 KiB，前一Fixpipe完成后才覆盖。U第二块L1源偏移为16 KiB。
- UB W[t]：`[80+16t,96+16t)`；U[t]：`[240+32t,272+32t)`，V128只写前16 KiB。
  `[0.5,9)`常量继续保留；`[11,12)`小量预留；Γ/β `[9,11)`、Khat `[16,80)`、scratch `[144,240)`已无消费者。
  `[0,0.5)、[12,16)、[368,384)`无数据。V256四task有效W/U共192 KiB，加常量8.5 KiB为200.5 KiB（不含小量预留）。
- U256两个128列块在UB按完整ND行宽256写入：目标分别为U槽基址、基址+128 BF16元素，`dstStride=256`。
  不是把两个64×128 ND矩阵简单前后拼接；必须验证第二块列偏移和stride。
- 全部Fixpipe完成后发PACK_DONE。AIV等待后写GM W `2MK`、U `2MV`字节/t，tail只写M行。
  等所有MTE3完成才开始下一pack；没有下一pack代替本pack drain，也没有隐式“下一次KKT-ready说明旧输出完成”。
- workspace额外=0。公开输出唯一writer为AIV；若试验U直写GM，必须跳过对应AIV drain，不能双写。

**后续演进**：先测输出MTE3与pack间空泡，再比较直写GM、逐t早drain或小型输出ring。
任何提前启动下一pack S2都必须先确认旧W已排空，因为两者共用[80,144)。

### 2.12 数据搬运与同步闭环

#### 2.12.1 每pack GM有效载荷

以下M=64、r有效hv、H不同hk；tail公开tensor以实际M代入，Y保持满tile。
dg/db为g/beta存储字节宽度。L2先用目标API默认策略，不将逻辑读取量直接称为HBM流量。

| Tensor                | A6 GM读 / 写         | 驻留或变化                        |
| --------------------- | -------------------- | --------------------------------- |
| K原始值               | H×16 KiB / 0         | S1读一次，Khat留UB至S6            |
| Q（norm）             | H×16 KiB / 0         | 每hk一次，S1共享scratch           |
| Qhat/Khat（norm）     | 0 / 各H×16 KiB       | 公开输出；S6不再回读Khat          |
| Q/K rstd（norm）      | 0 / 各H×256 B        | 仅有效M行                         |
| g/beta                | 各r×64×dg/db / 0     | S1后Γ/β驻留                       |
| a_log/dt_bias（gate） | 每hv参数标量 / 0     | 有bias才读                        |
| Γ / beta_eff          | 0 / 各r×256 B        | beta_eff只在对应输出有效时写      |
| V                     | r×128×V B / 0        | S6每hv一次                        |
| Y                     | r×16 KiB / r×16 KiB  | FP32 NZ私有workspace，单pack bank |
| 公开A，开启且满块     | r×8 KiB / r×8 KiB    | 首版保持A5回装L1分支              |
| 公开A，开启且tail     | 0 / r×128M B         | 内部Ab单独满tile写L1              |
| 公开A，关闭           | 0 / 0                | 不消费未定义占位内容              |
| W/U                   | 0 / r×(16384+128V) B | S7唯一UB结果→本pack drain         |

片上：KKT每hk一次16 KiB L0C→UB；N每t16 KiB、两叶子合计8 KiB UB→L1；
Kbg每t16 KiB、Vb每t16/32 KiB UB→L1。初始化D0/D1/I总144 KiB仅launch一次。
具体MTE指令数取决于ND/NZ转换API；当前A5按列块多次copy是实现证据，A6需实测核对而不能写成已经批量化。

#### 2.12.2 逻辑同步资源表

首版使用五个跨执行单元**逻辑通道**，每通道每有效pack一发一收，初始均无token。
它们不是已分配的A6硬件FlagID；不同方向/pipe是否共享编号空间及数量上限须由目标SDK确认。
不复制A5的AIV1 `+16`、mode4 raw id或mode2 id15。

| 通道       | 生产→消费                 | 保护内容、触发完成点                         | 数量 / 下次复用条件                            |
| ---------- | ------------------------- | -------------------------------------------- | ---------------------------------------------- |
| K_READY    | AIV MTE3→AIC MTE1         | S0常量及本pack全部Khat已在L1                 | 1；当前通知被S2消费，且下pack已获准开始        |
| KKT_READY  | AIC FIX→AIV V             | 全H份KKT已写UB，S2对L1 K末读完成             | 1；S3接收；下一代开始前当前pack排空            |
| LEAF_READY | AIV MTE3→AIC MTE1         | 全r份N/D0/D1上传完成，KKT无消费者            | 1；S4接收；不与RHS_READY共用未证明可排队的事件 |
| RHS_READY  | AIV MTE3→AIC MTE1         | 全r份Kbg/Vb上传完成                          | 1；S7接收；独立于叶子通道                      |
| PACK_DONE  | AIC FIX→AIV MTE3/控制等待 | 全r W/U结果已写UB，AIC不再读取本pack的L1输入 | 1；AIV接收并drain完成，才启动下一代            |

容量门槛为五个可安全承载上述通知的逻辑通道；若目标映射需要多于五个硬件资源，应按实际展开重算，
不足时改协议，不能将两次生产无确认地压到一个不排队的flag。
RHS_READY可能在AIC仍做S4/S5时提前到达，要求事件能保持未消费的一个token；无需假设能累计多个token。

局部事件采用“发出依赖操作→记录完成→等待后复用”的封装；无首次预发free credit。

| 核 / 局部依赖方向             | 同方向逻辑slot上界 | 保护对象                                        |
| ----------------------------- | -----------------: | ----------------------------------------------- |
| AIV MTE2_V、V_MTE2            |                各1 | 当前scratch装入与tail清零后的再装入             |
| AIV V_MTE3、MTE3_V、MTE3_MTE2 |                各1 | 结果上传、源UB读完、scratch换用途/新task        |
| AIV V_S、S_V                  |                各1 | indices及标量交接；无后续消费时不残留token      |
| AIV VEC_STORE→VEC_LOAD        |         VF局部屏障 | 叶子递推下一轮看到上一轮结果                    |
| AIC MTE1_M、M_MTE1            |         各2，b=0/1 | pair/P LoadData与MMAD复用，pair/P同bank按序占用 |
| AIC M_FIX、FIX_M              |         各2，b=0/1 | L0C计算与输出结束；U256两个列块顺序复用         |
| AIC FIX_MTE2、MTE2_MTE1       |                各1 | Y、满块公开A写GM后回装L1，每t完成后复用         |
| AIC FIX_MTE1                  |                  1 | 内部A直达L1，按分支记录/等待                    |

这些是新调度的预算，不是直接调用A5 helper后的真实事件清单。A5 helper内有预发credit、不同编号复用；
迁移时须同时改helper与调用方，避免旧wait残留。每方向上界以及跨方向共享限制均待SDK核实。
统一资源顺序为：等待输入ready→取得空闲L0A/B→取得空闲L0C→load/MMAD→Fixpipe→释放L0C及输入槽；
不持有scratch等待将依赖本scratch生产的信号。

#### 2.12.3 首个、连续、尾部与最后pack伪代码

```text
Host:
  validate descriptors/metadata
  if Nwork==0: 按接口约定返回或报错，不launch
  查询1:1能力、可用容量、同步资源；分配C*64KiB user workspace
  launch C groups

AIV(core):
  S0(); 完成所有常量上传
  for p=core; p<Nwork; p+=C:
    decode(chunk,hv0,r,M,H)                    # 两端相同解码
    for j in [0,H):
      读K、可选归一化，保留Khat[j]，上传L1槽f(j)
      有norm则写公开Khat/rstd，复用scratch前等上传结束
    complete MTE3; send K_READY                # 首轮也覆盖S0完成
    对H个hk处理Q，对r个hv处理Γ/β；完成公开写回
    wait KKT_READY
    for t in [0,r):
      S3(t); 等N/叶子上传读完scratch
    send LEAF_READY                            # KKT/W区所有权转给输出阶段
    for t in [0,r):
      S6(t); 等RHS上传读完scratch
    send RHS_READY
    wait PACK_DONE
    for t in [0,r): drain有效M行W/U
    complete all MTE3                          # 归还整pack所有片上槽
  drain本地事件；无额外PACK_DONE等待

AIC(core):
  for p=core; p<Nwork; p+=C:
    decode同一work
    wait K_READY
    for j in [0,H): S2(j); 完成该KKT的Fixpipe
    send KKT_READY
    wait LEAF_READY
    for t in [0,r):
      S4(t); 完成Y写GM/回L1；消费Y-ready
      S5(t); 完成所选A分支的写出/回装；消费A-ready
    wait RHS_READY
    for t in [0,r): S7(t); 完成W/U全部Fixpipe
    send PACK_DONE
    # 可以进入下轮等待K_READY，但不能提前读/改下一轮L1、UB
  drain本地事件；结束
```

这里没有跨pack ping/pong：bank数为1，下一代复用同址前必经PACK_DONE→drain→K_READY。
L0局部b=索引%2的bank回绕需在各helper完成链中等待，与pack bank无关。
每有效pack恰好五发五收；首轮没有“等待上一轮free”，末轮仍有PACK_DONE和drain，不依赖下一轮唤醒。
partial/head tail和token tail只改变r/M，五通道次数保持一致；不为无效t单独发通知。
由于C≤Nwork，每个启动组至少有一个work；host的空输入分支在launch前处理。
固定等待图为K→KKT→LEAF/RHS→DONE，不存在AIC等RHS而AIV先等DONE的循环；
这一逻辑检查不替代实际pipe可见性、事件数量和MSS验收。

### 2.13 数值、布局与实现落点

| 风险点       | A6迁移要求                                                  | 验证对象                                      |
| ------------ | ----------------------------------------------------------- | --------------------------------------------- |
| norm/归约    | FP32累加、eps与BF16 hat边界保持；换VF实现需比较中间量       | Q/K hats、rstd；大值平方溢出、零向量          |
| gate         | 稳定softplus保留；exp(a_log)、cumsum、E(Γ)仍可能溢出        | Γ、E(Γ)，自然/二进制指数两分支                |
| S3 clip      | 保留A5的±50行为用于平台迁移对比，不宣称与未clip标杆严格等价 | 有效下三角差值穿过±50的输入                   |
| mask/padding | 无效位置在高风险运算前替换安全值；有效位置运算语义不变      | M=1/31/32/33/63/64，NaN/Inf分类               |
| 单位三角逆   | 对角为1只证明代数可逆，不证明良态                           | P0/P1、Y、Afp；大beta及raw K/g                |
| FP32 Cube    | 目标MMAD计算模式需要确认，不能由输入dtype推定               | S4/S5输出及误差放大                           |
| RHS驻留      | S6使用S1已经BF16舍入的Khat，而非FP32临时norm结果            | Kbg/Vb；G>1检验后一个hv未读到前一个hv的缩放值 |
| BF16落点     | Ab、Kbg/Vb、最终W/U的cast位置均保持                         | 分阶段双参考比较，区分迁移误差与原数学差距    |
| 完整NZ/ND    | 无双核半片仍要核对C0、转置、stride、tail                    | 坐标编码矩阵逐通路检查，尤其U256列块          |

CPU标杆文件为仓内`tests/atk/chunk_gated_delta_rule_fwd_prepare/scripts/cpu_golden.py`。
其中逆和RHS不完整复现A5的clip/BF16中间舍入；A6不能以“对齐A5”代替CPU语义验收，
也不能修改CPU标杆让差异自动消失。先冻结输入、记录A5中间量，再区分原有差异和A6迁移新增差异。

源码改动清单（均为后续工作，本次仅写文档）：

| 文件/模块                                                    | 必改内容                                                     |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| [kernel入口](../../op_kernel/chunk_gated_delta_rule_fwd_prepare.cpp) | 显式A6分派与MIX 1:1，不让未知架构落入arch35默认分支          |
| [common.h](../../op_kernel/arch35/chunk_gated_delta_rule_fwd_prepare_common.h)的A6对应实现 | core映射、CG/work解码、去AIV1偏移、UB布局、独立五通道；不直接原地改A5 |
| [kernel.h](../../op_kernel/arch35/chunk_gated_delta_rule_fwd_prepare.h)的A6对应实现 | 重写InitOnChip/ProcessAiv/ProcessAic；循环覆盖全部t；K驻留、KKT/W生命周期、当pack drain |
| [datacopy.h](../../op_kernel/arch35/chunk_gated_delta_rule_fwd_prepare_datacopy.h)的A6对应实现 | 单目的端完整tile；ND/NZ及FP32/BF16格式；U256行宽；去双写     |
| [matmul.h](../../op_kernel/arch35/chunk_gated_delta_rule_fwd_prepare_matmul.h)、[vf.h](../../op_kernel/arch35/chunk_gated_delta_rule_fwd_prepare_vf.h)的A6对应实现 | 确认目标指令支持、事件封装、舍入与叶子转置；不继承未消费的A5预发credit |
| [host tiling](../../op_host/chunk_gated_delta_rule_fwd_prepare_tiling.cpp) | A6 CG/Nwork/C、容量门禁、user workspace；验证唯一平台/TilingKey命中 |
| [op注册](../../op_host/chunk_gated_delta_rule_fwd_prepare_def.cpp)、构建配置 | 目标SoC和编译后端按SDK实际标识接入，不猜宏值或工具链参数     |
| ATK与直调                                                    | A6平台接入、真实多轮work覆盖、tail/layout/MSS；现有A5用例数不等于A6已验收 |

### 2.14 后续演进顺序与选择策略

| 优先级 / 候选          | 触发证据                                 | 改动及收益假设                               | 代价、接收条件                                               |
| ---------------------- | ---------------------------------------- | -------------------------------------------- | ------------------------------------------------------------ |
| P0 迁移落地            | 本文方案尚未实现                         | 先打通1:1映射、完整tile、五通道、368 KiB布局 | 编译/布局微验证/精度/MSS通过，建立A6同口径基线               |
| P1 CG=1/2/3/4分域      | 小任务核不满、head尾部负载或Vector串行长 | 减小CG增加work并行；较大CG减少KKT重复        | 比较waves、r利用率、共享组切分；跨work不读取他组hat，不引入跨组等待 |
| P1 S1/S3/S6 Vector融合 | AIC等待Vector，VF/标量占关键路径         | 合并可融合VF、预取V、增加scratch双缓冲       | 完整活跃集重算；数值顺序变化须精度验证；UB空间不是收益证据   |
| P1 W/U直写GM           | drain占比高或唯一AIV忙                   | U256或全部W/U直写，释放UB结果区              | 比较Fixpipe占用与MTE3，唯一writer和tail保障                  |
| P2 Y片上化             | workspace搬运位于关键路径                | 删除每task32 KiB GM往返，可能减少workspace   | 验证FP32格式与具体通路；经UB桥接需与S6地址/pipe隔离          |
| P2 Ab内部始终直写L1    | output_a满块回读占成本                   | 每task少8 KiB GM读                           | 双目的写出需要单独完成事件，尾块内部完整性不变               |
| P2 逐hk/逐t ready      | 聚合通知造成明显空泡                     | KKT一份完成就启动对应S3，RHS一份完成就排S7   | 增加ready/free与引用计数；不能在S2末读前覆盖L1 K             |
| P3 跨pack流水          | 本版pack间排空成为瓶颈                   | 当前S4/S5/S7与下一pack S1重叠                | 必须消除KKT/W冲突、重算L1别名和输出释放，不能仅删PACK_DONE   |
| P3 求逆算法/紧凑L1     | 叶子递推或64×64零块计算主导              | 32×32紧凑块乘、矩阵倍增等                    | 改变运算图/精度传播，单独方案和基线，不能由1:1直接采用       |

CG选择需区分“本pack计算owner”和“公开输出唯一writer”。例如CG=2、G=3会切开一个hk组，
相邻work可能重复计算Khat/KKT，但各work须独立读取原K；公开hat仅由包含`hv%G==0`的work写，
不能让另一work等待该输出。当前CG=3避开这项复杂度。

以§2.1算例、假设64组为例：CG=1/2/3/4时Nwork=264/132/99/66，waves=5/3/2/2。
CG=3对G=2会破坏部分hk共享边界；CG=4虽work更少，也不自动比CG=2快，须比较单组Vector关键路径及核利用率。
候选不改变接口，不能为了较优数字删去V256、varlen或output_a分支。

**跨pack不是现有布局上的免费开关**：若简单增加一整套四task Khat需64 KiB、KKT需64 KiB，
本版尾部只有16 KiB；同时驻留两pack的L1也远超512 KiB。
演进应从“提前drain释放W区”“输出直写GM释放U区”“只预取下一task”“缩小CG或缩短结果驻留”中选择，
为每个重叠组合重新列活跃集，而不是把368 KiB预算乘二或仅按总空闲估算。

性能比较固定设备、SDK、输入、flags、预热、采样和统计方法，以目标kernel的msprof
`op_summary / Task Duration(us)`判断；同时记录AIC/AIV等待、MTE与Fixpipe占比验证收益来源。
每次只改变一个主要变量，先精度/MSS再性能，收益需超过重复测量波动；没有数据时保留候选状态。