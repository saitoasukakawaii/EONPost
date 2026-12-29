# EONPost 的数值方法与依据

## 选型与复核路线

目标是在同一组 EON 流体快照上复算求解器的截面、区域与壁面结果，并能独立判断流场中哪些变化被平均、保留或截断。用 VTK 表示几何与数据，用 PyVista 组织过滤器，同时把 EON 的物理约定写成可逐项检验的数值模块。

| 参考 | 采用的做法 | EONPost 负责的内容 |
|---|---|---|
| [VTK XML](https://docs.vtk.org/en/latest/vtk_file_formats/vtkxml_file_format.html) | 用 VTK 直接处理序列化、二进制、压缩和单元类型 | 分别读每个并行分片，根据全局编号、owner 和连通关系还原单一流体域 |
| [ParaView Temporal Statistics](https://www.paraview.org/paraview-docs/latest/python/paraview.simple.session.html) | 支持按快照等权的统计，可用 `--weighting uniform` 交叉检查 | 默认按实际时间做归一化梯形积分，支持重复周期和不等间隔 |
| [PyVista 流线](https://docs.pyvista.org/examples/01-filter/streamlines)与[导数](https://docs.pyvista.org/api/core/_autosummary/pyvista.datasetfilters.compute_derivative) | 调用 VTK 剖切、等值面、点采样、流线与交互渲染 | 在原始单元上计算梯度及积分，保留间断的单元场，避免把显示插值当作物理导数 |
| [VisIt 时间查询](https://visit-sphinx-github-user-manual.readthedocs.io/en/develop/python_scripting/quickrecipes.html) | 同一查询作用于多帧，曲线可复用、可导出 | 输出逐时刻的 SI 数值表，使用节点与区域身份对齐数据 |

所有快照在本机处理。EONPost 无需启动 ParaView 或 VisIt 进程。离线 HTML 内的浏览器渲染只消费 VTK 已生成的几何与显示值，定量结果保存在 CSV、NPZ 和 VTK 数据文件中。

## 1. 网格与瞬时量

输入节点坐标 $x$ 为当前物理坐标。若含 `mesh_displacement`，将 $X=x-d$ 作为公共参考构形。重复分片逐字段核对共享节点，按全局编号排序，只保留体单元实际使用的节点。PVTU 分片顺序约定为 EON 输出时的 MPI 秩顺序。每帧核对编号、拓扑、区域标签和参考坐标。节点无全局编号的串行 VTU 依赖原输入顺序。重网格后需先做独立的空间投影。

对速度向量 $u$ 计算 $G_{ij}=\partial u_i/\partial x_j$。设 $S=(G+G^T)/2$，$\Omega=(G-G^T)/2$，$\omega=\nabla\times u$。定义

$$
Q=\tfrac12(\|\Omega\|_F^2-\|S\|_F^2),\qquad
I_2=Q+\tfrac12(\nabla\cdot u)^2,\qquad
\lambda_2=\mathrm{eig}_{\mathrm{middle}}(S^2+\Omega^2).
$$

散度非零时可分别检查 `Q_s2_inv` 和 `second_invariant_s2_inv`。$\lambda_{ci}$ 取 $G$ 的特征值虚部绝对值最大值。$Q>0$、$\lambda_2<0$、$\lambda_{ci}>0$ 各有适用条件，等值面形状依赖阈值。它们不能直接给出湍流强度。参见 [Jeong 与 Hussain 1995](https://doi.org/10.1017/S0022112095000462) 和 [Chakraborty 等 2005](https://doi.org/10.1017/S0022112005004726)。

- `kinetic_integral_m5_s2` 为 $\int |u|^2/2\,dV$，传入恒密度后输出动能 J。`viscous_loss_W` 是牛顿不可压缩模型的 $\int 2\mu S:S\,dV$。`rms_divergence_s_inv` 按体积计算。
- 螺旋度密度为 $h=u\cdot\omega$。分别积分其正部、负部、有符号值和绝对值。局部归一化螺旋度 $\mathrm{LNH}=h/(|u|\,|\omega|)$ 只在分母非零处有定义，报告有效体积比。
- Tet4 上采用仿射梯度、四点二次精度求积与解析质量矩阵。Hex8、Prism6 和 Pyramid5 使用映射单元的形函数和雅可比，在 4 点一维高斯规则的张量积上积分，棱柱底面用 16 点三角形规则。求积点雅可比必须为正。映射单元上的非线性量先在求积点计算，再取体积平均。符号分割和 LNH 也采用求积近似。
- `extract slice` 的通量以给出的单位法向为正，默认选择距离原点最近的截面三角形所在的连通域。`--all-components` 合计所有分支。`extract line` 和 `--probe` 由 VTK 在当前网格插值。固定探针和跟网格移动的点有不同物理含义。域外探针缺测，不外推。
- 部分统计量只在部分节点或面上有定义。在线、剖面与裁剪结果中，插值点须获得完整的有效权重。等值面与阈值查询先剔除待查标量不完整的单元，以免在零占位周围制造假等值面。`view` 以灰色标记无定义区。读取原始 VTK 时应自行应用配套掩码。

## 2. 时序、相位与湍流统计

`sampling` 产生总和为 1 的权重 $w_t$。普通时窗的梯形权重与相邻半时间间隔之和成正比。指定 `--period` 时，以首帧为相位零点，要求至少两拍、每拍至少两个相位、各拍时间戳逐相位匹配。同一相位的各拍等权。相位取周期环形梯形权重。恰好落在下拍起点的重复端点只参与逐帧和区间量。原始时序包含该端点，因此 `history.csv` 和 `energy.csv` 可以差一行。

沿用 [Reynolds 与 Hussain 的相位分解](https://doi.org/10.1017/S0022112072000679)，记各拍相位均值为 $m_\phi$，有

$$
u_{b\phi}=\bar u+\underbrace{(m_\phi-\bar u)}_{\text{coherent}}+
\underbrace{(u_{b\phi}-m_\phi)}_{\text{residual}}.
$$

协方差用总体二阶矩 $R=\sum_t w_t v_t v_t^T$，不给分母加无偏修正。`total_` 使用整段去均值波动，`residual_` 使用同相位跨拍残差。逐节点验证 $R_\mathrm{total}=R_\mathrm{coherent}+R_\mathrm{residual}$。单独计算相位内差值以保留强脉动之下的小变化。`phase/` 在每个相位内给出该相位的平均速度和条件统计。

| 字段 | 约定 |
|---|---|
| `covariance_m2_s2`、`stress_Pa` | $R$ 和 $-\rho R$。负号对应移至平均动量方程应力一侧的约定。张量按行展平，顺序为 xx, xy, xz, yx, yy, yz, zx, zy, zz |
| `rms_m_s`、`k_m2_s2` | 各分量标准差与 $k=\mathrm{tr}(R)/2$。可选 `energy_density_J_m3` 为 $\rho k$ |
| `intensity` | $\sqrt{2k/3}/U_\mathrm{ref}$，无量纲比值。默认分母为对应均值向量的模，`--reference-speed` 可指定常数。低于或等于 `--speed-floor` 时屏蔽 |
| `anisotropy`、`barycentric` | $b=R/(2k)-I/3$。按特征值从大到小取 $(b_1-b_2,2(b_2-b_3),3b_3+1)$。零波动点用有效掩码排除。参见 [Banerjee 等 2007](https://doi.org/10.1080/14685240701506896) |

`energy.csv` 使用有限元内积直接积分每一帧的向量波动平方。线性插值节点 $k$ 与先插值速度再求平方一般不同。`--budget` 使用 Tet4 的解析二阶积，在参考域计算 $P=-R:\nabla_X m$ 和 $\epsilon=2\nu\langle S'_X:S'_X\rangle$。指定周期时 $m$ 随相位变化，波动为跨拍残差，耗散需同时提供 $\mu,\rho$。单独输出的 `reference_fluctuation_strain_sq_s2_inv` 为 $2\langle S'_X:S'_X\rangle$。动网格情况下这些值不构成包含全部输运及几何项的 ALE 动能平衡。

存在压力时，按同一时间权重输出节点均压和压力波动 RMS。相位分解满足总方差等于相干方差加跨拍残差方差。压力的 RMS 本身不能直接相加。压力未参与速度 POD、SPOD 或 DMD。

`cycles.csv` 逐拍报告累计算法的变化。对每个相位，用新样本减去既有相位均值，得到差向量 $d_n$。加入第 $n$ 拍时，均值增加 $d_n/n$，中心平方和增加 $(n-1) / n$ 乘以差向量的质量范数平方。用累计至最后一拍的结果与全体样本直接估计逐相位对照。首拍缺少跨拍观测，残差能和拍间差均留空。`phases.csv` 列出以首帧为零点的每个相位、权重和三种参考体积平均波动能。相邻两拍接近并不保证整个累计均值稳定。

同一张 `cycles.csv` 中，`cycles=n` 表示取前 n 拍或后 n 拍。前者以 `through_s` 结束，后者从 `trailing_from_s` 开始，对应 `trailing_residual_k_m2_s2`。从末拍向前独立累计，拍内相位顺序不变，避免用很大的启动分量相减去估计一个很小的末段残差。对只有两拍的时窗，残差能恰为相邻速度差 RMS 的平方除以 8，因为各拍偏离均值的幅度等于两拍之差的一半。

当总拍数 $N ≥ 4$ 时，选取首尾各 $\lfloor N/2\rfloor$ 拍，分别求相位均值和残差能，报告在 `fluctuations.equal_windows`。`phases.csv` 同时给出这两段在各相位的残差能。奇数拍只在该对照中跳过中间一拍。取等长且相位网格相同的两段，使样本数和分母一致。没有预设收敛阈值，也不自动丢弃任何启动拍。

**解读限制**　相邻周期的体积加权速度差给出启动过程的线索。残差还可能包含采样、运动、离散、边界驱动等影响。应当比较多个时窗、网格和步长，另检验独立样本数与统计收敛。参见 [主动脉相位平均及收敛研究](https://doi.org/10.3389/fbioe.2022.836611)。没有足够周期时只报告整段统计，不从低频快照补算未解析的湍动能。

## 3. 加权快照 POD

依据 [Sirovich 1987](https://doi.org/10.1090/qam/910462)、[Taira 等的综述](https://arxiv.org/abs/1702.01453)与[有限元 POD 的加权处理](https://pure.mpg.de/pubman/item/item_3265128_4/component/file_3279117/graessle_3265128.pdf?mode=download)。令 $F$ 的列为减去相应均值的速度快照，$M$ 为参考网格一致质量矩阵与 $I_3$ 的张量积，$W=\mathrm{diag}(w_t)$。

$$
G=F^T M F,\qquad W^{1/2}G W^{1/2}V=V\Lambda,\qquad
\Phi=F W^{1/2}V\Lambda^{-1/2}.
$$

Tet4 单元标量矩阵 $M^e_{ij}=V_e(1+\delta_{ij})/20$。`--lumped` 取行和对角近似。默认对全部快照去时间均值，`--center phase` 切换到相位内残差。特征值单位为 m⁵/s²，乘 $\rho/2$ 得对应的平均波动能 J。空间模态单位 m⁻³ᐟ²，报告的模态 RMS 场为 $\sqrt{\lambda_j}\,|\phi_j|$。系数 $a_{tj}=\phi_j^TMF_t$ 是物理快照投影，不含额外的时间权重。

特征值小于等于 $8T\,\epsilon_\mathrm{mach}\lambda_1$ 时舍弃。保留子空间再做质量正交化与小规模特征分解。最大绝对分量定正号，重特征值对应的基仍不唯一。检查正交性、谱迹与时域积分，另在物理场上直接计算重构误差。零方差数据返回零阶和空的能量表。空间分块只限制临时工作区，速度磁盘缓存约为 $24NT$ 字节，有压力场时另需 $8NT$ 字节，时间 Gram 矩阵占 $8T^2$ 字节，特征求解和空间模态另需内存。

从 `pod.npz` 恢复第 `i` 帧前 `k` 阶近似时，按 `node_ids` 对齐原场。相位均值存于同目录的 `phase_mean.npy`。

```python
from pathlib import Path
import numpy as np

folder = Path("out/demo/analysis")
i, k = 2, 2
with np.load(folder / "pod.npz", allow_pickle=False) as p:
    mean = p["mean_velocity_m_s"]
    if p["center"].item() == "phase":
        mean = np.load(folder / "phase_mean.npy", mmap_mode="r")[i % p["phases"].item()]
    u = mean + np.einsum("j,jni->ni", p["coefficients"][i, :k], p["modes"][:k])
```

训练窗以外的表示能力可用[后续周期投影检验](pod-holdout.md)评估。训练和检验各自计算时间积分权重，检验只使用训练均值与训练基底。

## 4. Welch 与 SPOD

参考 [Towne 等 2018](https://arxiv.org/abs/1708.04393)、[Schmidt 与 Colonius 2020](https://doi.org/10.2514/1.J058809) 和 [SciPy Welch](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html)。严格要求均匀采样，不补帧。使用周期 Hann 窗 $h$、长度 $L$、重叠 $\lfloor L/2\rfloor$，至少两个完整分段。先减去 POD 选用的基准，各段不再单独去趋势。尾部不足一段的样本未纳入该段。分辨率为 $1/(L\Delta t)$。

每个频率的各段未归一化 DFT 作为 $Z_f$ 的列，对 $Z_f^*MZ_f$ 乘以 $c_f\Delta t/(B\sum h^2)$ 后求谱，$B$ 为段数。直流和偶数窗 Nyquist 点取 $c_f=1$，其余单边点取 2。对原始速度分块做 FFT，以免时间 Gram 矩阵的相消掩盖微弱频率。对所有频点的谱迹积分，与同一分段、同一平方窗加权的时域方差验证 Parseval 恒等式。该值与普通时窗 POD 方差不一定相等。

`spod.csv` 保留全谱，`analysis.vtu` 在选定频点输出最多三阶复模态的实部、虚部和向量模。选频为最近离散频点。默认在非零频率中找第一阶功率最大的频点。没有可辨识功率时不输出虚构模态。重叠分段并非独立样本，强驱动周期、明显过渡过程和少量分段下只应作描述性谱分析。

指定 `--modes 0 --spod L` 时，时域校验来自直接积分的每帧能量，无需形成全时域 POD 相关矩阵。仍需要频点数乘分段数平方规模的复互谱矩阵。没有 POD 系数时不生成 `coefficient_psd.csv`。

## 5. 精确 DMD 和延迟状态

[方法、重构算例和秩敏感性](dmd.md)给出普通及延迟 DMD 的计算约定、复模态与幅值的恢复方式。DMD 单独选择中心化策略。短时序上的增长率和拟合残差不宜外推。

## 6. 血管截面与剪切

`vascular.map` 每行 `V a b c d region` 标识一个四面体。`S a b c d section` 取面 `abc` 和内侧对顶点 `d`，法向背离 `d`。逐面用当前面积向量 $A$ 与节点平均速度计算通量，压力按面积加权。后向差分网格速度由两帧坐标之差除以时间间隔给出。$Q_\mathrm{rel}=Q_\mathrm{spatial}-Q_\mathrm{mesh}$。若顶点线性移动，面积向量为时间二次式，扫掠体积为 $(A_0+4A_{1/2}+A_1)\cdot\overline{\Delta x}/6$。首帧无上一时刻，区间量留空。

给定外法向 $n$，牵引采用 $\tau=(I-nn^T)\mu(G+G^T)n$。逐帧投影到按全局编号排序的第一条材料边及其面内正交方向。用梯形规则分别积累幅值 $A_\tau=\int|\tau|\,dt$ 和该基底下的向量 $J=\int\tau\,dt$。起点若落在区间内，先线性插值端点牵引。采用[壁面剪切指标定义](https://pmc.ncbi.nlm.nih.gov/articles/PMC6817414/)计算

$$
\mathrm{TAWSS}=A_\tau/T,\qquad
\mathrm{OSI}=\tfrac12(1-|J|/A_\tau),\qquad
\mathrm{RRT}=T/|J|.
$$

零幅值时 OSI 和 RRT 未定义。存在剪切但净积分为零时 OSI 为 0.5，RRT 标记发散。RRT 单位为 Pa⁻¹，不代表示踪粒子的实际停留秒数。数值接近抵消时需同时查看有效性、TAWSS 及 OSI。CSV 未定义项留空，VTK 的零占位必须与掩码一起读取。汇总使用参考面积和各量自己的有效区域。
