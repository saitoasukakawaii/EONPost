# DMD 的计算约定与秩敏感性

普通 DMD 研究连续快照能否用同一个线性算子描述。延迟 DMD 把相邻多帧作为一次观测，可以分离在同一空间方向上叠加的多个频率。它们回答的问题和最大化能量捕获的 POD 不同。依据包括 [Tu 等的精确 DMD 算法 2](https://arxiv.org/abs/1312.0041)、[Arbabi 与 Mezić 的 Hankel 方法](https://arxiv.org/abs/1611.06664)及[Jovanović 等的全时窗幅值拟合](https://doi.org/10.1063/1.4863670)。这里使用没有稀疏惩罚的复数最小二乘。

## 复现实验

```bash
eonpost demo -o out/demo
eonpost analyze out/demo/input/bend/bend.pvd --modes 0 --period .8 \
  --dmd 12 --dmd-delays 1 -o out/dmd-plain
eonpost analyze out/demo/input/bend/bend.pvd --modes 0 --period .8 \
  --dmd 12 --dmd-delays 4 -o out/dmd-delay
```

样例总计 97 帧。周期统计剔除重复终点后有 96 个样本，取等间隔的相邻列配对，不额外构造末帧到首帧的配对。`--dmd` 控制输入秩上限，`--dmd-delays` 是每个状态包含的帧数，包括第一帧。两项默认基准为原始速度。`--dmd-center time` 减去采样计划确定的时间均值，`--dmd-center phase` 减去同相位均值，和 POD 的基准独立。

| 同一弯管，秩上限 12 | 普通 DMD | 4 帧延迟 DMD |
|---|---:|---:|
| 实际输入秩 | 3 | 9 |
| 状态对数 | 95 | 92 |
| 按系数 RMS 排序的首个正频率 | 0.64874 Hz | 1.25000 Hz |
| 单步相对误差 | 10.410% | 0.02761% |
| 全时窗相对误差 | 99.372% | 1.6808% |

弯管中轴向分布同时携带常量、1.25 Hz 基频和 2.5 Hz 谐波，偏流隔拍换号。仅用一帧的三个独立空间方向不能完整表示这些时间行为。四帧延迟恢复了前述两个频率，仍留有拟合误差。测试中还用只有一个空间方向、两个已知正频率外加常量的信号验证频率恢复。随机输入与显式堆叠的质量加权 SVD 比较，见 [test_dmd.py](../tests/test_dmd.py)。

## 计算细节

等间隔样本为 $u_0,\ldots,u_{T-1}$。取 $d$ 个延迟，构造 $h_j=(u_j,\ldots,u_{j+d-1})$，相邻状态形成 $X=[h_0,\ldots,h_{T-d-1}]$ 和 $Y=[h_1,\ldots,h_{T-d}]$。状态空间质量内积 $M_d=\mathrm{diag}(M,\ldots,M)/d$，每一对等权。延迟状态 Gram 矩阵由原始速度 Gram 矩阵的错位方块求平均，无需复制 $d$ 份流场。每一延迟块分别参与重正交化、坐标投影和全空间特征方程检验。

在截断的质量正交基 $U$ 上，令

$$
C=U^*M_d X,\quad B=YC^+,\quad \widetilde A=U^*M_d B,\quad
\widetilde A w_j=\lambda_j w_j .
$$

取 $B w_j$ 的首个物理块作为空间模态，按原始 $M$ 归一化并固定复相位。整体缩放由拟合幅值吸收。只保留能定义对数的数值非零特征值。频率 $f_j=\arg(\lambda_j)/(2\pi\Delta t)$，增长率 $\sigma_j=\log|\lambda_j|/\Delta t$。频率带符号，复共轭对同时输出。Nyquist 点的符号没有独立方向意义。负增长率表示这段记录上的指数衰减。

拟合形式为 $\widehat u_i=\sum_j a_{ij}\phi_j$，其中 $a_{ij}=b_j\lambda_j^i$。用全部原始样本最小化 $\sum_i\|\widehat u_i-u_i\|_M^2$。数值实现把每个时间向量缩放至最大模为 1，避免直接对快速增长的特征值求高次幂。正规矩阵为时间 Gram 和空间 Gram 的逐项乘积，保留不同模态之间的交叉项。若秩不足会报告 `amplitude_rank`，此时各个幅值不唯一。系数 RMS 是排序指标，不等于正交能量份额。

- `one_step_relative_error` 将 $BC$ 的**最后一块**与对应的下一帧比较。历史重叠部分不计入误差。使用拟合期内已知的前序观测。
- `fit_relative_error` 用拟合的指数序列与全部物理速度比较。分母为同一基准下全时窗的质量范数。
- `eigen_residual` 检验增广空间特征方程。它很小只说明特征问题解得好。仍需另查两类速度误差。
- 报告中的单模态速度为 $\mathrm{Re}(a_{ij}\phi_j)$，不额外乘 2。需要一个完整共轭对的物理贡献时，应将两项相加。

以下示例从数值文件恢复第 3 个观测的拟合速度。`time` 和 `phase` 分别加回对应的基准速度。

```python
from pathlib import Path
import numpy as np

root = Path("out/dmd-delay")
i = 2
with np.load(root / "dmd.npz", allow_pickle=False) as d:
    fit = np.einsum("j,jni->ni", d["coefficients"][i], d["modes"]).real
    if d["center"].item() == "phase":
        fit += np.load(root / "phase_mean.npy", mmap_mode="r")[i % d["phases"].item()]
    elif d["center"].item() == "time":
        fit += d["mean_velocity_m_s"]
```

## 弓部算例敏感性

采用[本地弓部复核时窗](validation.md#与-eonsim-求解器逐项比较)，160 个样本，间隔 0.02 s，原始速度，一致质量。列出不同秩与状态长度的实际结果。

| 秩 | 每状态帧数 | 单步误差 | 全时窗误差 | 首个正频率 Hz | 对应增长率 s⁻¹ |
|---:|---:|---:|---:|---:|---:|
| 12 | 1 | 4.336% | 41.868% | 1.28459 | −0.41456 |
| 40 | 1 | 1.697% | 3.838% | 1.24946 | 0.00816 |
| 12 | 8 | 4.761% | 43.094% | 1.24551 | −0.61517 |
| 40 | 20 | 0.644% | 0.997% | 1.24984 | −0.00230 |
| 48 | 20 | 0.292% | 0.601% | 1.25003 | −0.00007 |

增加状态长度不保证降低误差，频率接近驱动频率也不保证增长率可靠。以上均为样本内诊断。预测能力、线性稳定性或 Koopman 特征函数收敛需要独立证据。
