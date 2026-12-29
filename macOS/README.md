# EONPost 桌面版

使用 SwiftUI、AppKit 和 WebKit。计算由隔离的 Python 子进程执行，与 `eonpost analyze` 共用同一套代码。窗口内可以旋转和缩放结果、读点值、导出曲线和图片，或在浏览器里打开独立报告。应用不需要本地服务器。已在 Apple Silicon 测试，构建目标为 macOS 14 及以上。

![EONPost 的分析参数和内置合成弯管](../docs/desktop.png)

## 使用

1. 启动后可直接看四拍脉动弯管。用 ⌘D 重新载入，用 ⌘O 选择流体 PVD、PVTU、VTU、EON XDMF、已有结果的 EON JSON 或 `.eoncase`。
2. 确认节点数、帧数、时间和单位。应用先展示首帧预览。载入完整时序后才有统计量。参数栏会读取匹配的算例配置作为建议，所有分析参数均可在运行前调整。
3. 周期留空表示对整个时窗做统计。需要按相位分解时填写正周期并选取至少两拍。SPOD 分段长度以帧计，指定的频率以 Hz 计。对已识别且至少三拍的均匀序列，默认建议用两拍作为一个频谱段。DMD 可选择基准、秩上限与连续帧数。连续帧数设为 1 即普通 DMD。关于如何判断拟合质量可参看[对照实验](../docs/dmd.md)。
4. 可以勾选“读回原始快照复核”，应用会在保存前再次读取原始数据，详细误差见报告的“计算说明”。用 ⌘R 选择保存位置。程序会在其中创建独立结果目录。不要把完整结果写到应用包内。处理中可以取消，原报告保持可用。
5. 若勾选 EONStudio，可在其客户端打开结果目录中的 `studio/result.eonview`。完整三维时序可用 ParaView 查看。应用内置的样例与首帧预览可在浏览器中打开，预览文件只保留到切换数据、分析成功或退出程序。

应用不会运行求解器。工作台显示的是当前已载入的报告，调整左侧参数后需再次运行，才能将新参数作用于快照。单帧文件不提供相位、POD 或剪切时间积分。

勾选“POD 留出检验”会另用前段建立基底。有周期时按完整心拍留出，无周期时按末尾帧数留出。在报告的“POD 检验”页查看投影误差和逐阶对比曲线。详见[检验方法](../docs/pod-holdout.md)。

在“固定空间探针”展开区每行输入一个坐标，三个分量用空格或逗号隔开，单位为米。可选填 Welch 分段长度。固定点离开流体域时，报告显示缺口。参见[采样与频谱](../docs/probes.md)。

## 构建

安装 Xcode Command Line Tools 或 Xcode，需 Swift 6 编译器。下列命令均在仓库根目录运行。输出目录里不能已有同名应用。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
bash macOS/build.sh build/desktop
open build/desktop/EONPost.app
```

默认构建将项目代码和样例打入应用，运行时继续使用构建时的虚拟环境。可用 `EONPOST_PYTHON` 指向其他环境的 Python 可执行文件。移动或删除虚拟环境后应重建。

### 本机独立包

独立模式要求 uv 管理的可重定位 CPython 和当前系统对应的二进制依赖包。构建会复制解释器、标准库与依赖，包括 VTK 和各包随附的许可文件。完成后应用不依赖原虚拟环境。保留足够空间，Apple Silicon 构建约 0.8 GB。

```bash
uv python install 3.12
uv venv --managed-python --python 3.12 build/runtime
EONPOST_PYTHON="$PWD/build/runtime/bin/python" bash macOS/build.sh build/standalone --standalone
bash macOS/check.sh build/standalone/EONPost.app build/acceptance
```

两种构建均使用临时本地签名，未做 Developer ID 签名或公证。独立构建用于本机开发及复核，分发前需要单独核对依赖许可、运行环境、签名和公证。Git 仓库不包含解释器、运行环境或实际算例。

### 验收

`macOS/check.sh` 编译与应用相同的 SwiftUI 工作台和 WebKit 控制器，读取待测包中的样例，实际调用该包的 Python 运行相位 POD、检查模态秩、输出 PNG 和时间系数 CSV，在下一次运行中发出取消信号，最后检查另一次加载的首帧。它使用离屏窗口和非持久 WebKit 会话，测试输出写入传入的新目录。可选的第三参数为本机已有的多帧结果文件或 EON 算例。
