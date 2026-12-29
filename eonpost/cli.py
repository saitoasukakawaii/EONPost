"""Command line interface. Computations run without a display or OpenGL context."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _window(p):
    p.add_argument(
        "source", type=Path, help="流体 .pvd / .pvtu / .vtu / EON .xdmf / .eoncase / .json"
    )
    p.add_argument("--start", type=float, help="起始时间，秒（含）")
    p.add_argument("--end", type=float, help="截止时间，秒（含）")
    p.add_argument("--stride", type=int, default=1, help="快照步幅")
    p.add_argument("--velocity", default="velocity", help="三分量节点速度字段名")
    p.add_argument("--pressure", default="pressure", help="节点压力字段名")


def parser():
    p = argparse.ArgumentParser(prog="eonpost", description="EON 流场后处理 · 输入输出采用 SI 单位")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="action", required=True)
    demo = sub.add_parser("demo", help="生成四拍弯管合成场并完成端到端检验")
    demo.add_argument("-o", "--output", type=Path, required=True, help="新建或空目录")
    bench = sub.add_parser("benchmark", help="用 Taylor–Green 解析衰减涡做网格收敛检验")
    bench.add_argument("-o", "--output", type=Path, required=True, help="新建或空目录")
    bench.add_argument("--levels", type=int, nargs="+", default=[8, 16, 32], help="每方向分段数")
    bench.add_argument(
        "--no-report", action="store_false", dest="report", help="跳过最细网格的离线报告"
    )
    verify = sub.add_parser("verify", help="只读复核已导出的统计量、壁面量和模态")
    verify.add_argument("source", type=Path, help="包含 summary.json 的结果目录")
    verify.add_argument("--against", type=Path, help="读入原始流场，独立核对均值、协方差和模态重构")
    q = sub.add_parser("inspect", help="核对输入格式、活跃节点、场和时刻")
    _window(q)
    q.add_argument("--all", action="store_true", help="逐帧检查拓扑、参考坐标及单元几何")
    q.add_argument(
        "--suggest", action="store_true", help="读取同算例的物性、周期、壁面和区域配置建议"
    )
    a = sub.add_parser("analyze", help="生成瞬时场、统计量、POD、频谱与离线报告")
    _window(a)
    a.add_argument("-o", "--output", type=Path, required=True, help="新建或空结果目录")
    a.add_argument("--name", help="报告标题")
    a.add_argument("--density", type=float, help="恒定密度，kg/m³")
    a.add_argument("--viscosity", type=float, help="恒定动力黏度，Pa·s")
    a.add_argument("--reference-speed", type=float, help="强度分母，m/s，默认用局部平均速度模")
    a.add_argument("--speed-floor", type=float, default=1.0e-12, help="强度分母下限，m/s")
    a.add_argument("--period", type=float, help="已知周期，秒，要求至少两拍且相位一一匹配")
    a.add_argument(
        "--weighting",
        choices=["trapezoid", "uniform"],
        default="trapezoid",
        help="时间权重，默认梯形积分，指定周期则首尾环接",
    )
    a.add_argument(
        "--phase-fields", action="store_true", help="输出逐相位均值、残差协方差与能量序列"
    )
    a.add_argument("--budget", action="store_true", help="Tet4 参考域波动生产与耗散")
    a.add_argument(
        "--center",
        choices=["time", "phase"],
        default="time",
        help="POD 与 SPOD 减去时间均值或各相位均值",
    )
    a.add_argument("--modes", type=int, default=6, help="保留 POD 阶数，0 仅关闭 POD")
    holdout = a.add_mutually_exclusive_group()
    holdout.add_argument(
        "--pod-holdout-cycles",
        type=int,
        default=0,
        metavar="N",
        help="另用前段训练 POD，留出最后 N 个完整周期检验投影误差",
    )
    holdout.add_argument(
        "--pod-holdout-frames",
        type=int,
        default=0,
        metavar="N",
        help="未指定周期时，留出最后 N 帧检验 POD 投影误差",
    )
    a.add_argument("--lumped", action="store_true", help="使用行和集总质量，默认一致质量")
    a.add_argument("--spod", type=int, metavar="LENGTH", help="SPOD 和 Welch 每段样本数")
    a.add_argument("--frequency", type=float, help="导出最邻近频点的 SPOD 模态，Hz")
    a.add_argument("--dmd", type=int, metavar="RANK", help="启用精确 DMD，限制输入快照的数值秩")
    a.add_argument("--dmd-delays", type=int, default=1, help="连续快照组成的状态长度，1 为普通 DMD")
    a.add_argument(
        "--dmd-center",
        choices=("raw", "time", "phase"),
        default="raw",
        help="DMD 基准，默认使用原始速度",
    )
    a.add_argument(
        "--tile-mb", type=float, default=256, help="分块计算的目标工作区 MiB，非总内存上限"
    )
    a.add_argument("--series", action="store_true", help="输出所有瞬时量的 PVD 序列")
    a.add_argument("--reconstruct", action="store_true", help="输出 POD 重构速度和残差的 PVD 序列")
    a.add_argument("--vascular-map", help="EON 的 V/S 四面体和定向截面映射")
    a.add_argument(
        "--wall-faces",
        nargs="+",
        default=(),
        metavar="CSV",
        help="壁面 CSV，使用 node_a/b/c 与 region",
    )
    a.add_argument("--wall-start", type=float, help="开始计算壁面统计量的物理时刻，秒")
    a.add_argument(
        "--probe",
        dest="probes",
        action="append",
        nargs=3,
        type=float,
        metavar=("X", "Y", "Z"),
        help="固定位置探针，米，可重复",
    )
    a.add_argument(
        "--probe-welch",
        type=int,
        metavar="LENGTH",
        help="固定探针 Welch 谱的分段帧数，需等时间间隔和至少两段",
    )
    a.add_argument("--studio", action="store_true", help="同时输出 EONStudio 的 result.eonview")
    a.add_argument("--no-report", action="store_false", dest="report", help="仅生成数值结果")
    a.add_argument("--verify", action="store_true", help="发布前逐帧读回原始快照，核对导出数据")
    a.add_argument("--progress", action="store_true", help="在标准错误流显示进度")
    a.add_argument(
        "--use-case", action="store_true", help="用已匹配的算例配置补齐物性、周期和血管数据"
    )
    e = sub.add_parser("extract", help="对 VTU / PVTU 做 VTK 剖切、等值面、阈值、采样线或流线")
    e.add_argument("source", type=Path)
    e.add_argument(
        "operation", choices=("slice", "clip", "line", "streamlines", "contour", "threshold")
    )
    e.add_argument("-o", "--output", type=Path, required=True)
    e.add_argument("--origin", nargs=3, type=float)
    e.add_argument("--normal", nargs=3, type=float)
    e.add_argument(
        "--all-components", action="store_true", help="对平面上全部连通分量积分，默认取最近的一个"
    )
    e.add_argument("--end", nargs=3, type=float)
    e.add_argument("--samples", type=int, default=101)
    e.add_argument("--seed", dest="seeds", nargs=3, type=float, action="append")
    e.add_argument("--field")
    e.add_argument("--value", type=float)
    v = sub.add_parser("view", help="用 PyVista 查看体网格或 VTP 表面")
    v.add_argument("source", type=Path)
    v.add_argument("--field")
    v.add_argument("--slice", choices=("x", "y", "z"))
    v.add_argument("--screenshot", type=Path, help="离屏输出 PNG")
    return p


def _load(path):
    from .model import require
    from .reader import read_frame

    if path.suffix.lower() in (".pvtu", ".xdmf"):
        return read_frame(path).grid()
    require(path.suffix.lower() in (".vtu", ".vtp"), "select a VTU, VTP, EON XDMF or PVTU snapshot")
    import pyvista as pv

    grid = pv.read(path)
    if (
        path.suffix.lower() == ".vtu"
        and "owner" in grid.point_data
        and "velocity" in grid.point_data
    ):
        return read_frame(path).grid()
    return grid


def main(argv=None):
    p = parser()
    args = vars(p.parse_args(argv))
    # Help and version queries should be immediate on a fresh installation.
    import numpy as np

    from .model import require
    from .output import destination, dump
    from .workflow import Options, inspect, run

    action, source, output = args.pop("action"), args.pop("source", None), args.pop("output", None)
    try:
        if action == "demo":
            from .demo import generate

            with destination(output) as root:
                case = root / "input"
                truth = generate(case)
                options = Options(
                    period=truth["period_s"],
                    density=truth["density"],
                    viscosity=truth["viscosity"],
                    vascular_map=str(case / "vascular.map"),
                    wall_faces=(str(case / "wall_faces.csv"),),
                    budget=True,
                    pod_holdout_cycles=1,
                    probes=((0.0, 0.0, 0.033), (0.003, 0.0, 0.032)),
                    probe_welch=2 * truth["phases"],
                    spod=2 * truth["phases"],
                    dmd=12,
                    dmd_delays=4,
                    verify=True,
                    studio=True,
                    phase_fields=True,
                    name="脉动弯管 · 合成验证",
                )
                summary = run(case / truth["source"], root / "analysis", options)
                require(
                    summary["pod"]["rank"] == truth["pod_rank"], "unexpected synthetic POD rank"
                )
                require(
                    summary["pod_holdout"]["test_relative_error"] < 1e-10,
                    "synthetic final cycle should lie in the training POD subspace",
                )
                result = dict(
                    report=str(output / "analysis/report.html"),
                    case=truth,
                    pod=summary["pod"],
                    pod_holdout=summary["pod_holdout"],
                )
        elif action == "benchmark":
            from .benchmark import benchmark

            result = benchmark(output, **args)
        elif action == "verify":
            from .verify import verify

            result = verify(source, **args)
        elif action == "inspect":
            check_all = args.pop("all")
            suggest = args.pop("suggest")
            result = inspect(source, Options(**args), check_all=check_all, suggest=suggest)
        elif action == "analyze":
            verbose = args.pop("progress")
            use_case = args.pop("use_case")

            def progress(value, text):
                if verbose:
                    print(f"{value:.3f} {text}", file=sys.stderr, flush=True)

            args["probes"] = tuple(args["probes"] or ())
            if use_case:
                hints = inspect(source, Options(**args), suggest=True)["suggestions"]
                for message in hints["messages"]:
                    print(message, file=sys.stderr)
                for key in ("density", "viscosity", "period", "vascular_map"):
                    if args[key] is None:
                        args[key] = hints[key]
                if not args["wall_faces"] and args["viscosity"] is not None:
                    args["wall_faces"] = hints["wall_faces"]
                    if args["wall_start"] is None:
                        args["wall_start"] = hints["wall_start"]
                source = Path(hints["source"])
            args["wall_faces"] = tuple(args["wall_faces"])
            summary = run(source, output, Options(**args), progress=progress)
            result = dict(
                output=str(output),
                frames=summary["frames"],
                **{
                    k: summary[k]
                    for k in (
                        "fluctuations",
                        "pod",
                        "pod_holdout",
                        "probes",
                        "spod",
                        "dmd",
                        "verification",
                        "notes",
                    )
                    if k in summary
                },
            )
        elif action == "extract":
            from .query import extract

            with destination(output) as root:
                result = extract(_load(source), root, **args)
                dump(root / "query.json", dict(input=source.name, parameters=args, result=result))
        else:
            from .viewer import show

            show(_load(source), **args)
            return 0
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return 0
    except (ValueError, KeyError, TypeError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
        print(f"eonpost: {exc}", file=sys.stderr)
        return 2
