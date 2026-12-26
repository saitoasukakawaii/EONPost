"""Compare EONPost reconstructions with independent EONSim vascular logs, in SI.

Run with Python 3.11+ and a case prefix, e.g.
python scripts/verify_native.py case/elastic out/arch
Only contiguous native output steps have the same BE interval convention.
No solver code, result arrays or EONPost Python modules are imported.
"""

import argparse
import csv
import json
import math
from pathlib import Path

# Absolute floors reflect the unit of each column. Very large RRT arises
# when almost cancelling traction vectors give a tiny denominator.
REGIONS = dict(
    volume_m3=1e-16,
    mean_pressure_Pa=1e-8,
    H_positive_m4_s2=1e-16,
    H_negative_m4_s2=1e-16,
    H_absolute_m4_s2=1e-16,
    mean_LNH=1e-10,
    LNH_valid_volume_fraction=1e-10,
)
SECTIONS = dict(
    area_m2=1e-15,
    mean_pressure_Pa=1e-8,
    Q_spatial_m3_s=1e-15,
    Q_relative_BE_m3_s=1e-15,
    swept_volume_m3=1e-16,
    centroid_x_m=1e-13,
    centroid_y_m=1e-13,
    centroid_z_m=1e-13,
)
WALL = dict(
    region=0,
    area0_m2=1e-16,
    area_m2=1e-16,
    WSS_x_Pa=1e-12,
    WSS_y_Pa=1e-12,
    WSS_z_Pa=1e-12,
    WSS_edge_Pa=1e-12,
    WSS_cross_Pa=1e-12,
    elapsed_s=1e-13,
    TAWSS_Pa=1e-12,
    OSI=1e-11,
    OSI_defined=0,
    RRT_Pa_inv=1e-7,
    RRT_finite=0,
    RRT_divergent=0,
)


def ensure(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(paths, label):
    data = {}
    for file in paths:
        with file.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                t = float(row["time_s"])
                ensure(math.isfinite(t), "nonfinite time")
                key = (
                    round(t, 12),
                    int(row[label])
                    if label
                    else tuple(sorted(int(row["node_" + c]) for c in "abc")),
                )
                ensure(key not in data, f"duplicate {key} in {file.name}")
                data[key] = row
    ensure(data, "no records")
    return data


def compare(reference, actual, columns, times, *, intervals=False):
    expected = {key for key in reference if key[0] in times}
    ensure(
        set(actual) == expected and {key[0] for key in actual} == times,
        "time or entity identities differ",
    )
    first = min(times)
    if intervals:
        native_times = {k[0] for k in reference if first <= k[0] <= max(times)}
        ensure(
            native_times == times,
            "nonconsecutive section snapshots, BE and sweep need adjacent records",
        )
    report = {}
    for field, floor in columns.items():
        relative = 1e-8 if field == "RRT_Pa_inv" else (1e-12 if floor else 0)
        metric = dict(
            atol=floor,
            rtol=relative,
            compared=0,
            undefined=0,
            max_absolute_error=0.0,
            max_tolerance_fraction=0.0,
        )
        for key, row in actual.items():
            text = row[field]
            if intervals and field in ("Q_relative_BE_m3_s", "swept_volume_m3") and key[0] == first:
                ensure(text == "", f"unexpected prior interval at {key}")
                continue
            native = reference[key][field]
            if not text or not native:
                ensure(text == native, f"{field} definedness differs at {key}")
                metric["undefined"] += 1
                continue
            x, y = float(native), float(text)
            error = abs(x - y)
            limit = floor + relative * abs(x)
            ensure(
                math.isfinite(x) and math.isfinite(y) and error <= limit,
                f"{field} at {key}: native {x!r}, EONPost {y!r}, allowed {limit!r}",
            )
            metric["compared"] += 1
            metric["max_absolute_error"] = max(metric["max_absolute_error"], error)
            metric["max_tolerance_fraction"] = max(
                metric["max_tolerance_fraction"], error / limit if limit else 0.0
            )
            if field == "RRT_Pa_inv" and x:
                metric["max_relative_error"] = max(
                    metric.get("max_relative_error", 0.0), error / abs(x)
                )
        ensure(metric["compared"] + metric["undefined"] > 0, f"nothing compared for {field}")
        report[field] = metric
    return dict(rows=len(actual), columns=report)


def verify(stem, out):
    stem, out = Path(stem), Path(out)

    def files(suffix):
        return [stem.with_name(stem.name + suffix)]

    with (out / "history.csv").open(encoding="utf-8", newline="") as f:
        t = [round(float(r["time_s"]), 12) for r in csv.DictReader(f)]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    ensure(
        len(t) == summary["frames"] and len(t) > 1 and t == sorted(set(t)), "invalid time series"
    )
    ensure(
        t[0] == round(summary["first_s"], 12) and t[-1] == round(summary["last_s"], 12),
        "analysis endpoints differ",
    )
    wall = rows([out / "wall.csv"], None)
    ensure(len(wall) == summary["wall"]["faces"], "incomplete wall")
    return dict(
        frames=len(t),
        first_s=t[0],
        last_s=t[-1],
        regions=compare(
            rows(files("_vascular.csv"), "region"),
            rows([out / "regions.csv"], "region"),
            REGIONS,
            set(t),
        ),
        sections=compare(
            rows(files("_sections.csv"), "section"),
            rows([out / "sections.csv"], "section"),
            SECTIONS,
            set(t),
            intervals=True,
        ),
        wall=compare(
            rows(sorted(stem.parent.glob(stem.name + "_wall_rank*.csv")), None), wall, WALL, {t[-1]}
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case_prefix", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(json.dumps(verify(args.case_prefix, args.output), indent=2, allow_nan=False))
