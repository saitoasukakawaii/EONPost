"""Compare two EON fluid time series after aligning active nodes and cells."""

import argparse
import json
from pathlib import Path

import numpy as np

from eonpost.model import require
from eonpost.reader import entries, read_frame


def compare(a, b, exact=False):
    left, right = entries(a), entries(b)
    require(len(left) == len(right), "different numbers of frames")
    fields = dict(xyz=1e-12, velocity=1e-11, pressure=1e-8)
    maximum = {}
    first = None
    for a_frame, b_frame in zip(left, right, strict=True):
        require(a_frame.time == b_frame.time, f"timestamps differ {a_frame.time} vs {b_frame.time}")
        x, y = read_frame(a_frame.path), read_frame(b_frame.path)
        if first is None:
            first = x
        first.check(x)
        first.check(y)
        for name, atol in fields.items():
            u, v = getattr(x, name), getattr(y, name)
            if u is None:
                continue
            delta = float(np.max(np.abs(u - v)))
            tolerance = 0.0 if exact else atol
            require(
                delta <= tolerance,
                f"{name} at {a_frame.time} s: max error {delta} exceeds {tolerance}",
            )
            maximum[name] = max(maximum.get(name, 0.0), delta)
    return dict(
        frames=len(left),
        nodes=first.mesh.size,
        cells=first.mesh.n_cells,
        exact=exact,
        maximum_absolute_differences_SI=maximum,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument(
        "--exact", action="store_true", help="Require exact equality of times and nodal values"
    )
    args = p.parse_args()
    print(json.dumps(compare(args.first, args.second, args.exact), allow_nan=False, indent=2))
