"""Check whether published density and area summaries recover integer counts.

No observations are corrected. Compatibility with a ratio of small integers
does not identify the missing number of underlying sampling/aggregation rows.
"""

import argparse
import csv
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

import numpy as np

from pixel_sis.observations import RegionalObservations


def record_key(row):
    label = row["daughter"] if row["daughter"] in ("SNc", "SNr") else row["parent"]
    return "".join(row["mouse"].split()), row["side"], label


def product_interval(density, area):
    """Product interval assuming rounding to each final printed decimal place."""
    d, a = Decimal(density), Decimal(area)
    dd = Decimal("0.5") * Decimal(10) ** d.as_tuple().exponent
    da = Decimal("0.5") * Decimal(10) ** a.as_tuple().exponent
    lo = max(Decimal(0), d - dd) * max(Decimal(0), a - da) / Decimal(1e6)
    hi = (d + dd) * (a + da) / Decimal(1e6)
    return float(d * a / Decimal(1e6)), float(lo), float(hi)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--maximum-multiplier", type=int, default=256)
    a = p.parse_args()
    if a.maximum_multiplier < 1:
        p.error("Multiplier must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    raw, areas, hashes = {}, {}, []
    for directory, destination in [("raw_pathology", raw), ("region_areas", areas)]:
        for path in sorted((a.data / directory).glob("*.csv")):
            hashes.append(
                dict(
                    path=str(path.relative_to(a.data)),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
            with path.open() as stream:
                for row in csv.DictReader(stream):
                    key = record_key(row)
                    if key in destination:
                        raise ValueError("Duplicate measurement key")
                    destination[key] = row
    obs = RegionalObservations.load(a.data)
    records = json.loads((a.data / "observation_records.json").read_text())
    with np.load(a.data / "cell_body_observations.npz") as f:
        selected = f["base_record_index"]
        saved_area = f["area"]
    rows = []
    support_mismatches = 0
    for j, index in enumerate(selected):
        record = records[index]
        key = (
            record["mouse"],
            "right" if record["label"].startswith("i") else "left",
            record["label"][1:],
        )
        r, ar = raw[key], areas[key]
        density = list(r.values())[-1]
        area = ar["Region Area"]
        if float(density) != obs.values[j] or float(area) != saved_area[j]:
            raise ValueError("Raw measurement differs from fitted record")
        same_support = set(re.findall(r"\d+", r["Region ID"])) == set(
            re.findall(r"\d+", ar["Region ID"])
        )
        support_mismatches += int(not same_support)
        if float(density) <= 0 or not same_support:
            continue
        product, lo, hi = product_interval(density, area)
        multipliers = np.arange(1, a.maximum_multiplier + 1)
        # Tiny floating allowance is separate from the declared decimal rounding.
        nearest = np.rint(multipliers * product)
        compatible = (nearest >= multipliers * lo - 1e-10) & (nearest <= multipliers * hi + 1e-10)
        first = int(multipliers[compatible][0]) if compatible.any() else None
        rows.append(
            dict(
                month=float(record["months"]),
                label=record["label"],
                density=float(density),
                area_summary=float(area),
                density_times_area_mm2=product,
                count_compatible_at_multiplier_one=bool(compatible[0]),
                product_within_1e_minus_5_of_integer=bool(abs(product - round(product)) <= 1e-5),
                smallest_compatible_multiplier=first,
                corresponding_integer=None if first is None else int(nearest[first - 1]),
            )
        )
    by_time = []
    for month in obs.times:
        r = [x for x in rows if x["month"] == month]
        by_time.append(
            dict(
                month=float(month),
                positive_records=len(r),
                direct_product_integer_compatible=sum(
                    x["count_compatible_at_multiplier_one"] for x in r
                ),
                some_multiplier_compatible=sum(
                    x["smallest_compatible_multiplier"] is not None for x in r
                ),
            )
        )
    examples = sorted(rows, key=lambda r: (r["month"], r["label"]))[:8]
    summary = dict(
        measurements_matched=len(selected),
        support_mismatches=support_mismatches,
        positive_compatible_support_records=len(rows),
        by_time=by_time,
        direct_product_integer_compatible=sum(
            r["count_compatible_at_multiplier_one"] for r in rows
        ),
        some_multiplier_compatible=sum(
            r["smallest_compatible_multiplier"] is not None for r in rows
        ),
        maximum_multiplier=a.maximum_multiplier,
        product_within_1e_minus_5_of_integer=sum(
            r["product_within_1e_minus_5_of_integer"] for r in rows
        ),
        examples=examples,
        input_files=hashes,
        arithmetic_assumption="Each positive numeric entry is rounded to its last printed decimal place; add 1e-10 floating tolerance to integer compatibility checks. Unknown intermediate rounding or different area-processing paths can violate this assumption. A separate 1e-5 absolute product tolerance is descriptive only.",
        interpretation="Density times reported area (converted from um^2 to mm^2) is generally not an integer count. Many products are compatible with averaged counts. Integer-multiplier compatibility does not establish row numbers, true counts, total exposure, or the actual generating pipeline; arbitrary multiples remain possible.",
        action="Retain all published values and both existing weighting rules. Do not feed these products into a Poisson/count likelihood as observed counts. Obtain original Nutil count/area rows or N2U checkpoints before reconstructing exposure.",
        source_code=dict(
            url="https://github.com/DaniellaDeWeerd/NutilToUsable/blob/33e3f156d21aca66eb208164570c4ed8062e636f/app.R",
            intended_density_lines=[698, 704],
            aggregation_lines=[788, 805],
            unresolved_assignment_line=710,
            caution="This revision computes InclPerMM2 but then assigns baseLoad. It does not establish that the published tables used this exact revision or contain that error. No values are altered.",
        ),
    )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ["input_files"]}, indent=2))


if __name__ == "__main__":
    main()
