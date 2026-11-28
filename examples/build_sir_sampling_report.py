"""Collect compact sampling/exposure diagnostics without changing any fit."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for name in ["immediate", "visibility", "exposure", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cases = []
    table = [
        r"\begin{tabular}{lrrr}\toprule Readout & Current RMS & Free-sampling RMS & Mean error removable\\\midrule"
    ]
    for name in ["immediate", "visibility"]:
        folder = getattr(a, name)
        source = folder / "summary.json"
        result = json.loads(source.read_text())
        result["full_diagnostic_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        cells = result.pop("cells")
        result["illustrative_cells"] = [
            c
            for c in cells
            if c["month"] in [3, 9] and any(x in ["iPL", "iCOAp"] for x in c["labels"])
        ]
        result["regional_errors"] = result["regional_errors"][:20]
        result["figure_selection"] = json.loads((folder / "figure_selection.json").read_text())
        fraction = (
            1 - result["optimistic_sampling_mean_mismatch"] / result["original_mean_mismatch"]
        )
        result["optimistic_removable_fraction_of_mean_mismatch"] = fraction
        cases.append(result)
        table.append(
            f"{name.capitalize()} & {result['original_rms']:.4f} & {result['optimistic_sampling_rms']:.4f} & {100 * fraction:.1f}\\%\\\\"
        )
        for ext in ["png", "pdf"]:
            shutil.copy2(folder / ("sampling_range." + ext), a.out / (name + "." + ext))
    table.append(r"\bottomrule\end{tabular}")
    (a.out / "results.tex").write_text("\n".join(table))
    exposure = json.loads((a.exposure / "summary.json").read_text())
    (a.out / "exposure_audit.json").write_text(json.dumps(exposure, indent=2))
    (a.out / "sampling_audit.json").write_text(json.dumps(dict(cases=cases), indent=2))
    (a.out / "exposure_numbers.tex").write_text(
        f"All {exposure['measurements_matched']:,} fitted density and area values match their source tables, "
        f"with no anatomical-ID disagreement. Of {exposure['positive_compatible_support_records']:,} positive records, "
        f"only {exposure['direct_product_integer_compatible']} density--area products are compatible with integer counts "
        "under the printed-decimal rounding assumption; "
        f"{exposure['product_within_1e_minus_5_of_integer']} are within $10^{{-5}}$ of an integer. "
        "Intermediate rounding and different processing paths remain unverified. "
        "These summaries cannot simply be treated as total exposure and observed counts.\n"
    )


if __name__ == "__main__":
    main()
