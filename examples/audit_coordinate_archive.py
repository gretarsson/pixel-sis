"""Inventory Nutil point exports without interpreting points as cell counts.

Read the supplied ZIP in place; write aggregate provenance only. No observations,
model parameters, or source archive entries are modified.
"""

import argparse
import hashlib
import io
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.spatial import cKDTree


def workbook_inventory(raw):
    """Read XLSX structure directly, without Excel dependencies or recalculation."""
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(io.BytesIO(raw)) as book:
        names = book.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(book.read("xl/sharedStrings.xml"))
            shared = ["".join(t.itertext()) for t in root.findall("s:si", ns)]
        workbook = ET.fromstring(book.read("xl/workbook.xml"))
        sheets = [dict(s.attrib) for s in workbook.findall("s:sheets/s:sheet", ns)]
        # Names and worksheet members are reported separately, not positionally
        # joined: arbitrary XLSX relationship targets need not follow sheet IDs.
        members = []
        for name in names:
            if not (name.startswith("xl/worksheets/sheet") and name.endswith(".xml")):
                continue
            root = ET.fromstring(book.read(name))
            rows = root.findall("s:sheetData/s:row", ns)
            cells = root.findall("s:sheetData/s:row/s:c", ns)
            first = []
            if rows:
                for c in rows[0].findall("s:c", ns):
                    value = c.find("s:v", ns)
                    if c.get("t") == "s" and value is not None:
                        first.append(shared[int(value.text)])
                    elif c.get("t") == "inlineStr":
                        first.append("".join(c.find("s:is", ns).itertext()))
                    else:
                        first.append(None if value is None else value.text)
            dimension = root.find("s:dimension", ns)
            members.append(
                dict(
                    member=name,
                    dimension=None if dimension is None else dimension.get("ref"),
                    populated_xml_rows=len(rows),
                    header=first,
                    formulas=sum(c.find("s:f", ns) is not None for c in cells),
                    hyperlinks=len(root.findall("s:hyperlinks/s:hyperlink", ns)),
                )
            )
        return dict(
            sheets=[dict(name=s["name"], state=s.get("state", "visible")) for s in sheets],
            worksheets=members,
            defined_names=len(workbook.findall("s:definedNames/s:definedName", ns)),
            comment_parts=[n for n in names if "comment" in n.lower()],
            external_link_parts=[n for n in names if n.startswith("xl/externalLinks/")],
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--atlas-voxel-um", type=float, default=25.0)
    a = p.parse_args()
    if not np.isfinite(a.atlas_voxel_um) or a.atlas_voxel_um <= 0:
        p.error("Atlas voxel width must be finite and positive")
    digest = hashlib.sha256()
    with a.archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    by_folder, samples, key_sets = {}, {}, set()
    workbooks = []
    with ZipFile(a.archive) as archive:
        names = sorted(i.filename for i in archive.infolist() if not i.is_dir())
        extensions = Counter(Path(n).suffix.lower() for n in names)
        for name in names:
            if name.endswith(".xlsx"):
                workbooks.append(dict(member=name, **workbook_inventory(archive.read(name))))
            if not name.endswith(".json"):
                continue
            groups = json.loads(archive.read(name))
            folder = str(Path(name).parent)
            tally = by_folder.setdefault(folder, dict(files=0, points=0, empty_files=0))
            total = 0
            for group in groups:
                key_sets.add(tuple(sorted(group)))
                xyz = np.asarray(group["triplets"], dtype=float)
                if xyz.size % 3 or not np.isfinite(xyz).all():
                    raise ValueError("Malformed coordinates in " + name)
                xyz = xyz.reshape(-1, 3)
                if group["count"] != len(xyz):
                    raise ValueError("Count/triplet disagreement in " + name)
                total += len(xyz)
                if folder not in samples and 2 <= len(xyz) <= 100_000:
                    distance, _ = cKDTree(xyz).query(xyz, k=2, workers=1)
                    distance = distance[:, 1] * a.atlas_voxel_um
                    samples[folder] = dict(
                        member=name,
                        group=group["name"],
                        points=len(xyz),
                        nearest_point_distance_um_quantiles=dict(
                            zip(
                                ["min", "q25", "median", "q75", "max"],
                                np.quantile(distance, [0, 0.25, 0.5, 0.75, 1]).tolist(),
                            )
                        ),
                        points_with_neighbour_below_1_um=int(np.sum(distance < 1)),
                    )
            tally["files"] += 1
            tally["points"] += total
            tally["empty_files"] += int(total == 0)
    result = dict(
        archive_name=a.archive.name,
        archive_sha256=digest.hexdigest(),
        archive_size_bytes=a.archive.stat().st_size,
        extensions=dict(extensions),
        json_schema_key_sets=[list(k) for k in sorted(key_sets)],
        by_folder=by_folder,
        total_points=sum(x["points"] for x in by_folder.values()),
        all_declared_counts_match_triplet_lengths=True,
        workbooks=workbooks,
        spacing_examples=list(samples.values()),
        spacing_selection="First group with 2..100000 points in each folder, after sorting archive members. Descriptive examples, not representative random samples.",
        assumed_atlas_voxel_um=a.atlas_voxel_um,
        interpretation="The JSON count is the number of exported coordinate triples. It is not an independently supplied cell/object count. Submicrometre spacing is consistent with dense pixel samples; it does not identify the cohort's actual export settings. No object IDs or tissue-area denominators are supplied in these schemas.",
        missing="Original Reference Atlas count/area rows or N2U checkpoints, section tissue masks and registration provenance, and .NUT settings (version, pixel density, splitting, pixel scale).",
        primary_sources=[
            "https://nutil.readthedocs.io/en/stable/QuantifierOutput.html",
            "https://nutil.readthedocs.io/en/latest/Quantifier.html",
        ],
        source_interpretation="Nutil documents coordinate sampling density separately from tabular object count and region area, and describes .NUT files recording settings. The documentation does not establish which settings generated this archive.",
        action="Preserve published cell-body densities. Do not substitute point totals for cell counts, infer total tissue area from positives, or change fitted SIR parameters on the basis of this audit.",
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ["extensions", "total_points", "by_folder"]}, indent=2))


if __name__ == "__main__":
    main()
