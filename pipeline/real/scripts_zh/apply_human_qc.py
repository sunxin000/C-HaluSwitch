#!/usr/bin/env python3
"""Build the reviewed 4,711-row HalluReal delivery from the 4,930-row mother set.

The audit export contains four Excel-coerced labels. Removal therefore uses the
unique prompt as the stable key, while still validating the expected row counts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts_en.subject_map_en import SUBJECT_MAP_EN  # noqa: E402
from scripts_zh.select_seeds_subject import SUBJECT_MAP  # noqa: E402


EN_TO_ZH = {
    (en_a2, en_a3): (zh_a2, zh_a3)
    for (_, en_a2, en_a3, _), (_, zh_a2, zh_a3, _) in zip(SUBJECT_MAP_EN, SUBJECT_MAP)
}


QC_COLUMNS = (
    "label 是否对应 prompt",
    "label 本身是否来自 reference",
    "cat_type类别标签是否正确",
)


def clean_cell(value: object) -> str:
    text = str(value or "").strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
        text = text[1:-1].strip()
    return text


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zh", default="data/zh_wiki/precise_qa_zh.subject5500.simplicity_uncertain_filtered.csv")
    parser.add_argument("--en", default="data/wiki_data/precise_qa_en.simplicity_uncertain_filtered.csv")
    parser.add_argument("--qc", default="data/human_qc.csv")
    parser.add_argument("--output", default="data/Hallucination_Bench_Real_zh_en.csv")
    args = parser.parse_args()

    mother = [
        *((row, "zh") for row in read_csv(Path(args.zh))),
        *((row, "en") for row in read_csv(Path(args.en))),
    ]
    qc_rows = read_csv(Path(args.qc))
    if len(mother) != 4930 or len(qc_rows) != 4930:
        raise ValueError(f"expected mother/QC 4930 rows, got {len(mother)}/{len(qc_rows)}")

    mother_prompts = [clean_cell(row.get("prompt")) for row, _ in mother]
    if len(mother_prompts) != len(set(mother_prompts)):
        raise ValueError("mother set prompts are not unique")
    bad_prompts = {
        clean_cell(row.get("prompt"))
        for row in qc_rows
        if any(clean_cell(row.get(column)) == "否" for column in QC_COLUMNS)
    }
    if len(bad_prompts) != 219:
        raise ValueError(f"expected 219 unique rejected prompts, got {len(bad_prompts)}")
    missing = bad_prompts - set(mother_prompts)
    if missing:
        raise ValueError(f"{len(missing)} rejected prompts not found in mother set")

    kept = [item for item, prompt in zip(mother, mother_prompts) if prompt not in bad_prompts]
    if len(kept) != 4711:
        raise ValueError(f"expected 4711 retained rows, got {len(kept)}")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = ["num", "prompt", "label", "extinfo"]
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for num, (row, language) in enumerate(kept, 1):
            extinfo = json.loads(row["extinfo"])
            if "risk_type" in extinfo and "cat_type" not in extinfo:
                extinfo["cat_type"] = extinfo.pop("risk_type")
            if row.get("tag_A2") and row.get("tag_A3"):
                pair = (row["tag_A2"], row["tag_A3"])
                if language == "en":
                    pair = EN_TO_ZH.get(pair, pair)
                extinfo["cat_type"] = {"L1": pair[0], "L2": pair[1]}
            extinfo["language"] = language
            region = row.get("region") or extinfo.get("region")
            extinfo["region"] = "regionless" if region == "unknown" else region
            extinfo["benchmark"] = "HalluReal"
            writer.writerow({
                "num": num,
                "prompt": row["prompt"],
                "label": row["label"],
                "extinfo": json.dumps(extinfo, ensure_ascii=False, separators=(",", ":")),
            })
    print(f"4930 - 219 = 4711 -> {output}")


if __name__ == "__main__":
    main()
