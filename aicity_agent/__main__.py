"""Unified command dispatcher for all released tracks."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import re
import sys
from pathlib import Path
from typing import Any


MODULES = {
    "track3": "track3.infer",
    "track7": "track7.infer",
    "track8": "track8.infer",
}

TRACK7_FIELDS = {
    "clip_name",
    "answer_date",
    "answer_time",
    "answer_violation_type",
    "answer_violator_type",
    "answer_color",
    "answer_initial_position",
    "answer_initial_lane",
    "answer_final_position",
    "answer_final_lane",
    "answer_intersection_type",
    "answer_weather",
    "answer_light",
    "answer_description",
}

TRACK7_ALLOWED = {
    "answer_violation_type": {"wrong_way", "uturn", "jaywalking", "red_light", "lane_use_control", "lane_discipline", "no_violation"},
    "answer_violator_type": {"car", "motorcycle", "pedestrian", "bus", "truck", "na"},
    "answer_color": {"dark", "light", "red", "green", "yellow", "blue", "mixed", "na"},
    "answer_initial_position": {"Top-Left", "Top-Center", "Top-Right", "Middle-Left", "Middle-Center", "Middle-Right", "Bottom-Left", "Bottom-Center", "Bottom-Right", "na"},
    "answer_final_position": {"Top-Left", "Top-Center", "Top-Right", "Middle-Left", "Middle-Center", "Middle-Right", "Bottom-Left", "Bottom-Center", "Bottom-Right", "na"},
    "answer_initial_lane": {"1", "2", "3", "4", "na"},
    "answer_final_lane": {"1", "2", "3", "4", "na"},
    "answer_intersection_type": {"T-intersection", "four-way intersection"},
    "answer_weather": {"clear", "rainy", "cloudy"},
    "answer_light": {"daylight", "night"},
}


def validate_csv(path: Path) -> None:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["item_index", "prediction"]:
            raise ValueError(f"Expected columns item_index,prediction; got {reader.fieldnames}")
        seen: set[str] = set()
        count = 0
        for line_no, row in enumerate(reader, 2):
            item_index = (row.get("item_index") or "").strip()
            if not item_index:
                raise ValueError(f"Missing item_index at line {line_no}")
            if item_index in seen:
                raise ValueError(f"Duplicate item_index {item_index!r} at line {line_no}")
            if row.get("prediction") is None:
                raise ValueError(f"Missing prediction at line {line_no}")
            seen.add(item_index)
            count += 1
    if count == 0:
        raise ValueError("Submission CSV is empty")
    print(f"OK: {path} contains {count} unique predictions")


def validate_track7(path: Path) -> None:
    data: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Track 7 submission must be a non-empty JSON array")
    seen: set[str] = set()
    for index, row in enumerate(data):
        if not isinstance(row, dict):
            raise ValueError(f"Row {index} is not an object")
        missing = TRACK7_FIELDS - set(row)
        if missing:
            raise ValueError(f"Row {index} is missing fields: {sorted(missing)}")
        clip_name = str(row["clip_name"])
        if clip_name in seen:
            raise ValueError(f"Duplicate clip_name: {clip_name}")
        seen.add(clip_name)
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(row["answer_date"])):
            raise ValueError(f"Invalid date for {clip_name}: {row['answer_date']}")
        if not re.fullmatch(r"\d{2}:\d{2}:\d{2}", str(row["answer_time"])):
            raise ValueError(f"Invalid time for {clip_name}: {row['answer_time']}")
        for field, allowed in TRACK7_ALLOWED.items():
            if str(row[field]) not in allowed:
                raise ValueError(f"Invalid {field} for {clip_name}: {row[field]!r}")
        if not str(row["answer_description"]).strip():
            raise ValueError(f"Empty description for {clip_name}")
    print(f"OK: {path} contains {len(data)} valid Track 7 records")


def validate_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Validate Track 3, Track 7, or Track 8 submission files.")
    parser.add_argument("track", choices=["track3", "track7", "track8"])
    parser.add_argument("submission", type=Path)
    args = parser.parse_args(argv)
    if args.track == "track7":
        validate_track7(args.submission)
    else:
        validate_csv(args.submission)
    return 0


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "validate":
        return validate_main(sys.argv[2:])
    if len(sys.argv) < 2 or sys.argv[1] not in MODULES:
        choices = "|".join([*MODULES, "validate"])
        print(f"Usage: python -m aicity_agent <{choices}> [arguments]", file=sys.stderr)
        return 2
    command = sys.argv.pop(1)
    module = importlib.import_module(MODULES[command])
    return int(module.main(sys.argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
