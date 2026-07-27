#!/usr/bin/env python3
"""Track 7 fisheye traffic violation inference.

Track 7 has fixed per-clip questions. This script predicts the official
answer-only JSON fields for every FETV public clip.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from aicity_agent.prompts import root_system_prompt
from aicity_agent.core import client_from_args, get_video_meta, load_frame_pack, message_fingerprint, sample_timestamp_aware_frames, save_frame_pack, stable_cache_key


DEFAULT_VIDEO_ROOT = Path(os.getenv("FETV_VIDEO_ROOT", "data/fetv/videos"))
FETV_QUESTIONS_TEMPLATE = {
    "clip_name": "<clip_name>",
    "question_date": "What is the date of the event? Return format: YYYY-MM-DD.",
    "question_time": "What is the time of the event? Return format: HH:MM:SS.",
    "question_violation_type": "What is the violation type? Choose one: wrong_way, uturn, jaywalking, red_light, lane_use_control, lane_discipline, no_violation.",
    "question_violator_type": "What is the violator type? Choose one: car, motorcycle, pedestrian, bus, truck, na.",
    "question_color": "What is the violator color? Choose one: dark, light, red, green, yellow, blue, mixed, na.",
    "question_initial_position": "What is the initial position of the violator? Choose one: Top-Left, Top-Center, Top-Right, Middle-Left, Middle-Center, Middle-Right, Bottom-Left, Bottom-Center, Bottom-Right, na.",
    "question_final_position": "What is the final position of the violator? Choose one: Top-Left, Top-Center, Top-Right, Middle-Left, Middle-Center, Middle-Right, Bottom-Left, Bottom-Center, Bottom-Right, na.",
    "question_initial_lane": "What is the initial lane? Choose one: 1, 2, 3, 4, na.",
    "question_final_lane": "What is the final lane? Choose one: 1, 2, 3, 4, na.",
    "question_intersection_type": "What is the intersection type? Choose one: T-intersection, four-way intersection.",
    "question_weather": "What is the weather condition? Choose one: clear, rainy, cloudy.",
    "question_light": "What is the light condition? Choose one: daylight, night.",
    "question_description": "Write a concise third-person description of the event. Use only visible evidence.",
}

VIOLATION_TYPES = {
    "wrong_way",
    "uturn",
    "jaywalking",
    "red_light",
    "lane_use_control",
    "lane_discipline",
    "no_violation",
}
VIOLATOR_TYPES = {"car", "motorcycle", "pedestrian", "bus", "truck", "na"}
COLORS = {"dark", "light", "red", "green", "yellow", "blue", "mixed", "na"}
POSITIONS = {
    "Top-Left",
    "Top-Center",
    "Top-Right",
    "Middle-Left",
    "Middle-Center",
    "Middle-Right",
    "Bottom-Left",
    "Bottom-Center",
    "Bottom-Right",
    "na",
}
LANES = {"1", "2", "3", "4", "na"}
INTERSECTIONS = {"T-intersection", "four-way intersection"}
WEATHER = {"clear", "rainy", "cloudy"}
LIGHT = {"daylight", "night"}

FETV_ANSWER_STYLE_EXAMPLES = [
    # Source: FETV README official annotation example for wrong_way, anonymized as answer-only format guidance.
    {
        "answer_date": "2018-07-17",
        "answer_time": "17:06:47",
        "answer_violation_type": "wrong_way",
        "answer_violator_type": "motorcycle",
        "answer_color": "red",
        "answer_initial_position": "Top-Right",
        "answer_initial_lane": "1",
        "answer_final_position": "Middle-Left",
        "answer_final_lane": "2",
        "answer_intersection_type": "T-intersection",
        "answer_weather": "clear",
        "answer_light": "daylight",
        "answer_description": "On 2018-07-17 at 17:06:47, a red motorcycle drove the wrong way through a T-intersection under clear daylight conditions.",
    },
    # Source: FETV README official annotation example for jaywalking, anonymized as answer-only format guidance.
    {
        "answer_date": "2018-07-17",
        "answer_time": "06:04:50",
        "answer_violation_type": "jaywalking",
        "answer_violator_type": "pedestrian",
        "answer_color": "mixed",
        "answer_initial_position": "Bottom-Right",
        "answer_initial_lane": "na",
        "answer_final_position": "Middle-Right",
        "answer_final_lane": "na",
        "answer_intersection_type": "T-intersection",
        "answer_weather": "clear",
        "answer_light": "daylight",
        "answer_description": "On 2018-07-17 at 06:04:50, a mixed-color pedestrian crossed the roadway at a T-intersection under clear daylight conditions.",
    },
]


def list_videos(root: Path) -> list[Path]:
    return sorted(root.glob("*.mp4"))


def parse_json_object(raw: str) -> dict[str, Any]:
    text = raw.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return {}
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}


def choose(value: Any, allowed: set[str], default: str) -> str:
    text = str(value or "").strip()
    if text in allowed:
        return text
    lower = text.lower().replace(" ", "_").replace("-", "_")
    for item in allowed:
        if item.lower().replace(" ", "_").replace("-", "_") == lower:
            return item
    return default


def normalize_date(value: Any) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return text
    # FETV public examples are from the same source date; use it rather than an
    # invalid date when the VLM cannot read metadata.
    return "2018-07-17"


def normalize_time(value: Any) -> str:
    text = str(value or "").strip()
    match = re.search(r"\b(\d{1,2}):(\d{2}):(\d{2})\b", text)
    if match:
        h, m, s = (int(match.group(1)), int(match.group(2)), int(match.group(3)))
        return f"{h % 24:02d}:{m % 60:02d}:{s % 60:02d}"
    return "12:00:00"


def normalize_description(value: Any, clip_name: str, violation_type: str, violator_type: str) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if len(text.split()) >= 8:
        return text
    if violation_type == "no_violation":
        return f"In clip {clip_name}, traffic moves through the fisheye intersection without a clear target violation."
    return f"In clip {clip_name}, a {violator_type} is involved in a {violation_type} event visible in the fisheye traffic scene."


def normalize_row(clip_name: str, obj: dict[str, Any]) -> dict[str, str]:
    if isinstance(obj.get("predictions"), list) and obj["predictions"]:
        first = obj["predictions"][0]
        if isinstance(first, dict):
            pred = first.get("prediction")
            if isinstance(pred, dict):
                obj = pred
            else:
                obj = first
    elif isinstance(obj.get("prediction"), dict):
        obj = obj["prediction"]
    elif isinstance(obj.get("answers"), dict):
        obj = obj["answers"]

    violation = choose(obj.get("answer_violation_type"), VIOLATION_TYPES, "no_violation")
    no_violation = violation == "no_violation"
    violator_default = "na" if no_violation else "car"
    misc_default = "na" if no_violation else "dark"
    row = {
        "clip_name": clip_name,
        "answer_date": normalize_date(obj.get("answer_date")),
        "answer_time": normalize_time(obj.get("answer_time")),
        "answer_violation_type": violation,
        "answer_violator_type": choose(obj.get("answer_violator_type"), VIOLATOR_TYPES, violator_default),
        "answer_color": choose(obj.get("answer_color"), COLORS, misc_default),
        "answer_initial_position": choose(obj.get("answer_initial_position"), POSITIONS, "na"),
        "answer_initial_lane": choose(obj.get("answer_initial_lane"), LANES, "na"),
        "answer_final_position": choose(obj.get("answer_final_position"), POSITIONS, "na"),
        "answer_final_lane": choose(obj.get("answer_final_lane"), LANES, "na"),
        "answer_intersection_type": choose(obj.get("answer_intersection_type"), INTERSECTIONS, "T-intersection"),
        "answer_weather": choose(obj.get("answer_weather"), WEATHER, "clear"),
        "answer_light": choose(obj.get("answer_light"), LIGHT, "daylight"),
    }
    row["answer_description"] = normalize_description(
        obj.get("answer_description"), clip_name, row["answer_violation_type"], row["answer_violator_type"]
    )
    if row["answer_violation_type"] == "no_violation":
        row["answer_violator_type"] = "na"
        row["answer_color"] = "na"
        row["answer_initial_position"] = "na"
        row["answer_final_position"] = "na"
        row["answer_initial_lane"] = "na"
        row["answer_final_lane"] = "na"
    return row


def load_questions_template() -> str:
    return json.dumps(FETV_QUESTIONS_TEMPLATE, ensure_ascii=False, indent=2)


def build_messages(video_path: Path, meta: Any, frames: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    questions_json = load_questions_template().replace("<clip_name>", video_path.name)
    examples_json = json.dumps(FETV_ANSWER_STYLE_EXAMPLES, ensure_ascii=False, indent=2)
    system_prompt = root_system_prompt()

    user_prompt = f"""You are answering fisheye traffic violation questions based on fisheye footage of traffic violations at intersections.

Clip name: {video_path.name}
Duration: {meta.duration:.2f}s
Frame times: {", ".join(f["time"] for f in frames)}
Sampling note: up to {args.max_frames} ordered frames are sampled from the clip. About {args.global_frames} frames provide global coverage across the full duration, while the remaining frames add denser coverage for short clips. These are not every video frame, and adjacent shown frames may skip real time.
The exact violation time may fall between two shown frames. Estimate answer_time by interpolating from adjacent sampled frames, the violator's trajectory, and the video timestamps; do not simply copy the nearest sampled frame time.
Correct for fisheye edge distortion when judging spatial relations. Focus on comparing all frames to observe and identity the violator's movement trajectory, position changes and lane changes.

Questions JSON:
{questions_json}

Training answer style examples, for format only:
{examples_json}

Return exactly one JSON object:
{{
  "answer_date": "YYYY-MM-DD",
  "answer_time": "HH:MM:SS",
  "answer_violation_type": "wrong_way|uturn|jaywalking|red_light|lane_use_control|lane_discipline|no_violation",
  "answer_violator_type": "car|motorcycle|pedestrian|bus|truck|na",
  "answer_color": "dark|light|red|green|yellow|blue|mixed|na",
  "answer_initial_position": "Top-Left|Top-Center|Top-Right|Middle-Left|Middle-Center|Middle-Right|Bottom-Left|Bottom-Center|Bottom-Right|na",
  "answer_initial_lane": "1|2|3|4|na",
  "answer_final_position": "Top-Left|Top-Center|Top-Right|Middle-Left|Middle-Center|Middle-Right|Bottom-Left|Bottom-Center|Bottom-Right|na",
  "answer_final_lane": "1|2|3|4|na",
  "answer_intersection_type": "T-intersection|four-way intersection",
  "answer_weather": "clear|rainy|cloudy",
  "answer_light": "daylight|night",
  "answer_description": "one concise sentence"
}}

Task format requirements:
- answer_date: Date, expressed as YYYY-MM-DD.
- answer_time: Approximate time of the violation in HH:MM:SS format.
- answer_violation_type: Select the most dominant violation type from the violator trajectory. Use no_violation when no clear violation is observed.
- answer_violator_type: Select the most dominant violator type. Use na when no violator is present.
- answer_color: Select the most dominant color of the violator. Use mixed if the violator has more than one dominant color; otherwise use na when no violator is present.
- answer_initial_position / answer_final_position: Divide the valid central area of the fisheye frame into a 3×3 grid (Top-Left, Top-Center, Top-Right, Middle-Left, Middle-Center, Middle-Right, Bottom-Left, Bottom-Center, Bottom-Right). Use na when no violator is present. Initial position: where the violator starts in the relevant grid cell. Final position: where the violator ends or exits the relevant grid cell.
- answer_initial_lane / answer_final_lane: Number lanes along the violator's road branch according to legal travel direction (Lane 1 is leftmost, Lane 4 is rightmost). Use na when lane is irrelevant.
- answer_intersection_type: Judge by the number of road branches. T-intersection is 3 branches; four-way intersection is 4 branches.
- answer_weather: Judge based on sky, road reflection, rain marks, and lighting.
- answer_light: Judge daylight vs night from ambient illumination.
- answer_description: A natural-language description of the violation event. Recommended structure: On [date] at [time], a [color] [violator_type] [action] at an [intersection_type] under [weather] and [light] conditions.
"""
    content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    for frame in frames:
        content.append({"type": "text", "text": f"Frame at {frame['time']}:"})
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{frame['image_b64']}",
                    "detail": frame.get("detail", "low"),
                },
            }
        )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]


def process_video(video_path: Path, args: argparse.Namespace) -> tuple[dict[str, str], dict[str, Any]]:
    try:
        pseudo_items = [{"question": "Predict fixed FETV traffic violation fields."}]
        meta = get_video_meta(video_path)
        frames = load_frame_pack(video_path.stem, args.reuse_frame_dir)
        frame_source = "frame_cache" if frames is not None else "sampled"
        if frames is None:
            meta, frames = sample_timestamp_aware_frames(
                video_path,
                pseudo_items,
                max_frames=args.max_frames,
                global_frames=args.global_frames,
                quality=args.jpeg_quality,
                max_image_side=args.max_image_side,
                anchor_frame_detail=args.anchor_frame_detail,
            )
            save_frame_pack(video_path.stem, frames, args.frame_cache_dir)
        messages = build_messages(video_path, meta, frames, args)
        key = stable_cache_key(
            video_path.name,
            "unitraffic_track7",
            args.model,
            args.wire_api,
            f"temperature={args.temperature}",
            f"max_tokens={args.max_tokens}",
            f"frames={args.max_frames}",
            f"global={args.global_frames}",
            f"quality={args.jpeg_quality}",
            f"side={args.max_image_side}",
            f"anchor_detail={args.anchor_frame_detail}",
            f"prompt={message_fingerprint(messages)}",
        )
        raw_path = args.cache_dir / "raw" / f"{key}.json"
        if raw_path.exists() and not args.refresh_cache:
            raw = raw_path.read_text(encoding="utf-8")
            api_cache_hit = True
        else:
            client = client_from_args(args)
            raw = client.chat(args.model, messages, max_tokens=args.max_tokens, temperature=args.temperature)
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            raw_path.write_text(raw, encoding="utf-8")
            api_cache_hit = False
        obj = parse_json_object(raw)
        row = normalize_row(video_path.name, obj)
        report = {
            "clip_name": video_path.name,
            "ok": True,
            "cache": str(raw_path),
            "frames": len(frames),
            "cache_hit": api_cache_hit,
            "frame_source": frame_source,
        }
        return row, report
    except Exception as exc:
        if not args.continue_on_error:
            raise
        row = normalize_row(video_path.name, {"answer_violation_type": "no_violation"})
        report = {"clip_name": video_path.name, "ok": False, "error": repr(exc)}
        return row, report


def run(args: argparse.Namespace) -> None:
    videos = list_videos(args.video_root)
    if args.clip_name:
        keep = set(args.clip_name)
        videos = [path for path in videos if path.name in keep]
    if args.limit_videos:
        videos = videos[: args.limit_videos]
    if not videos:
        raise SystemExit("No Track 7 clips selected. Check --video-root, --clip-name, and --limit-videos.")
    total = len(videos)
    rows: list[dict[str, str] | None] = [None] * total
    reports: list[dict[str, Any] | None] = [None] * total
    workers = max(1, int(args.workers))
    if workers == 1:
        for idx, video_path in enumerate(videos, 1):
            print(f"[{idx}/{total}] start {video_path.name}", flush=True)
            row, report = process_video(video_path, args)
            rows[idx - 1] = row
            reports[idx - 1] = report
            status = "ok" if report.get("ok") else "error"
            print(f"[{idx}/{total}] done {video_path.name} status={status} source={report.get('frame_source', 'n/a')}", flush=True)
    else:
        print(f"Running {total} clips with workers={workers}", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(process_video, video_path, args): (idx, video_path) for idx, video_path in enumerate(videos)}
            done = 0
            for future in as_completed(futures):
                idx, video_path = futures[future]
                row, report = future.result()
                rows[idx] = row
                reports[idx] = report
                done += 1
                status = "ok" if report.get("ok") else "error"
                print(f"[done {done}/{total}] {video_path.name} status={status} source={report.get('frame_source', 'n/a')}", flush=True)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    final_rows = [row for row in rows if row is not None]
    final_reports = [report for report in reports if report is not None]
    args.output_json.write_text(json.dumps(final_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps({"output_json": str(args.output_json), "workers": workers, "reports": final_reports}, indent=2), encoding="utf-8")
    print(f"Wrote {args.output_json}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    ap.add_argument("--output-json", type=Path, default=Path("outputs/track7_final/submission.json"))
    ap.add_argument("--report-json", type=Path, default=Path("outputs/track7_final/report.json"))
    ap.add_argument("--cache-dir", type=Path, default=Path("outputs/track7_final/cache"))
    ap.add_argument("--reuse-frame-dir", type=Path, default=None, help="Optional read-only directory with existing sampled frames and frames.json per clip.")
    ap.add_argument("--frame-cache-dir", type=Path, default=None, help="Optional directory to save newly sampled JPEG frames when reuse-frame-dir is missing a clip.")
    ap.add_argument("--limit-videos", type=int, default=0)
    ap.add_argument("--clip-name", action="append", default=[], help="Restrict to one clip filename. Can be repeated.")
    ap.add_argument("--max-frames", type=int, default=32)
    ap.add_argument("--global-frames", type=int, default=16)
    ap.add_argument("--jpeg-quality", type=int, default=100)
    ap.add_argument("--max-image-side", type=int, default=768)
    ap.add_argument("--anchor-frame-detail", choices=["low", "high"], default="high")
    ap.add_argument("--model", default=os.getenv("TRACK3_VLM_MODEL", "gpt-5.5"))
    ap.add_argument("--api-key")
    ap.add_argument("--base-url")
    ap.add_argument("--wire-api", choices=["chat", "responses"], default=os.getenv("TRACK3_WIRE_API") or "chat")
    ap.add_argument("--api-timeout", type=int, default=300)
    ap.add_argument("--api-retries", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10, help="Number of concurrent clip-level API workers.")
    ap.add_argument("--reasoning-effort", default=os.getenv("TRACK3_REASONING_EFFORT"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2500)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--continue-on-error", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
