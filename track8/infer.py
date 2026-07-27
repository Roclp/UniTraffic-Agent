#!/usr/bin/env python3
"""Track 8 pedestrian intent reasoning inference.

It consumes PSI_VQA test_public/*_questions.json files and writes the official
two-column CSV: item_index,prediction.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from aicity_agent.prompts import root_system_prompt
from aicity_agent.core import VideoMeta, client_from_args, get_video_meta, load_frame_pack, message_fingerprint, sample_timestamp_aware_frames, save_frame_pack, stable_cache_key, write_submission


DEFAULT_ROOT = Path(os.getenv("PSI_DATA_ROOT", "data/psi_vqa"))
DEFAULT_TEST_ROOT = DEFAULT_ROOT / "test_public"
DEFAULT_MEDIA_ROOT = DEFAULT_TEST_ROOT / "videos"
DEFAULT_TRAIN_ROOT = DEFAULT_ROOT / "train"


REPRESENTATIVE_EXAMPLES = {
    "bcq": [
        # Source: train/bcq.json item_index=0970851fa837dfc2; representative No answer.
        {
            "question": "Observe the pedestrian marked with a red bounding box (visible at the start) from t=0s to t=8.50s. Does this pedestrian intend to cross in front of our car? Answer with only Yes or No.",
            "answer": "No",
        },
        # Source: train/bcq.json item_index=9c00ee36c58707ec; representative Yes answer.
        {
            "question": "Observe the pedestrian marked with a red bounding box (visible at the start) from t=0s to t=3.00s. Does this pedestrian intend to cross in front of our car? Answer with only Yes or No.",
            "answer": "Yes",
        },
        # Source: train/bcq.json item_index=eb6684cc2e67e4a2; second Yes to reflect train's slight Yes skew.
        {
            "question": "Observe the pedestrian marked with a red bounding box (visible at the start) from t=0s to t=4.00s. Does this pedestrian intend to cross in front of our car? Answer with only Yes or No.",
            "answer": "Yes",
        },
    ],
    "mcq": [
        # Source: train/mcq.json item_index=395384231f967593; INTEND polarity.
        {
            "question": "The pedestrian marked with a red bounding box (visible at the start) is shown from t=0s to t=6s in this dashcam video. The annotators disagreed about the pedestrian's crossing intent.\n\nWhich of the following best describes why the pedestrian might INTEND TO CROSS in this video?\n\nA) - The pedestrian is already in the roadway or has stepped into the road.\n- The pedestrian is moving across the road or crossing lanes.\n\nB) - Pedestrian was walking toward the road.\n\nC) - Pedestrian was standing still.\n- Pedestrian was still several steps away from the driver's path.\n\nD) - Pedestrians were facing the road or street.\n- Pedestrians were at the curb or very close to the road.\n\nAnswer with the letter of the correct option: A, B, C, or D.",
            "answer": "A) - The pedestrian is already in the roadway or has stepped into the road.\n- The pedestrian is moving across the road or crossing lanes.",
        },
        # Source: train/mcq.json item_index=a47dd921b8f66a42; NOT-intend polarity.
        {
            "question": "The pedestrian marked with a red bounding box (visible at the start) is shown from t=0s to t=6s in this dashcam video. The annotators disagreed about the pedestrian's crossing intent.\n\nWhich of the following best describes why the pedestrian might NOT intend to cross in this video?\n\nA) - Pedestrian was unlikely to cross in front of the driver because there was not much of a gap between the driver and the vehicle in front.\n- Pedestrian was far ahead and several lanes to the left of the driver.\n- Pedestrian appeared unaware.\n- Pedestrian was far from the driver's car.\n\nB) - The pedestrian is walking slowly.\n- The pedestrian is close to the car or approaching the driver's lane, making an immediate crossing in front of the vehicle unlikely.\n\nC) - The pedestrian is standing still and not moving.\n- The pedestrian has his hands in his pockets and appears comfortable, suggesting he is not intent on moving.\n\nD) - Pedestrians were close to a crosswalk.\n- Pedestrian had stepped off the sidewalk.\n- Pedestrian was waving a hand.\n\nAnswer with the letter of the correct option: A, B, C, or D.",
            "answer": "B) - The pedestrian is walking slowly.\n- The pedestrian is close to the car or approaching the driver's lane, making an immediate crossing in front of the vehicle unlikely.",
        },
        # Source: train/mcq.json item_index=7473ad4c2a7e9d13; UNCERTAIN polarity.
        {
            "question": "The pedestrian marked with a red bounding box (visible at the start) is shown from t=0s to t=6s in this dashcam video. The annotators disagreed about the pedestrian's crossing intent.\n\nWhich of the following best describes why the pedestrian's crossing intent is UNCERTAIN in this video?\n\nA) - The pedestrian is walking toward the opposite side of the street or straight across the road.\n- The pedestrian is walking but the stated observations do not include a clear crossing commitment.\n\nB) - The pedestrian is standing still or not moving.\n- The pedestrian is on the sidewalk near the road or at the corner/crosswalk.\n\nC) - The pedestrian was in the middle of the road.\n- The pedestrian was moving slowly.\n\nD) - Pedestrian was walking parallel to the road rather than toward it.\n- Pedestrian was on the side or right side of the road.\n\nAnswer with the letter of the correct option: A, B, C, or D.",
            "answer": "A) - The pedestrian is walking toward the opposite side of the street or straight across the road.\n- The pedestrian is walking but the stated observations do not include a clear crossing commitment.",
        },
    ],
    "open_qa": [
        # Source: train/open_qa.json item_index=5ce9b7906bc4c48c; INTEND polarity.
        {
            "question": "The pedestrian marked with a red bounding box (visible at the start) is shown from t=0s to t=6s in this dashcam video. The annotators disagreed about the pedestrian's crossing intent.\n\nWhy might the pedestrian intend to cross? List the visual cues that support this judgment as a bulleted list. If there are no supporting cues, write \"None\".",
            "answer": "- The pedestrian is already in the roadway or has stepped into the road.\n- The pedestrian is moving across the road or crossing lanes.",
        },
        # Source: train/open_qa.json item_index=f0b92f8d696ed77d; NOT-intend polarity.
        {
            "question": "The pedestrian marked with a red bounding box (visible at the start) is shown from t=0s to t=3.5s in this dashcam video. The annotators disagreed about the pedestrian's crossing intent.\n\nWhy might the pedestrian NOT intend to cross? List the visual cues that support this judgment as a bulleted list. If there are no supporting cues, write \"None\".",
            "answer": "- Pedestrian was walking parallel to the road or traffic rather than across it.\n- Pedestrian remained on the far-left/opposite side, left edge, or left parking lane of the road.",
        },
        # Source: train/open_qa.json item_index=286b90fdeac27afe; UNCERTAIN polarity.
        {
            "question": "The pedestrian marked with a red bounding box (visible at the start) is shown from t=0s to t=6s in this dashcam video. The annotators disagreed about the pedestrian's crossing intent.\n\nWhy might the pedestrian's crossing intent be uncertain? List the visual cues that support this judgment as a bulleted list. If there are no supporting cues, write \"None\".",
            "answer": "- The pedestrian is walking toward the opposite side of the street or straight across the road.\n- The pedestrian is walking but the stated observations do not include a clear crossing commitment.",
        },
    ],
    "temporal_localization": [
        # Source: train/temporal_localization.json item_index=4b7356d4c0f37ead; short interval, length 2.10s.
        {
            "question": "You are watching an egocentric dashcam video recorded from the front of a moving car.\n\nIdentify the time interval during which a road user (such as a pedestrian, cyclist, or another vehicle) or a road factor (such as a traffic signal, sign, or road condition) most influences the driver's decision-making.\n\nAnswer with the start and end timestamps in the format {\"start\": \"MM:SS\", \"end\": \"MM:SS\"}.",
            "answer": "{\"start\": \"00:05.73\", \"end\": \"00:07.83\"}",
        },
        # Source: train/temporal_localization.json item_index=193f7562136b7d20; median interval, length 4.37s.
        {
            "question": "You are watching an egocentric dashcam video recorded from the front of a moving car.\n\nIdentify the time interval during which a road user (such as a pedestrian, cyclist, or another vehicle) or a road factor (such as a traffic signal, sign, or road condition) most influences the driver's decision-making.\n\nAnswer with the start and end timestamps in the format {\"start\": \"MM:SS\", \"end\": \"MM:SS\"}.",
            "answer": "{\"start\": \"00:03.13\", \"end\": \"00:07.50\"}",
        },
        # Source: train/temporal_localization.json item_index=134f33c263fddad7; long interval, length 7.57s.
        {
            "question": "You are watching an egocentric dashcam video recorded from the front of a moving car.\n\nIdentify the time interval during which a road user (such as a pedestrian, cyclist, or another vehicle) or a road factor (such as a traffic signal, sign, or road condition) most influences the driver's decision-making.\n\nAnswer with the start and end timestamps in the format {\"start\": \"MM:SS\", \"end\": \"MM:SS\"}.",
            "answer": "{\"start\": \"00:04.33\", \"end\": \"00:11.90\"}",
        },
    ],
}


def load_items(test_root: Path) -> list[dict[str, Any]]:
    files = [
        test_root / "bcq_questions.json",
        test_root / "mcq_questions.json",
        test_root / "open_qa_questions.json",
        test_root / "temporal_localization_questions.json",
    ]
    out: list[dict[str, Any]] = []
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data["items"]:
            out.append(dict(item))
    return out


def load_train_examples(train_root: Path, task: str, n: int) -> list[dict[str, str]]:
    if n <= 0:
        return []
    rows = REPRESENTATIVE_EXAMPLES.get(task, [])
    if len(rows) < n:
        path = train_root / f"{task}.json"
        if not path.exists():
            return rows[:n]
        all_rows = json.loads(path.read_text(encoding="utf-8"))["items"]
        seen = {(r["question"], r["answer"]) for r in rows}
        rows.extend(r for r in all_rows if (r["question"], r["answer"]) not in seen)
    rows = rows[:n]
    return [{"question": r["question"], "answer": r["answer"]} for r in rows]


def resolve_video(media_root: Path, video_id: str) -> Path:
    rel = video_id
    if rel.startswith("PSI/"):
        rel = rel[len("PSI/") :]
    return media_root / rel


def group_by_video(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[item["video_id"]].append(item)
    return dict(grouped)


def normalize_prediction(item: dict[str, Any], pred: str) -> str:
    task = item["task_type"]
    text = (pred or "").strip().strip("`").strip()
    if task == "bcq":
        m = re.search(r"\b(yes|no)\b", text, flags=re.I)
        return m.group(1).capitalize() if m else "No"
    if task == "mcq":
        m = re.search(r"\b([A-D])\)?", text)
        letter = m.group(1) if m else "A"
        return letter
    if task == "temporal_localization":
        m = re.search(r"\{.*?\}", text, flags=re.S)
        if m:
            text = m.group(0)
        try:
            obj = json.loads(text)
            start = str(obj.get("start", "00:00"))
            end = str(obj.get("end", start))
            return json.dumps({"start": start, "end": end})
        except Exception:
            return json.dumps({"start": "00:00", "end": "00:02"})
    if task == "open_qa":
        if not text or text.lower() in {"none.", "no"}:
            return "None"
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        bullets = []
        for line in lines:
            line = re.sub(r"^[*-]\s*", "", line).strip()
            if line and line.lower() != "none":
                bullets.append(f"- {line}")
        if not bullets:
            return "None"
        return "\n".join(bullets[:3])
    return text


def build_messages(
    video_id: str,
    meta: VideoMeta,
    frames: list[dict[str, Any]],
    items: list[dict[str, Any]],
    examples: dict[str, list[dict[str, str]]],
    max_frames: int,
    global_frames: int,
) -> list[dict[str, Any]]:
    compact = [
        {"item_index": x["item_index"], "task_type": x["task_type"], "question": x["question"]}
        for x in items
    ]
    prompt = f"""You are answering Egocentric Dashcam Pedestrian Intent questions based on dashcam footage of pedestrian crossing scenarios, captured from the driver's perspective.

Video id: {video_id}
Duration: {meta.duration:.2f}s
Frame times: {", ".join(f["time"] for f in frames)}
Sampling note: up to {max_frames} ordered frames are sampled from the clip. About {global_frames} frames provide global coverage across the full duration, while the remaining frames add coverage around question timestamp cues or short clips. These are not every video frame, and adjacent shown frames may skip real time.

Identify the target pedestrian as the one marked by the red bounding box, specifically the person most relevant to the ego vehicle's driving decisions. All subsequent analysis and answers should be based on this confirmed pedestrian.

For pedestrian-intent questions, compare all sampled frames in timestamp order and use only visible evidence:
- Pedestrian position relative to the curb, sidewalk, roadway, crosswalk, ego lane, and ego vehicle's path
- Body orientation, gaze/head direction (when visible), walking direction, speed changes, stepping off the curb, stopping, waiting, hesitation, or retreating
- Whether the pedestrian is already crossing, preparing to cross, walking parallel to traffic, standing at the roadside, or moving away from the ego lane
- Nearby traffic context, including blocking vehicles, other pedestrians/cyclists, and whether the ego car slows, yields, stops, or continues
- Distinguish current visible actions from future crossing intent; do not infer intent from location alone without supporting motion, orientation, or interaction cues

For temporal_localization, identify the interval during which the pedestrian visibly influences the ego driver's decision-making. The interval starts when the pedestrian appears in the field of view as a decision-relevant cue, and ends when the pedestrian disappears from the camera's field of view.

Training answer style examples, for format only:
{json.dumps(examples, ensure_ascii=False, indent=2)}

Questions JSON:
{json.dumps(compact, ensure_ascii=False, indent=2)}

Return exactly one JSON object:
{{"predictions": [{{"item_index": "...", "prediction": "..."}}]}}

Task format requirements:
- bcq: exactly "Yes" or "No".
- mcq: output the chosen option as "A) ...", "B) ...", "C) ...", or "D) ...".
- open_qa: Output exactly "None" or 1-3 visual-cue bullets (prefer 2). For bullets, put one cue per line and begin each line with "- ".
- temporal_localization: output JSON in the form {{"start": "MM:SS", "end": "MM:SS"}}."""
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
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
        {"role": "system", "content": root_system_prompt()},
        {"role": "user", "content": content},
    ]


def prediction_map(raw: str, expected: list[str]) -> dict[str, str]:
    try:
        obj = json.loads(raw.strip())
    except Exception:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        obj = json.loads(m.group(0)) if m else {}
    out: dict[str, str] = {}
    for row in obj.get("predictions", []):
        if row.get("item_index") in expected:
            pred = row.get("prediction", "")
            if isinstance(pred, (dict, list)):
                out[row["item_index"]] = json.dumps(pred, ensure_ascii=False)
            else:
                out[row["item_index"]] = str(pred)
    return out


def predict_video(
    args: argparse.Namespace,
    client: Any,
    examples: dict[str, list[dict[str, str]]],
    video_id: str,
    video_items: list[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, Any]]:
    video_path = resolve_video(args.media_root, video_id)
    meta = get_video_meta(video_path)
    frames = load_frame_pack(video_id, args.reuse_frame_dir)
    frame_cache_hit = frames is not None
    source = "frame_cache" if frame_cache_hit else "sampled"
    if frames is None:
        meta, frames = sample_timestamp_aware_frames(
            video_path,
            video_items,
            max_frames=args.max_frames,
            global_frames=args.global_frames,
            quality=args.jpeg_quality,
            max_image_side=args.max_image_side,
            anchor_frame_detail=args.anchor_frame_detail,
        )
        save_frame_pack(video_id, frames, args.frame_cache_dir)
    messages = build_messages(video_id, meta, frames, video_items, examples, args.max_frames, args.global_frames)
    key = stable_cache_key(
        video_id,
        "unitraffic_track8",
        args.model,
        args.wire_api,
        f"temperature={args.temperature}",
        f"max_tokens={args.max_tokens}",
        f"frames={args.max_frames}",
        f"global={args.global_frames}",
        f"quality={args.jpeg_quality}",
        f"side={args.max_image_side}",
        f"anchor_detail={args.anchor_frame_detail}",
        f"examples={args.examples_per_task}",
        f"prompt={message_fingerprint(messages)}",
    )
    raw_path = args.cache_dir / "raw" / f"{key}.json"
    if raw_path.exists() and not args.refresh_cache:
        raw = raw_path.read_text(encoding="utf-8")
        api_cache_hit = True
    else:
        raw = client.chat(args.model, messages, max_tokens=args.max_tokens, temperature=args.temperature)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(raw, encoding="utf-8")
        api_cache_hit = False
    raw_map = prediction_map(raw, [x["item_index"] for x in video_items])
    video_preds = {
        item["item_index"]: normalize_prediction(item, raw_map.get(item["item_index"], ""))
        for item in video_items
    }
    report = {
        "video_id": video_id,
        "ok": True,
        "cache": str(raw_path),
        "frames": len(frames),
        "cache_hit": api_cache_hit,
        "frame_cache_hit": frame_cache_hit,
        "source": source,
    }
    return video_preds, report


def run(args: argparse.Namespace) -> None:
    items = load_items(args.test_root)
    if args.video_id:
        keep = set(args.video_id)
        items = [x for x in items if x["video_id"] in keep]
    grouped = list(group_by_video(items).items())
    if args.limit_videos:
        grouped = grouped[: args.limit_videos]
        keep = {vid for vid, _ in grouped}
        items = [x for x in items if x["video_id"] in keep]
    if not grouped:
        raise SystemExit("No Track 8 videos selected. Check --test-root, --media-root, --video-id, and --limit-videos.")
    client = client_from_args(args)
    examples = {
        task: load_train_examples(args.train_root, task, args.examples_per_task)
        for task in ["bcq", "mcq", "open_qa", "temporal_localization"]
    }
    preds: dict[str, str] = {}
    reports = []
    total = len(grouped)
    workers = max(1, int(args.workers))
    if workers == 1:
        for idx, (video_id, video_items) in enumerate(grouped, 1):
            print(f"[{idx}/{total}] {video_id}", flush=True)
            try:
                video_preds, report = predict_video(args, client, examples, video_id, video_items)
            except Exception as exc:
                if not args.continue_on_error:
                    raise
                video_preds = {item["item_index"]: normalize_prediction(item, "") for item in video_items}
                report = {"video_id": video_id, "ok": False, "error": repr(exc)}
                print(f"[done {idx}/{total}] {video_id} status=error source=n/a", flush=True)
            else:
                print(f"[done {idx}/{total}] {video_id} status=ok source={report['source']}", flush=True)
            preds.update(video_preds)
            reports.append(report)
    else:
        print(f"Running {total} videos with {workers} API workers", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_to_video = {
                pool.submit(predict_video, args, client, examples, video_id, video_items): (video_id, video_items)
                for video_id, video_items in grouped
            }
            for done_idx, future in enumerate(as_completed(future_to_video), 1):
                video_id, video_items = future_to_video[future]
                try:
                    video_preds, report = future.result()
                except Exception as exc:
                    if not args.continue_on_error:
                        raise
                    video_preds = {item["item_index"]: normalize_prediction(item, "") for item in video_items}
                    report = {"video_id": video_id, "ok": False, "error": repr(exc)}
                    print(f"[done {done_idx}/{total}] {video_id} status=error source=n/a", flush=True)
                else:
                    print(f"[done {done_idx}/{total}] {video_id} status=ok source={report['source']}", flush=True)
                preds.update(video_preds)
                reports.append(report)
    write_submission(items, preds, args.out_csv)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps({"reports": reports, "out_csv": str(args.out_csv)}, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_csv}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-root", type=Path, default=DEFAULT_TEST_ROOT)
    ap.add_argument("--media-root", type=Path, default=DEFAULT_MEDIA_ROOT)
    ap.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    ap.add_argument("--out-csv", type=Path, default=Path("outputs/track8_final/submission.csv"))
    ap.add_argument("--report-json", type=Path, default=Path("outputs/track8_final/report.json"))
    ap.add_argument("--cache-dir", type=Path, default=Path("outputs/track8_final/cache"))
    ap.add_argument("--reuse-frame-dir", type=Path, default=None, help="Optional read-only directory with existing sampled frames and frames.json per video.")
    ap.add_argument("--frame-cache-dir", type=Path, default=None, help="Optional directory to save newly sampled JPEG frames when reuse-frame-dir is missing a video.")
    ap.add_argument("--limit-videos", type=int, default=0)
    ap.add_argument("--video-id", action="append", default=[], help="Restrict to one video_id. Can be repeated.")
    ap.add_argument("--max-frames", type=int, default=32)
    ap.add_argument("--global-frames", type=int, default=16)
    ap.add_argument("--jpeg-quality", type=int, default=100)
    ap.add_argument("--max-image-side", type=int, default=768)
    ap.add_argument("--anchor-frame-detail", choices=["low", "high"], default="high")
    ap.add_argument("--examples-per-task", type=int, default=3)
    ap.add_argument("--model", default=os.getenv("TRACK3_VLM_MODEL", "gpt-5.5"))
    ap.add_argument("--api-key")
    ap.add_argument("--base-url")
    ap.add_argument("--wire-api", choices=["chat", "responses"], default=os.getenv("TRACK3_WIRE_API") or "chat")
    ap.add_argument("--api-timeout", type=int, default=300)
    ap.add_argument("--api-retries", type=int, default=3)
    ap.add_argument("--reasoning-effort", default=os.getenv("TRACK3_REASONING_EFFORT"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=10, help="Number of videos to process concurrently with API calls.")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--continue-on-error", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
