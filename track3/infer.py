#!/usr/bin/env python3
"""Track 3 traffic anomaly reasoning inference.

This script re-reads each test video with timestamp-aware frame sampling and
asks the VLM to answer all questions for the video from visual evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


from aicity_agent.prompts import root_system_prompt
from aicity_agent import core as z
from aicity_agent.core import client_from_args, collect_anchor_times, load_frame_pack, sample_timestamp_aware_frames, save_frame_pack


DEFAULT_SNAPSHOT = z.DEFAULT_SNAPSHOT
DEFAULT_TEST_JSON = z.DEFAULT_TEST_JSON
DEFAULT_MEDIA_ROOT = z.DEFAULT_MEDIA_ROOT
DEFAULT_EVALUATE = z.DEFAULT_EVALUATE
DEFAULT_TRAIN_ROOT = DEFAULT_SNAPSHOT / "train"
TEXT_STYLE_TASKS = {
    "bcq_openended",
    "mcq_openended",
    "open_qa",
    "causal_linkage",
    "scene_description",
    "temporal_description",
    "video_summarization",
}
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "from", "with",
    "between", "what", "when", "where", "which", "does", "do", "is", "are",
    "video", "traffic", "event", "events", "observed", "describe", "summarize",
    "explain", "relationship", "situation", "happened", "happen", "key",
}
IMPORTANT_TERMS = {
    "collision", "collide", "crash", "impact", "t-bone", "head-on", "rear-end",
    "rollover", "overturn", "flip", "yield", "crosswalk", "intersection", "lane",
    "left-turn", "right-turn", "pedestrian", "motorcycle", "bicycle", "sedan",
    "suv", "van", "truck", "bus", "car", "white", "black", "gray", "grey",
    "red", "blue", "silver", "green", "yellow",
}

def timestamp_strings(text: str) -> list[str]:
    return re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\b", text)


def tokenize(text: str) -> set[str]:
    out: set[str] = set()
    for token in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", text.lower()):
        if len(token) > 1 and token not in STOPWORDS:
            out.add(token)
    return out


def style_score(query: str, train_item: dict[str, Any]) -> float:
    q = tokenize(query)
    t = tokenize(f"{train_item.get('question', '')} {train_item.get('answer', '')}")
    if not q or not t:
        return 0.0
    overlap = len(q & t) / max(1, len(q))
    important = len((q & IMPORTANT_TERMS) & t)
    score = overlap + 0.08 * important
    q_first = query.split("\n", 1)[0].lower()
    t_first = str(train_item.get("question", "")).split("\n", 1)[0].lower()
    if q_first[:45] and q_first[:45] in t_first:
        score += 0.25
    if "compilation" in str(train_item.get("answer", "")).lower() and "compilation" not in query.lower():
        score -= 0.20
    return score


def load_style_index(train_root: Path, tasks: set[str]) -> dict[str, list[dict[str, Any]]]:
    index: dict[str, list[dict[str, Any]]] = {}
    for task in sorted(tasks):
        path = train_root / f"{task}.json"
        if path.exists():
            index[task] = json.loads(path.read_text(encoding="utf-8"))["items"]
    return index


def retrieve_style_examples(
    style_index: dict[str, list[dict[str, Any]]],
    items: list[dict[str, Any]],
    n: int,
) -> dict[str, list[dict[str, str]]]:
    examples: dict[str, list[dict[str, str]]] = {}
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        if item["task_type"] in style_index:
            by_task[item["task_type"]].append(item)
    for task, task_items in by_task.items():
        query = "\n".join(item["question"] for item in task_items)
        ranked = sorted(style_index[task], key=lambda x: style_score(query, x), reverse=True)
        examples[task] = [
            {
                "question": str(x["question"]).split("\n", 1)[0],
                "answer": str(x["answer"]),
            }
            for x in ranked[:n]
        ]
    return examples


def build_messages(
    video_id: str,
    meta: z.VideoMeta,
    frames: list[dict[str, Any]],
    items: list[dict[str, Any]],
    style_examples: dict[str, list[dict[str, str]]] | None = None,
    max_frames: int = 32,
    global_frames: int = 16,
) -> list[dict[str, Any]]:
    compact_items = [
        {"item_index": x["item_index"], "task_type": x["task_type"], "question": x["question"]}
        for x in items
    ]
    anchor_times = sorted(set(t for item in items for t in timestamp_strings(item.get("question", ""))))

    prompt = f"""You are answering human-verified CCTV traffic anomaly-reasoning questions based on traffic surveillance video.

Video id: {video_id}
Duration: {meta.duration:.2f} seconds
Resolution: {meta.width}x{meta.height}
Frame times: {", ".join(frame["time"] for frame in frames)}
Question timestamp anchors: {", ".join(anchor_times) if anchor_times else "none"}
Sampling note: up to {max_frames} ordered frames are sampled from the video. About {global_frames} frames provide global coverage across the full duration, while additional frames are chosen near question timestamp anchors and with light dense coverage for short clips. These are not every video frame, and adjacent shown frames may skip real time.

Training answer style examples, for format only:
{json.dumps(style_examples or {}, ensure_ascii=False, indent=2)}

Questions JSON:
{json.dumps(compact_items, ensure_ascii=False, indent=2)}

Return exactly one valid JSON object:
{{"predictions": [{{"item_index": "...", "prediction": "..."}}]}}

Task format requirements:
- bcq (Event Verification): Binary Yes/No questions.
- bcq_openended (Event Verification with Explanation): Binary Yes/No + explanation.
- mcq (Multiple-Choice QA): Select the correct answer.
- mcq_openended (Multiple-Choice QA with Explanation): Select the correct answer + explanation.
- open_qa (Open-Ended QA): Free-form question about the anomaly. Answer the question type directly with concrete visual cues: actors, trajectory, cause, consequence, vehicle color/type, moving direction, lane number if visible, collision type, trigger, final stopped state, and timestamps when relevant.
- scene_description (Scene Description): Static description of the scene only. Cover camera/viewpoint, road type, lanes, lane markings, traffic signs/signals, surroundings, lighting/weather, and normal road users; do not describe the anomaly.
- video_summarization (Video Summary): Summary of what happened. Write a chronological account: normal traffic, anomaly trigger, impact process, and final stopped or blocked state.
- temporal_localization (Temporal Localization): Identify when the anomaly occurs. Output JSON in the form {{"start": "MM:SS", "end": "MM:SS"}}.
- causal_linkage (Causal Linkage): What caused the anomaly? Explain the first timestamp event, the second timestamp state, the causal or sequential bridge, and the final result.
- temporal_description (Event Description): Describe what happened in the interval. Cover interval-start action, conflict or impact, cause, and immediate aftermath."""
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for frame in frames:
        marker = " anchor" if frame.get("is_anchor") else ""
        content.append({"type": "text", "text": f"Frame at {frame['time']}{marker}:"})
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{frame['image_b64']}", "detail": frame.get("detail", "low")},
        })
    return [
        {"role": "system", "content": root_system_prompt()},
        {"role": "user", "content": content},
    ]

def predict_one(
    args: argparse.Namespace,
    client: z.OpenAICompatibleClient,
    video_id: str,
    items: list[dict[str, Any]],
    style_index: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[dict[str, str], dict[str, Any]]:
    video_path = z.resolve_video(args.media_root, video_id)
    if not video_path.exists():
        if not args.continue_on_error:
            raise FileNotFoundError(f"Missing video for {video_id}: {video_path}")
        preds = {item["item_index"]: z.normalize_prediction(item, z.fallback_prediction(item, True), True) for item in items}
        return preds, {"video_id": video_id, "missing_video": True, "backend": "fallback", "ok": False}
    meta = z.get_video_meta(video_path)
    frames = load_frame_pack(video_id, args.reuse_frame_dir)
    frame_source = "frame_cache" if frames is not None else "sampled"
    if frames is None:
        meta, frames = sample_timestamp_aware_frames(
            video_path,
            items,
            max_frames=args.max_frames,
            global_frames=args.global_frames,
            quality=args.jpeg_quality,
            max_image_side=args.max_image_side,
            sampling_pass=args.sampling_pass,
            anchor_frame_detail=args.anchor_frame_detail,
        )
        save_frame_pack(video_id, frames, args.frame_cache_dir)
    style_examples = retrieve_style_examples(style_index or {}, items, args.examples_per_task) if args.examples_per_task > 0 else {}
    messages = build_messages(video_id, meta, frames, items, style_examples, args.max_frames, args.global_frames)
    key = z.stable_cache_key(
        video_id,
        "unitraffic_track3",
        args.model,
        args.wire_api,
        f"temperature={args.temperature}",
        f"max_tokens={args.max_tokens}",
        f"frames={args.max_frames}",
        f"global={args.global_frames}",
        f"quality={args.jpeg_quality}",
        f"side={args.max_image_side}",
        f"pass={args.sampling_pass}",
        f"anchor_detail={args.anchor_frame_detail}",
        f"examples={args.examples_per_task}",
        f"prompt={z.message_fingerprint(messages)}",
    )
    raw_path = args.cache_dir / "raw" / f"{key}.answers.txt"
    frame_path = args.cache_dir / "frames" / f"{key}.frames.json"
    prompt_path = args.cache_dir / "prompts" / f"{key}.prompt.json"
    if raw_path.exists() and not args.refresh_cache:
        raw = raw_path.read_text(encoding="utf-8")
    else:
        try:
            raw = client.chat(
                model=args.model,
                messages=messages,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
        except Exception as exc:
            if not args.continue_on_error:
                raise
            error_path = args.cache_dir / "errors" / f"{key}.error.json"
            fallback_preds = {
                item["item_index"]: z.normalize_prediction(
                    item,
                    z.fallback_prediction(item, missing_video=False),
                    missing_video=False,
                )
                for item in items
            }
            error_obj = {
                "video_id": video_id,
                "error": repr(exc),
                "video_path": str(video_path),
                "frame_times": [f["time"] for f in frames],
                "questions": [
                    {
                        "item_index": item["item_index"],
                        "task_type": item["task_type"],
                        "question": item["question"],
                    }
                    for item in items
                ],
                "fallback_predictions": [
                    {
                        "item_index": item["item_index"],
                        "task_type": item["task_type"],
                        "prediction": fallback_preds[item["item_index"]],
                    }
                    for item in items
                ],
            }
            z.dump_json(error_obj, error_path)
            if args.trace_jsonl:
                z.append_jsonl(
                    {
                        "video_id": video_id,
                        "input": {
                            "video_path": str(video_path),
                            "duration": meta.duration,
                            "fps": meta.fps,
                            "resolution": [meta.width, meta.height],
                            "sampled_frame_count": len(frames),
                            "sampled_frame_times": [f["time"] for f in frames],
                            "anchor_times_seconds": collect_anchor_times(items, meta.duration),
                        },
                        "output": {
                            "error_cache": str(error_path),
                            "error": repr(exc),
                            "prediction_count": len(fallback_preds),
                            "predictions": [
                                {
                                    "item_index": item["item_index"],
                                    "task_type": item["task_type"],
                                    "prediction": fallback_preds[item["item_index"]],
                                }
                                for item in items
                            ],
                        },
                    },
                    args.trace_jsonl,
                )
            return fallback_preds, {
                "video_id": video_id,
                "missing_video": False,
                "ok": False,
                "error": repr(exc),
                "error_cache": str(error_path),
                "frames": len(frames),
            }
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(raw, encoding="utf-8")
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(json.dumps(z.redact_message_images(messages), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        z.dump_json(
            {
                "video_id": video_id,
                "duration": meta.duration,
                "frame_times": [f["time"] for f in frames],
                "frame_details": [{"time": f["time"], "detail": f.get("detail", "low"), "is_anchor": f.get("is_anchor", False)} for f in frames],
                "frame_count": len(frames),
                "style_example_counts": {task: len(rows) for task, rows in style_examples.items()},
            },
            frame_path,
        )
    pred_map = z.extract_prediction_map(raw, [item["item_index"] for item in items])
    preds = {
        item["item_index"]: z.normalize_prediction(item, pred_map.get(item["item_index"], ""), missing_video=False)
        for item in items
    }
    trace = {
        "video_id": video_id,
        "input": {
            "video_path": str(video_path),
            "duration": meta.duration,
            "fps": meta.fps,
            "resolution": [meta.width, meta.height],
            "frame_count_total": meta.frame_count,
            "sampled_frame_count": len(frames),
            "sampled_frame_times": [f["time"] for f in frames],
            "sampled_frame_details": [
                {"time": f["time"], "detail": f.get("detail", "low"), "is_anchor": f.get("is_anchor", False)}
                for f in frames
            ],
            "anchor_times_seconds": collect_anchor_times(items, meta.duration),
            "questions": [
                {
                    "item_index": item["item_index"],
                    "task_type": item["task_type"],
                    "question": item["question"],
                }
                for item in items
            ],
            "style_example_counts": {task: len(rows) for task, rows in style_examples.items()},
        },
        "output": {
            "raw_cache": str(raw_path),
            "prompt_cache": str(prompt_path),
            "frame_cache": str(frame_path),
            "raw_response_sha1": z.stable_cache_key(raw, length=40),
            "prediction_count": len(preds),
            "frame_source": frame_source,
            "predictions": [
                {
                    "item_index": item["item_index"],
                    "task_type": item["task_type"],
                    "prediction": preds[item["item_index"]],
                }
                for item in items
            ],
        },
    }
    if args.trace_jsonl:
        z.append_jsonl(trace, args.trace_jsonl)
    return preds, {
        "video_id": video_id,
        "missing_video": False,
        "ok": True,
        "raw_cache": str(raw_path),
        "prompt_cache": str(prompt_path),
        "frame_cache": str(frame_path),
        "frames": len(frames),
        "frame_source": frame_source,
    }


def run(args: argparse.Namespace) -> None:
    items = z.load_items(args.test_json)
    grouped = z.group_by_video(items)
    selected = list(grouped.items())
    if args.only_video_list:
        keep = {
            line.strip()
            for line in args.only_video_list.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        }
        selected = [(vid, video_items) for vid, video_items in selected if vid in keep]
        items = [item for item in items if item["video_id"] in keep]
    if args.limit_videos:
        selected = selected[: args.limit_videos]
        keep = {vid for vid, _ in selected}
        items = [item for item in items if item["video_id"] in keep]
    if not selected:
        raise SystemExit("No Track 3 videos selected. Check --test-json, --media-root, --limit-videos, and --only-video-list.")
    client = client_from_args(args)
    style_index = load_style_index(args.train_root, TEXT_STYLE_TASKS) if args.examples_per_task > 0 else {}
    predictions: dict[str, str] = {}
    reports: list[dict[str, Any]] = []
    total = len(selected)
    workers = max(1, int(args.workers))
    if workers == 1:
        for idx, (video_id, video_items) in enumerate(selected, 1):
            print(f"[{idx}/{total}] {video_id}", flush=True)
            try:
                preds, report = predict_one(args, client, video_id, video_items, style_index)
            except Exception as exc:
                if not args.continue_on_error:
                    raise
                preds = {
                    item["item_index"]: z.normalize_prediction(item, z.fallback_prediction(item), False)
                    for item in video_items
                }
                report = {"video_id": video_id, "missing_video": False, "ok": False, "error": repr(exc)}
            predictions.update(preds)
            reports.append(report)
            status = "ok" if report.get("ok", True) else "error"
            print(f"[done {idx}/{total}] {video_id} status={status} source={report.get('frame_source', 'n/a')}", flush=True)
    else:
        print(f"Running {total} videos with workers={workers}", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_to_video = {
                pool.submit(predict_one, args, client, video_id, video_items, style_index): (video_id, video_items)
                for video_id, video_items in selected
            }
            for done_idx, future in enumerate(as_completed(future_to_video), 1):
                video_id, video_items = future_to_video[future]
                try:
                    preds, report = future.result()
                except Exception as exc:
                    if not args.continue_on_error:
                        raise
                    preds = {
                        item["item_index"]: z.normalize_prediction(item, z.fallback_prediction(item), False)
                        for item in video_items
                    }
                    report = {"video_id": video_id, "missing_video": False, "ok": False, "error": repr(exc)}
                predictions.update(preds)
                reports.append(report)
                status = "ok" if report.get("ok", True) else "error"
                print(f"[done {done_idx}/{total}] {video_id} status={status} source={report.get('frame_source', 'n/a')}", flush=True)
    for item in items:
        predictions.setdefault(item["item_index"], z.normalize_prediction(item, z.fallback_prediction(item), False))

    z.write_submission(items, predictions, args.raw_out_csv)
    final_preds = dict(predictions)
    z.write_submission(items, final_preds, args.out_csv)
    z.dump_json(
        {
            "reports": reports,
            "raw_out_csv": str(args.raw_out_csv),
            "task_types": sorted({item["task_type"] for item in items}),
        },
        args.report_json,
    )
    print(f"Wrote raw predictions: {args.raw_out_csv}")
    print(f"Wrote final:  {args.out_csv}")
    if args.validate:
        cmd = [sys.executable, str(args.evaluate_py), "--gt", str(args.test_json), "--submission", str(args.out_csv), "--validate"]
        subprocess.run(cmd, check=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-json", type=Path, default=DEFAULT_TEST_JSON)
    ap.add_argument("--media-root", type=Path, default=DEFAULT_MEDIA_ROOT)
    ap.add_argument("--evaluate-py", type=Path, default=DEFAULT_EVALUATE)
    ap.add_argument("--train-root", type=Path, default=DEFAULT_TRAIN_ROOT)
    ap.add_argument("--raw-out-csv", type=Path, default=Path("outputs/track3_final/raw_submission.csv"))
    ap.add_argument("--out-csv", type=Path, default=Path("outputs/track3_final/submission.csv"))
    ap.add_argument("--report-json", type=Path, default=Path("outputs/track3_final/report.json"))
    ap.add_argument("--trace-jsonl", type=Path, default=Path("outputs/track3_final/trace.jsonl"))
    ap.add_argument("--cache-dir", type=Path, default=Path("outputs/track3_final/cache"))
    ap.add_argument("--reuse-frame-dir", type=Path, default=None, help="Optional read-only reusable frame cache.")
    ap.add_argument("--frame-cache-dir", type=Path, default=None, help="Directory for newly sampled reusable frame packs.")
    ap.add_argument("--limit-videos", type=int, default=0)
    ap.add_argument("--only-video-list", type=Path, default=None, help="Optional newline-separated video_id allowlist for retry runs.")
    ap.add_argument("--max-frames", type=int, default=32)
    ap.add_argument("--global-frames", type=int, default=16)
    ap.add_argument("--jpeg-quality", type=int, default=100)
    ap.add_argument("--max-image-side", type=int, default=768, help="Resize frames so the longest side is at most this value before JPEG encoding. 0 disables resizing.")
    ap.add_argument("--sampling-pass", type=int, default=0, help="Deterministic sampling phase for optional multi-sample runs.")
    ap.add_argument("--anchor-frame-detail", choices=["low", "high"], default="low", help="Use high image detail for frames near question timestamp anchors.")
    ap.add_argument("--examples-per-task", type=int, default=3)
    ap.add_argument("--model", default=os.getenv("TRACK3_VLM_MODEL") or os.getenv("TRACK3_LLM_MODEL", "gpt-5.5"))
    ap.add_argument("--api-key")
    ap.add_argument("--base-url")
    ap.add_argument("--wire-api", choices=["chat", "responses"], default=os.getenv("TRACK3_WIRE_API") or "chat")
    ap.add_argument("--api-timeout", type=int, default=300)
    ap.add_argument("--api-retries", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10, help="Number of videos to process concurrently with API calls.")
    ap.add_argument("--reasoning-effort", default=os.getenv("TRACK3_REASONING_EFFORT"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=7000)
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--continue-on-error", action="store_true")
    ap.add_argument("--validate", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
