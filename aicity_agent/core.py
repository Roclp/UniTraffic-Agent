"""Shared core for UniTraffic-Agent.

The release keeps one common implementation for API calls, video sampling,
caching, CSV/JSON I/O, and TAR normalization. Track-specific files only define
their prompt, schema, and output adapter.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


DEFAULT_SNAPSHOT = Path(os.getenv("TAR_SNAPSHOT", "data/tar"))
DEFAULT_TEST_JSON = DEFAULT_SNAPSHOT / "test" / "test.json"
DEFAULT_EVALUATE = DEFAULT_SNAPSHOT / "test" / "evaluate.py"
DEFAULT_MEDIA_ROOT = Path(os.getenv("TAR_MEDIA_ROOT", "data/tar/videos"))


@dataclass
class VideoMeta:
    duration: float
    fps: float
    width: int
    height: int
    frame_count: int


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def append_jsonl(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def write_submission(items: list[dict[str, Any]], predictions: dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["item_index", "prediction"])
        writer.writeheader()
        for item in items:
            writer.writerow({"item_index": item["item_index"], "prediction": predictions[item["item_index"]]})


def stable_cache_key(*parts: Any, length: int = 16) -> str:
    payload = "|".join(str(part) for part in parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:length]


def redact_message_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    redacted = json.loads(json.dumps(messages, ensure_ascii=False))
    for message in redacted:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") != "image_url":
                continue
            image_url = part.get("image_url")
            if not isinstance(image_url, dict):
                continue
            url = str(image_url.get("url", ""))
            image_url["url_sha1"] = stable_cache_key(url, length=40)
            image_url["url_bytes"] = len(url.encode("utf-8"))
            image_url["url"] = "<redacted-data-url>"
    return redacted


def message_fingerprint(messages: list[dict[str, Any]], length: int = 16) -> str:
    payload = json.dumps(redact_message_images(messages), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return stable_cache_key(payload, length=length)


def load_items(test_json: Path) -> list[dict[str, Any]]:
    return list(load_json(test_json)["items"])


def group_by_video(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        grouped[item["video_id"]].append(item)
    return dict(grouped)


def resolve_video(media_root: Path, video_id: str) -> Path:
    return media_root / video_id


def fmt_time(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    if abs(rest - round(rest)) < 0.01:
        return f"{minutes:02d}:{int(round(rest)):02d}"
    return f"{minutes:02d}:{rest:05.2f}"


def get_video_meta(video_path: Path) -> VideoMeta:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    duration = frame_count / fps if fps > 0 else 0.0
    return VideoMeta(duration=duration, fps=fps, width=width, height=height, frame_count=frame_count)


class OpenAICompatibleClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        wire_api: str = "chat",
        timeout: int = 180,
        retries: int = 3,
        reasoning_effort: str | None = None,
        store: bool = False,
        strict_json: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.wire_api = wire_api
        self.timeout = timeout
        self.retries = retries
        self.reasoning_effort = reasoning_effort
        self.store = store
        self.strict_json = strict_json

    def chat(self, model: str, messages: list[dict[str, Any]], max_tokens: int, temperature: float) -> str:
        if self.wire_api == "responses":
            return self._responses(model, messages, max_tokens=max_tokens, temperature=temperature)
        return self._chat_completions(model, messages, max_tokens=max_tokens, temperature=temperature)

    def _endpoint(self, leaf: str) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/{leaf}"
        return f"{self.base_url}/v1/{leaf}"

    def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                if resp.status_code == 429 and attempt < self.retries:
                    time.sleep(min(120, 20 * attempt))
                    continue
                if resp.status_code >= 500 and attempt < self.retries:
                    time.sleep(min(60, 5 * attempt))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:1000]}")
                return resp.json()
            except Exception as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(min(60, 5 * attempt))
        raise RuntimeError(f"API call failed after {self.retries} attempts: {last_error}")

    def _chat_completions(self, model: str, messages: list[dict[str, Any]], max_tokens: int, temperature: float) -> str:
        payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if self.strict_json:
            payload["response_format"] = {"type": "json_object"}
        data = self._post(self._endpoint("chat/completions"), payload)
        return data["choices"][0]["message"]["content"]

    def _responses(self, model: str, messages: list[dict[str, Any]], max_tokens: int, temperature: float) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "input": responses_input_from_chat_messages(messages),
            "max_output_tokens": max_tokens,
            "store": self.store,
        }
        if self.strict_json:
            payload["text"] = {"format": {"type": "json_object"}}
        if temperature is not None:
            payload["temperature"] = temperature
        if self.reasoning_effort:
            payload["reasoning"] = {"effort": self.reasoning_effort}
        return extract_responses_text(self._post(self._endpoint("responses"), payload))


def responses_input_from_chat_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content", "")
        if isinstance(content, str):
            converted_content = [{"type": "input_text", "text": content}]
        else:
            converted_content = []
            for part in content:
                if part.get("type") == "text":
                    converted_content.append({"type": "input_text", "text": part.get("text", "")})
                elif part.get("type") == "image_url":
                    converted_content.append({"type": "input_image", "image_url": part.get("image_url", {}).get("url", "")})
        converted.append({"role": message.get("role", "user"), "content": converted_content})
    return converted


def extract_responses_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    texts: list[str] = []
    for item in data.get("output", []) or []:
        for part in item.get("content", []) or []:
            if isinstance(part.get("text"), str):
                texts.append(part["text"])
            elif isinstance(part.get("output_text"), str):
                texts.append(part["output_text"])
    if texts:
        return "\n".join(texts)
    raise RuntimeError(f"Could not extract text from Responses API payload keys={sorted(data.keys())}")


def client_from_args(args: argparse.Namespace) -> OpenAICompatibleClient:
    api_key = getattr(args, "api_key", None) or os.getenv("TRACK3_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing API key. Set TRACK3_API_KEY or OPENAI_API_KEY.")
    base_url = getattr(args, "base_url", None) or os.getenv("TRACK3_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    wire_api = getattr(args, "wire_api", None) or os.getenv("TRACK3_WIRE_API") or os.getenv("OPENAI_WIRE_API") or "chat"
    return OpenAICompatibleClient(
        base_url=base_url,
        api_key=api_key,
        wire_api=wire_api,
        timeout=int(getattr(args, "api_timeout", 300)),
        retries=int(getattr(args, "api_retries", 3)),
        reasoning_effort=getattr(args, "reasoning_effort", None),
        store=not bool(getattr(args, "disable_response_storage", True)),
        strict_json=bool(getattr(args, "strict_json", True)),
    )


def _frame_cache_dir(identifier: str, root: Path) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", identifier).strip("._") or "video"
    return root / safe


def save_frame_pack(identifier: str, frames: list[dict[str, Any]], root: Path | None) -> None:
    if root is None:
        return
    cache_dir = _frame_cache_dir(identifier, root)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, frame in enumerate(frames):
        filename = f"{index:03d}_{frame.get('time', 'frame').replace(':', '-')}.jpg"
        (cache_dir / filename).write_bytes(base64.b64decode(frame["image_b64"]))
        manifest.append({"index": index, **{k: v for k, v in frame.items() if k != "image_b64"}, "image": filename})
    (cache_dir / "frames.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_frame_pack(identifier: str, root: Path | None) -> list[dict[str, Any]] | None:
    if root is None:
        return None
    cache_dir = _frame_cache_dir(identifier, root)
    manifest_path = cache_dir / "frames.json"
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = data.get("frames", []) if isinstance(data, dict) else data
        frames = []
        for row in manifest:
            image_path = cache_dir / (row.get("image") or row.get("file"))
            frame = {k: v for k, v in row.items() if k not in {"index", "image", "file"}}
            frame["image_b64"] = base64.b64encode(image_path.read_bytes()).decode("ascii")
            frames.append(frame)
        return frames or None
    except (KeyError, OSError, ValueError, TypeError):
        return None


def timestamp_strings(text: str) -> list[str]:
    return re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\b", text)


def parse_prompt_time(timestamp: str, duration: float | None = None) -> float:
    parts = timestamp.split(":")
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    if len(parts) == 3:
        official = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        if duration is not None and official <= duration + 2:
            return official
        if parts[0] == "00":
            return int(parts[1]) * 60 + float(parts[2]) / 100.0
        return official
    return float(timestamp)


def collect_anchor_times(items: list[dict[str, Any]], duration: float) -> list[float]:
    times: list[float] = []
    for item in items:
        for timestamp in timestamp_strings(str(item.get("question", ""))):
            try:
                value = parse_prompt_time(timestamp, duration)
            except (TypeError, ValueError):
                continue
            if -0.5 <= value <= duration + 0.5:
                times.append(min(max(value, 0.0), duration))
    return sorted(set(round(value, 2) for value in times))


def _jpeg_frame(capture: Any, meta: VideoMeta, seconds: float, quality: int, max_image_side: int) -> dict[str, Any] | None:
    import cv2

    seconds = min(max(seconds, 0.0), max(0.0, meta.duration))
    frame_index = int(round(seconds * meta.fps)) if meta.fps > 0 else 0
    frame_index = min(max(frame_index, 0), max(0, meta.frame_count - 1))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = capture.read()
    if not ok or frame is None:
        return None
    if max_image_side > 0:
        height, width = frame.shape[:2]
        longest = max(width, height)
        if longest > max_image_side:
            scale = max_image_side / float(longest)
            size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    actual_seconds = frame_index / meta.fps if meta.fps > 0 else seconds
    return {
        "frame_index": frame_index,
        "time_seconds": actual_seconds,
        "time": fmt_time(actual_seconds),
        "image_b64": base64.b64encode(encoded.tobytes()).decode("ascii"),
    }


def sample_timestamp_aware_frames(
    video_path: Path,
    items: list[dict[str, Any]],
    max_frames: int,
    global_frames: int,
    quality: int,
    max_image_side: int = 0,
    sampling_pass: int = 0,
    anchor_frame_detail: str = "low",
) -> tuple[VideoMeta, list[dict[str, Any]]]:
    import cv2

    meta = get_video_meta(video_path)
    if meta.frame_count <= 0:
        raise RuntimeError(f"Video has no frames: {video_path}")
    times: list[float] = []
    phase = 0.0 if sampling_pass <= 0 else (sampling_pass % max(1, global_frames)) / max(1, global_frames)
    if global_frames <= 1:
        times.append(0.0)
    elif sampling_pass <= 0:
        times.extend(i * max(0.0, meta.duration) / max(1, global_frames - 1) for i in range(global_frames))
    else:
        times.extend((i + phase) * max(0.0, meta.duration) / max(1, global_frames) for i in range(global_frames))
        times.extend([0.0, meta.duration])
    anchors = collect_anchor_times(items, meta.duration)
    for anchor in anchors:
        times.extend(anchor + offset for offset in (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0))
    step = 1.0 if meta.duration <= 12 else 1.5 if meta.duration <= 24 else 2.0
    current = phase * step if sampling_pass > 0 else 0.0
    while current <= meta.duration + 1e-6:
        times.append(current)
        current += step
    unique = sorted({round(min(max(value, 0.0), meta.duration), 2) for value in times})
    if len(unique) > max_frames:
        must_keep = {0.0, round(meta.duration, 2)}
        for anchor in anchors:
            for offset in (-0.5, 0.0, 0.5):
                must_keep.add(round(min(max(anchor + offset, 0.0), meta.duration), 2))
        keep = {value for value in unique if value in must_keep}
        ranked = sorted((value for value in unique if value not in keep), key=lambda v: min((abs(v - a) for a in anchors), default=meta.duration))
        for value in ranked:
            if len(keep) >= max_frames:
                break
            keep.add(value)
        if len(keep) < max_frames:
            spread = [i * meta.duration / max(1, max_frames - 1) for i in range(max_frames)]
            ranked = sorted((value for value in unique if value not in keep), key=lambda v: min(abs(v - target) for target in spread))
            for value in ranked:
                if len(keep) >= max_frames:
                    break
                keep.add(value)
        unique = sorted(keep)
    capture = cv2.VideoCapture(str(video_path))
    frames: list[dict[str, Any]] = []
    seen_indices: set[int] = set()
    for seconds in unique:
        frame = _jpeg_frame(capture, meta, seconds, quality, max_image_side)
        if not frame or frame["frame_index"] in seen_indices:
            continue
        seen_indices.add(frame["frame_index"])
        is_anchor = any(abs(frame["time_seconds"] - anchor) <= 0.55 for anchor in anchors)
        frame["detail"] = "high" if anchor_frame_detail == "high" and is_anchor else "low"
        frame["is_anchor"] = is_anchor
        frames.append(frame)
    capture.release()
    if not frames:
        raise RuntimeError(f"Could not sample frames from {video_path}")
    frames.sort(key=lambda frame: frame["time_seconds"])
    return meta, frames


def extract_json_obj(text: str) -> Any | None:
    s = str(text).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", s, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(s[start:end + 1])
        except json.JSONDecodeError:
            return None
    return None


def extract_prediction_map(raw: str, expected_item_indices: list[str] | None = None) -> dict[str, str]:
    obj = extract_json_obj(raw)
    out: dict[str, str] = {}
    if isinstance(obj, dict) and isinstance(obj.get("predictions"), list):
        expected = expected_item_indices or []
        ordered_values: list[str] = []
        for row in obj["predictions"]:
            if isinstance(row, dict) and "item_index" in row and "prediction" in row:
                value = row["prediction"]
                value_text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
                key = str(row["item_index"])
                ordered_values.append(value_text)
                if not expected or key in expected:
                    out[key] = value_text
        if expected and len(ordered_values) == len(expected):
            for idx, value_text in zip(expected, ordered_values):
                out.setdefault(idx, value_text)
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if key != "predictions":
                out[str(key)] = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return out


def normalize_yesno(text: str) -> str | None:
    match = re.match(r"^(yes|no)\b", str(text).strip(), flags=re.IGNORECASE)
    if not match:
        match = re.search(r"\b(yes|no)\b", str(text), flags=re.IGNORECASE)
    if not match:
        return None
    return "Yes" if match.group(1).lower() == "yes" else "No"


def normalize_letter(text: str) -> str | None:
    s = str(text).strip()
    match = re.match(r"^\(?([A-Da-d])\)?[).\s,:-]?", s)
    if not match and re.fullmatch(r"[A-Da-d]", s):
        match = re.match(r"([A-Da-d])", s)
    if not match:
        match = re.search(r"\b([A-D])\b", s)
    return match.group(1).upper() if match else None


def normalize_timestamp(value: Any) -> str | None:
    s = str(value).strip().strip('"').strip("'")
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return fmt_time(float(s))
    match = re.fullmatch(r"(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", s)
    if match:
        if match.group(1) is not None:
            total = int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
            return fmt_time(total)
        return f"{int(match.group(2)):02d}:{float(match.group(3)):05.2f}".replace(".00", "")
    return None


def normalize_temporal(text: str) -> str | None:
    obj = extract_json_obj(str(text))
    if not isinstance(obj, dict) or "start" not in obj or "end" not in obj:
        return None
    start = normalize_timestamp(obj["start"])
    end = normalize_timestamp(obj["end"])
    if start is None or end is None:
        return None
    return json.dumps({"start": start, "end": end}, ensure_ascii=False)


def clean_open_text(text: str) -> str:
    s = str(text).strip()
    s = re.sub(r"^```(?:text)?\s*|\s*```$", "", s, flags=re.IGNORECASE | re.DOTALL).strip()
    s = re.sub(r"^\s*[-*]\s+", "", s)
    return re.sub(r"\s+", " ", s)


def first_option_letter(question: str) -> str | None:
    letters = re.findall(r"^\s*([A-D])\)", question, flags=re.MULTILINE)
    return letters[0] if letters else None


def time_range_from_question(question: str) -> tuple[str | None, str | None]:
    times = re.findall(r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?\b", question)
    if len(times) >= 2:
        return normalize_timestamp(times[0]), normalize_timestamp(times[1])
    return None, None


def fallback_prediction(item: dict[str, Any], missing_video: bool = False) -> str:
    task = item["task_type"]
    question = item["question"]
    if task == "bcq":
        return "No"
    if task == "bcq_openended":
        return "No. The stated event is not visible because the referenced video clip is unavailable." if missing_video else "No. The stated event is not clearly visible in the sampled frames."
    if task == "mcq":
        return first_option_letter(question) or "A"
    if task == "mcq_openended":
        return f"{first_option_letter(question) or 'A'}. The selected option best matches the visible traffic event."
    if task == "temporal_localization":
        start, end = time_range_from_question(question)
        return json.dumps({"start": start or "00:00", "end": end or "00:01"})
    if missing_video:
        return "The referenced video clip is unavailable, so no specific visual event can be described."
    if task == "scene_description":
        return "The video appears to show a traffic surveillance scene with road users moving through an urban roadway or intersection."
    if task == "video_summarization":
        return "The clip shows traffic activity with a likely abnormal interaction between vehicles. The exact sequence should be verified visually before submission."
    if task == "causal_linkage":
        return "The earlier event appears to create the later traffic situation by changing the vehicles' trajectories and causing an obstruction or aftermath."
    if task == "temporal_description":
        return "During the referenced interval, the relevant vehicles interact in the roadway and the abnormal event develops into its immediate aftermath."
    return "The traffic event involves abnormal vehicle interaction and its immediate aftermath."


def normalize_prediction(item: dict[str, Any], pred: str, missing_video: bool = False) -> str:
    task = item["task_type"]
    if not str(pred).strip():
        pred = fallback_prediction(item, missing_video=missing_video)
    if task == "bcq":
        return normalize_yesno(pred) or fallback_prediction(item, missing_video)
    if task == "bcq_openended":
        yn = normalize_yesno(pred)
        text = clean_open_text(pred)
        if yn and not text.lower().startswith(yn.lower()):
            text = f"{yn}. {text}"
        return text or fallback_prediction(item, missing_video)
    if task == "mcq":
        return normalize_letter(pred) or fallback_prediction(item, missing_video)
    if task == "mcq_openended":
        letter = normalize_letter(pred) or first_option_letter(item["question"]) or "A"
        text = clean_open_text(pred)
        if not text.startswith(letter):
            text = f"{letter}. {text}"
        return text
    if task == "temporal_localization":
        return normalize_temporal(pred) or fallback_prediction(item, missing_video)
    text = clean_open_text(pred)
    return text or fallback_prediction(item, missing_video)
