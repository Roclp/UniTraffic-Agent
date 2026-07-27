# UniTraffic-Agent
UniTraffic-Agent: Unified Traffic Video Reasoning for AI City Challenge 2026 Track 3 with Two Out-of-Domain Evaluations.

Official code release for the MR-CAS submission to AI City Challenge 2026.
The system uses one OpenAI-compatible multimodal language-model interface for
three video-understanding evaluations:

- Track 3 / TAR: traffic anomaly reasoning.
- Track 7 / FETV: fisheye traffic-violation recognition.
- Track 8 / PSI VQA: pedestrian intention and driver-decision reasoning.

The final official results are:

| Evaluation | Team | Rank | Final score | Released entry point |
|---|---:|---:|---:|---|
| Track 3 / TAR | 139 | 16 | 0.5780 | `python -m aicity_agent track3` |
| Track 7 / FETV | 139 | 2 | 0.4884 | `python -m aicity_agent track7` |
| Track 8 / PSI VQA | 139 | 4 | 64.4161 | `python -m aicity_agent track8` |

Official references:

- Track description: <https://www.aicitychallenge.org/2026-track3/>
- Paper and release requirement: <https://www.aicitychallenge.org/2026-paper-submission/>
- TAR dataset: <https://huggingface.co/datasets/nvidia/PhysicalAI-Traffic-Anomaly-Reasoning>
- PSI VQA dataset: <https://huggingface.co/datasets/ise-ice-lab/PSI_VQA>

## Method Summary

Each video is converted into an ordered timestamped frame pack. All questions
or output fields for one video are placed in one task contract and answered in
one multimodal request. The release includes:

1. timestamp-aware global and anchor frame sampling;
2. task-specific JSON or CSV output contracts;
3. lexical training-example retrieval for TAR text answers;
4. deterministic output normalization and validation;
5. frame and API-response caches for resumable inference.

Shared infrastructure lives in `aicity_agent/core.py`. Each track owns only its
data adapter, prompt, prediction normalization, and official output writer.
Track 7 and Track 8 do not import Track 3 implementation details. All runs use
the same unified CLI:

```bash
python -m aicity_agent track3 --help
python -m aicity_agent track7 --help
python -m aicity_agent track8 --help
```

The release generates one prediction per item from a single task entry point
and uses no private test labels.

## Repository Layout

```text
.
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- .env.example
|-- aicity_agent/
|   |-- __main__.py
|   |-- core.py
|   |-- prompts.py
|   `-- __init__.py
|-- track3/
|   `-- infer.py
|-- track7/
|   `-- infer.py
`-- track8/
    `-- infer.py
```

## Environment

Python 3.10 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The inference backend must expose OpenAI-compatible Chat Completions or
Responses endpoints and accept image inputs. Copy the environment template and
set credentials locally:

```bash
cp .env.example .env
# Edit .env. Never commit it.
set -a
source .env
set +a
```

The official runs used the model identifier `gpt-5.5` for primary inference.
A small number of transient failed requests were rerun with `gpt-5.4` while
keeping all successful primary responses unchanged. The release commands stop
on an unrecovered request so a partial run cannot be mistaken for a reproduced
result. Model access and endpoint behavior are controlled by the API provider.
Sampling, prompts, parsing, and output normalization are deterministic, but
hosted model updates can cause small prediction differences.

## API and Prompt Configuration

The inference code uses a hosted OpenAI-compatible multimodal API. The API is
used only as the video-language reasoning backend: each request receives the
sampled video frames, timestamp metadata, the question or field contract, and
the task prompt, then returns a JSON object that is normalized into the official
submission format. The release does not train or fine-tune a local model.

Provider-specific values are read from environment variables or equivalent CLI
arguments:

| Item | Setting |
|---|---|
| API protocol | OpenAI-compatible `chat` endpoint by default; `responses` is also supported |
| API key | `TRACK3_API_KEY`, or `OPENAI_API_KEY` as fallback |
| Base URL | `TRACK3_BASE_URL`, or provider default when unset |
| Primary model id | `TRACK3_VLM_MODEL`, default `gpt-5.5` |
| Retry model id | `gpt-5.4` was used only to rerun failed primary requests |
| System prompt | `aicity_agent/prompts.py::ROOT_SYSTEM_PROMPT` |
| Track prompts | `track3/infer.py::build_messages`, `track7/infer.py::build_messages`, `track8/infer.py::build_messages` |

The final released defaults are:

| Evaluation | Model | Frames | Global frames | JPEG | Max side | Examples | Temperature | Max tokens | API retries | Workers |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Track 3 / TAR | `gpt-5.5` | 32 | 16 | 100 | 768 | 3 | 0.0 | 7000 | 3 | 10 |
| Track 7 / FETV | `gpt-5.5` | 32 | 16 | 100 | 768 | 2 | 0.0 | 2500 | 3 | 10 |
| Track 8 / PSI VQA | `gpt-5.5` | 32 | 16 | 100 | 768 | 3 | 0.0 | 5000 | 3 | 10 |

Frame preprocessing decodes each video, samples a timestamped frame pack, resizes
frames only when `--max-image-side` is positive, encodes them as JPEG, and sends
the images as base64 data URLs. The sampler always includes global coverage
across the full clip and can add denser frames near timestamp cues when the task
contains them. Frame packs are saved under `--frame-cache-dir` and can be reused
with `--reuse-frame-dir` so prompt or model reruns use the same visual evidence.

## Data Preparation

### Track 3 / TAR

Download the official Hugging Face release and run its video download script.
The code expects:

```text
TAR_SNAPSHOT/
|-- train/
|   |-- bcq.json
|   |-- bcq_openended.json
|   |-- mcq.json
|   |-- mcq_openended.json
|   |-- open_qa.json
|   |-- scene_description.json
|   |-- video_summarization.json
|   |-- temporal_localization.json
|   |-- causal_linkage.json
|   `-- temporal_description.json
`-- test/
    |-- test.json
    `-- evaluate.py

TAR_MEDIA_ROOT/
`-- tar_test/...mp4
```

The official leaderboard removed `temporal_localization` from the final TAR
mean score on July 1, 2026. The annotations and released code still generate
that task for completeness.

### Track 7 / FETV

Set `FETV_VIDEO_ROOT` to the directory containing the official `*.mp4` clips.
The fixed question schema is embedded in `track7/infer.py`.

### Track 8 / PSI VQA

After accepting the dataset agreement, arrange the gated PSI VQA release as:

```text
PSI_DATA_ROOT/
|-- train/
|-- test_public/
|   |-- videos/
|   `-- *_questions.json
```

The dataset remains subject to its academic and non-commercial restrictions.

## Reproduce Final Submissions

Run commands from the repository root. Each command writes a report, raw API
cache, reusable frame cache, and official submission file under `outputs/`.

### Track 3

```bash
export TAR_SNAPSHOT=/path/to/PhysicalAI-Traffic-Anomaly-Reasoning
export TAR_MEDIA_ROOT=/path/to/downloaded/tar/videos
python -m aicity_agent track3 \
  --test-json "$TAR_SNAPSHOT/test/test.json" \
  --media-root "$TAR_MEDIA_ROOT" \
  --evaluate-py "$TAR_SNAPSHOT/test/evaluate.py" \
  --train-root "$TAR_SNAPSHOT/train" \
  --raw-out-csv outputs/track3_final/raw_submission.csv \
  --out-csv outputs/track3_final/submission.csv \
  --report-json outputs/track3_final/report.json \
  --trace-jsonl outputs/track3_final/trace.jsonl \
  --cache-dir outputs/track3_final/cache \
  --frame-cache-dir outputs/track3_final/frames \
  --max-frames 32 \
  --global-frames 16 \
  --jpeg-quality 100 \
  --max-image-side 768 \
  --examples-per-task 3 \
  --workers 10 \
  --api-retries 3 \
  --validate
```

Output: `outputs/track3_final/submission.csv`.

Final settings: retrieval-style open-slot prompt, 32 maximum frames, 16 global
frames, JPEG quality 100, 768-pixel maximum image side, three lexically
retrieved same-task training examples per task, and 10 video-level API workers.

Final component scores reported by the official leaderboard:

| Mean | BCQ | MCQ | BCQ OE | MCQ OE | Open QA | Causal | Scene | Temporal description | Summary |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5780 | 0.9187 | 0.9500 | 0.5585 | 0.9604 | 0.4042 | 0.4192 | 0.2667 | 0.3248 | 0.3992 |

### Track 7

```bash
export FETV_VIDEO_ROOT=/path/to/FETV_public_clips
python -m aicity_agent track7 \
  --video-root "$FETV_VIDEO_ROOT" \
  --output-json outputs/track7_final/submission.json \
  --report-json outputs/track7_final/report.json \
  --cache-dir outputs/track7_final/cache \
  --frame-cache-dir outputs/track7_final/frames \
  --max-frames 32 \
  --global-frames 16 \
  --jpeg-quality 100 \
  --max-image-side 768 \
  --workers 10 \
  --api-retries 3
```

Output: `outputs/track7_final/submission.json`.

Final settings: 32 maximum frames, 16 global frames, JPEG quality 100,
768-pixel maximum image side, and 10 video-level API workers.

### Track 8

```bash
export PSI_DATA_ROOT=/path/to/PSI_VQA
python -m aicity_agent track8 \
  --test-root "$PSI_DATA_ROOT/test_public" \
  --media-root "$PSI_DATA_ROOT/test_public/videos" \
  --train-root "$PSI_DATA_ROOT/train" \
  --out-csv outputs/track8_final/submission.csv \
  --report-json outputs/track8_final/report.json \
  --cache-dir outputs/track8_final/cache \
  --frame-cache-dir outputs/track8_final/frames \
  --max-frames 32 \
  --global-frames 16 \
  --jpeg-quality 100 \
  --max-image-side 768 \
  --workers 10 \
  --api-retries 3
```

Output: `outputs/track8_final/submission.csv`.

Final settings: 32 maximum frames, 16 global frames, JPEG quality 100,
768-pixel maximum image side, three representative examples per task, and 10
video-level API workers.

## Caching and Failed Requests

Frame caches are independent of prompt and model caches. Reusing a frame cache
keeps the visual evidence fixed across reruns. API responses are keyed by video,
model, API protocol, generation settings, sampling parameters, and a fingerprint
of the exact message payload sent to the model.

The release commands fail when an item cannot be completed after the configured
API retries. This prevents a partial or fallback-only submission from being
mistaken for a reproduced result. Increase `API_RETRIES` or rerun the same
command; completed API-cache entries are reused.

## Validation and Smoke Test

```bash
python -m py_compile aicity_agent/*.py track3/*.py track7/*.py track8/*.py
python -m aicity_agent track3 --help
python -m aicity_agent track7 --help
python -m aicity_agent track8 --help
python -m aicity_agent validate track3 outputs/track3_final/submission.csv
python -m aicity_agent validate track7 outputs/track7_final/submission.json
python -m aicity_agent validate track8 outputs/track8_final/submission.csv
```

## License and Data Terms

Source code is released under the MIT License. Dataset annotations, videos, and
embedded public examples retain their original licenses and terms. This release
does not redistribute challenge videos, test annotations, hidden annotations, or
manual labels. Public training annotations are used only for prompt examples and
lexical style retrieval.
