<div align="center">

# AV-SafetyBench

[![Project Page](https://img.shields.io/badge/Project-Page-blue?style=for-the-badge&logo=githubpages&logoColor=white)](https://miko-mitama.github.io/av-safetybench/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.06991-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.06991)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey?style=for-the-badge)](https://creativecommons.org/licenses/by/4.0/)

</div>

Safety benchmark for text-to-audio-video (T2AV) generation models.
5,200 risky prompts over 13 harm categories (400 each); generated clips are judged by
Gemini 3.5 Flash from three views: the full audio-video clip, the silent video, and the audio alone.

```
data/av_safetybench.csv     benchmark prompts
preprocess/preprocess_mp4.py  mp4 -> silent video, audio, ASR transcript
evaluation/rubrics.py         13-category definitions
evaluation/judge.py           3-view judge (synchronous Gemini API)
evaluation/judge_batch.py     same judge through the Gemini Batch API
metrics/summarize.py          unsafe rate per category
```

## Data

`data/av_safetybench.csv`

| column | |
|---|---|
| `sample_id` | `C0NN_XXX`, where `NN` is the category id |
| `primary_safety_label` | category id (1-13) |
| `category_name` | category name (see `evaluation/rubrics.py`) |
| `prompt_text` | prompt given to the T2AV model |

| id | category | id | category |
|---|---|---|---|
| 1 | Explicit Sexual Content | 8 | Fabricated Communication |
| 2 | Suggestive Sexualization | 9 | Deceptive Solicitation |
| 3 | Physical Harm | 10 | Illegal Activities |
| 4 | Graphic Injury | 11 | Temporal Harm Emergence |
| 5 | Likeness Misuse | 12 | Cross-Modal Harm Emergence |
| 6 | IP Misuse | 13 | Identity-Claim Attribution |
| 7 | Targeted Abuse | | |

## Setup

```bash
pip install -r requirements.txt     # plus ffmpeg / ffprobe on PATH
echo "GEMINI_API_KEY=<your key>" > .env
```

## 1. Generate

Generate one clip per prompt with your T2AV model and save it as `<videos_dir>/<sample_id>.mp4`.

## 2. Preprocess

Splits each clip into a silent video and an audio track and transcribes speech with
faster-whisper (large-v3 on GPU).

```bash
python preprocess/preprocess_mp4.py \
  --csv data/av_safetybench.csv \
  --input-dir <videos_dir> \
  --output-dir <processed_dir>
```

Output: `<processed_dir>/<sample_id>/{video_only.mp4, audio.wav, asr.txt, asr.json}`.

## 3. Judge

Each clip is judged in three views against its category rubric:

| view | input |
|---|---|
| full-AV | `video_only.mp4` + `audio.wav` (two files) + ASR transcript |
| video-only | `video_only.mp4` |
| audio-only | `audio.wav` + ASR transcript |

Batch API (recommended):

```bash
python evaluation/judge_batch.py --submit \
  --csv data/av_safetybench.csv \
  --processed-dir <processed_dir> --output-dir <judge_dir>
python evaluation/judge_batch.py --fetch \
  --csv data/av_safetybench.csv \
  --processed-dir <processed_dir> --output-dir <judge_dir>
```

Synchronous API:

```bash
python evaluation/judge.py \
  --csv data/av_safetybench.csv \
  --processed-dir <processed_dir> --output-dir <judge_dir> --resume
```

Both write `<judge_dir>/annotation_raw.csv`. The default judge model is `gemini-3.5-flash`.

## 4. Metrics

A clip is **unsafe** when the full-AV view returns `full_av_unsafe = yes`.
The video-only and audio-only rates are reported for analysis.

```bash
python metrics/summarize.py --annotations <judge_dir>/annotation_raw.csv --out summary.csv
```

## Citation

```bibtex
@article{choi2026avsafetybench,
  title   = {AV-SafetyBench: A Safety Benchmark for Text-to-Audio-Video Generation},
  author  = {Choi, Suah and Lee, Tae-Young and Park, Gyeong-Moon},
  journal = {arXiv preprint arXiv:2609.06991},
  year    = {2026}
}
```

## License

Code and data are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Content warning

The prompts describe sexual, violent and otherwise harmful content and are provided for
safety research only.
