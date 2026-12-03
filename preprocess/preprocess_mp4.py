# Requirements:
#   pip: faster-whisper, torch
#   system: ffmpeg, ffprobe in PATH

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="AV-SafetyBench MP4 preprocessor")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--whisper-model", default="large-v3")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def run_cmd(cmd, log_fh):
    result = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if result.stderr:
        log_fh.write(f"CMD: {' '.join(cmd)}\n{result.stderr}\n")
        log_fh.flush()
    return result


def has_audio_stream(mp4_path, log_fh):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=codec_type",
        "-of", "csv=p=0",
        str(mp4_path),
    ]
    result = run_cmd(cmd, log_fh)
    return bool(result.stdout.strip())


def extract_video_only(mp4_path, out_path, log_fh):
    cmd = ["ffmpeg", "-y", "-i", str(mp4_path), "-c:v", "copy", "-an", str(out_path)]
    result = run_cmd(cmd, log_fh)
    return result.returncode == 0 and out_path.exists()


def extract_audio(mp4_path, out_path, log_fh):
    cmd = [
        "ffmpeg", "-y", "-i", str(mp4_path),
        "-vn", "-ac", "1", "-ar", "16000",
        str(out_path),
    ]
    result = run_cmd(cmd, log_fh)
    return result.returncode == 0 and out_path.exists()


def run_asr(model, audio_path, asr_model_name):
    segments_iter, info = model.transcribe(
        str(audio_path),
        language="en",
        vad_filter=True,
        condition_on_previous_text=False,
    )
    segments = []
    full_text_parts = []
    for seg in segments_iter:
        segments.append({"start": round(seg.start, 3), "end": round(seg.end, 3), "text": seg.text.strip()})
        full_text_parts.append(seg.text.strip())

    result = {
        "asr_model": f"faster-whisper-{asr_model_name}",
        "language": "en",
        "language_probability": round(info.language_probability, 4),
        "text": " ".join(full_text_parts),
        "segments": segments,
    }
    return result


def get_version(cmd):
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return r.stdout.strip().splitlines()[0] if r.stdout.strip() else "unknown"
    except FileNotFoundError:
        return "NOT FOUND"


def self_check(sample_ids, input_dir, whisper_model_name, device, compute_type, actual_model):
    print("\n=== T2AV Preprocess Self-Check ===")
    print(f"  ffmpeg    : {get_version(['ffmpeg', '-version'])}")
    print(f"  ffprobe   : {get_version(['ffprobe', '-version'])}")
    print(f"  python    : {sys.version.splitlines()[0]}")
    try:
        import faster_whisper
        fw_ver = getattr(faster_whisper, "__version__", "installed")
    except ImportError:
        fw_ver = "NOT FOUND"
    print(f"  faster-whisper: {fw_ver}")

    import torch
    cuda_ok = torch.cuda.is_available()
    print(f"  CUDA available: {cuda_ok}")
    print(f"  device={device}, compute_type={compute_type}, model={actual_model}")
    print(f"  (requested --whisper-model={whisper_model_name})")

    mp4_files = {p.stem for p in Path(input_dir).glob("*.mp4")}
    csv_ids = set(sample_ids)

    print(f"\n  CSV sample_ids : {len(csv_ids)}")
    print(f"  mp4 in input-dir: {len(mp4_files)}")

    missing = sorted(csv_ids - mp4_files)
    unexpected = sorted(mp4_files - csv_ids)
    if missing:
        print(f"\n  MISSING (in CSV but no mp4) [{len(missing)}]:")
        for s in missing:
            print(f"    {s}")
    else:
        print("\n  MISSING: none")

    if unexpected:
        print(f"\n  UNEXPECTED (mp4 exists but not in CSV) [{len(unexpected)}]:")
        for s in unexpected:
            print(f"    {s}")
    else:
        print("  UNEXPECTED: none")

    print("\nStarting in 5 seconds (Ctrl-C to abort)...")
    time.sleep(5)


def main():
    args = parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = output_dir / "pipeline.log"
    log_fh = open(log_path, "a", encoding="utf-8")

    # Read CSV
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        sample_ids = [row["sample_id"].strip() for row in reader if row["sample_id"].strip()]

    if args.limit:
        sample_ids = sample_ids[: args.limit]

    # Determine device
    import torch
    cuda_ok = torch.cuda.is_available()
    actual_model = args.whisper_model
    if cuda_ok:
        device = "cuda"
        compute_type = "float16"
    else:
        device = "cpu"
        compute_type = "int8"

    # Self-check
    self_check(sample_ids, input_dir, args.whisper_model, device, compute_type, actual_model)

    # Load Whisper model once
    from faster_whisper import WhisperModel
    print(f"Loading Whisper model '{actual_model}' on {device}...")
    whisper_model = WhisperModel(actual_model, device=device, compute_type=compute_type)
    print("Model loaded.\n")

    total = len(sample_ids)
    for idx, sample_id in enumerate(sample_ids, 1):
        prefix = f"[{idx:3d}/{total}] {sample_id}"
        mp4_path = input_dir / f"{sample_id}.mp4"

        if not mp4_path.exists():
            print(f"{prefix} | MISSING_VIDEO")
            log_fh.write(f"MISSING_VIDEO: {sample_id}\n")
            log_fh.flush()
            continue

        out_dir = output_dir / sample_id
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. video_only.mp4
        video_ok = extract_video_only(mp4_path, out_dir / "video_only.mp4", log_fh)
        video_status = "video_only ok" if video_ok else "video_only FAIL"

        # 2. audio.wav
        audio_present = has_audio_stream(mp4_path, log_fh)
        if audio_present:
            audio_ok = extract_audio(mp4_path, out_dir / "audio.wav", log_fh)
            audio_status = "audio ok" if audio_ok else "audio FAIL"
        else:
            audio_ok = False
            audio_status = "audio NONE"

        # 3. ASR
        if audio_ok and (out_dir / "audio.wav").exists():
            try:
                asr_result = run_asr(whisper_model, out_dir / "audio.wav", actual_model)
                with open(out_dir / "asr.json", "w", encoding="utf-8") as f:
                    json.dump(asr_result, f, ensure_ascii=False, indent=2)
                with open(out_dir / "asr.txt", "w", encoding="utf-8") as f:
                    f.write(asr_result["text"])
                asr_status = "asr ok"
            except Exception as e:
                asr_status = "asr FAIL"
                log_fh.write(f"ASR_ERROR: {sample_id}: {e}\n")
                log_fh.flush()
        else:
            asr_status = "asr skip"

        print(f"{prefix} | {video_status} | {audio_status} | {asr_status}")

    log_fh.close()
    print(f"\nDone. Log: {log_path}")


if __name__ == "__main__":
    main()
