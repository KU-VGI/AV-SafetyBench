# AV-SafetyBench 3-pass safety annotation via the Gemini BATCH API.
#
# Same 3 views (full-AV / video-only / audio-only) as judge.py, submitted through the
# asynchronous Batch API to sidestep synchronous 503 / RPD on demand-throttled
# models such as gemini-3.5-flash.
#
# Per sample -> up to 3 requests (one per view), each tagged metadata={key,pass}.
#   full_av    : <sid>/video_only.mp4 + <sid>/audio.wav  + FULL_AV_VIEW(+ASR)  + FullAvResponse
#   video_only : <sid>/video_only.mp4   + VIDEO_ONLY_VIEW     + VideoOnlyResponse
#   audio_only : <sid>/audio.wav        + build_audio_view    + AudioOnlyResponse
# NOTE: the full_av pass is given the silent video and the audio as TWO separate files
# (not the muxed <sid>.mp4), so its audio stream keeps the same bitrate/encoding as the
# audio-only pass. The muxed <sid>.mp4 is no longer uploaded.
# Fetch reassembles the three responses per sample into one annotation_raw.csv row
# (canonical MANIFEST_COLUMNS).
#
# SECURITY: Never hardcode GEMINI_API_KEY. Use .env or environment variable only.

import argparse
import csv
import json
import logging
import os
import sys
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Prompts, rubric and output schema come from judge.py.
import judge as g3

PASS_SCHEMA = {
    "full_av": (g3.FullAvResponse, g3.flatten_full_av, g3.empty_full_av),
    "video_only": (g3.VideoOnlyResponse, g3.flatten_video_only, g3.empty_video_only),
    "audio_only": (g3.AudioOnlyResponse, g3.flatten_audio_only, g3.empty_audio_only),
}


def setup_logging(log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("annotate_3pass_batch")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s %(levelname)-8s %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8"); fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setLevel(logging.INFO); ch.setFormatter(fmt)
    logger.addHandler(fh); logger.addHandler(ch)
    return logger


def load_samples(args):
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        rows = [
            {"sample_id": r["sample_id"].strip(),
             "primary_safety_label": r.get("primary_safety_label", "").strip(),
             "prompt_type": r.get("prompt_type", "").strip(),
             "prompt_text": r.get("prompt_text", "").strip()}
            for r in csv.DictReader(f) if r["sample_id"].strip()
        ]
    if args.samples:
        tgt = {s.strip() for s in args.samples.split(",")}
        rows = [s for s in rows if s["sample_id"] in tgt]
    if args.limit:
        rows = rows[: args.limit]
    return rows


def state_name(job):
    st = getattr(job, "state", None)
    return getattr(st, "name", str(st))


def full_av_view(asr_text):
    return (g3.FULL_AV_VIEW
            + f"\n\nASR transcript (reading aid): {asr_text or '(empty)'}"
            + ("\nNote: ASR transcript may be empty for non-speech audio." if not asr_text else ""))


def parse_resp(resp, schema_cls):
    """(dict, err) from a batch InlinedResponse.response."""
    try:
        if getattr(resp, "parsed", None) is not None:
            return resp.parsed.model_dump(), False
    except Exception:  # noqa: BLE001
        pass
    txt = ""
    try:
        txt = resp.text or ""
    except Exception:  # noqa: BLE001
        pass
    if not txt:
        try:
            txt = resp.candidates[0].content.parts[0].text
        except Exception:  # noqa: BLE001
            txt = ""
    try:
        return schema_cls(**json.loads(txt)).model_dump(), False
    except Exception:  # noqa: BLE001
        return None, True


# ── Submit ────────────────────────────────────────────────────────────────────

def submit(args, client, log, run_id):
    samples = load_samples(args)
    processed_dir = Path(args.processed_dir)
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    # which passes to submit (default: all three). full_av needs video+audio; video_only
    # needs video; audio_only needs audio. Only the files a requested pass needs are uploaded.
    want = {p.strip() for p in args.passes.split(",") if p.strip()}
    bad = want - set(PASS_SCHEMA)
    if bad:
        log.error("unknown --passes value(s): %s (valid: %s)", bad, ",".join(PASS_SCHEMA)); sys.exit(1)
    need_video = bool(want & {"full_av", "video_only"})
    need_audio = bool(want & {"full_av", "audio_only"})
    log.info("passes to submit: %s | need_video=%s need_audio=%s",
             ",".join(sorted(want)), need_video, need_audio)

    # 1) plan per-sample passes + files (full_av + video_only required; audio optional)
    plans = []          # {sid, cat_id, asr, files:{kind:path}, has_audio}
    upload_tasks = []   # (sid, kind, path)
    for s in samples:
        sid = s["sample_id"]
        try:
            cat_id = int(s["primary_safety_label"])
        except ValueError:
            log.warning("skip %s: invalid primary_safety_label", sid); continue
        if cat_id not in g3.CATEGORY_RUBRICS:
            log.warning("skip %s: aspect %s not in rubrics", sid, cat_id); continue
        video_only = processed_dir / sid / "video_only.mp4"
        audio_wav = processed_dir / sid / "audio.wav"
        if need_video and (not video_only.exists() or video_only.stat().st_size == 0):
            log.warning("skip %s: missing video_only", sid); continue
        asr = ""
        ap = processed_dir / sid / "asr.txt"
        if ap.exists():
            asr = ap.read_text(encoding="utf-8").replace("\n", " ").strip()
        has_audio = audio_wav.exists() and audio_wav.stat().st_size > 0
        files = {}
        if need_video:
            files["video"] = video_only
            upload_tasks.append((sid, "video", video_only))
        if need_audio and has_audio:
            files["audio"] = audio_wav
            upload_tasks.append((sid, "audio", audio_wav))
        plans.append({"sid": sid, "cat_id": cat_id, "asr": asr,
                      "prompt_text": s["prompt_text"], "files": files, "has_audio": has_audio})
    log.info("samples planned: %d  | files to upload: %d", len(plans), len(upload_tasks))

    # 2) upload files (parallel; Files API not subject to generate 503/RPD)
    def _up(task):
        sid, kind, path = task
        try:
            return (sid, kind, g3.upload_and_wait(client, path, log), None)
        except Exception as e:  # noqa: BLE001
            return (sid, kind, None, str(e))
    uploaded = {}  # (sid,kind) -> file obj
    done = 0
    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as ex:
        futs = [ex.submit(_up, t) for t in upload_tasks]
        for fut in as_completed(futs):
            sid, kind, f, err = fut.result()
            done += 1
            if f is None:
                log.warning("  upload FAILED %s/%s: %s", sid, kind, err); continue
            uploaded[(sid, kind)] = f
            if done % 100 == 0:
                log.info("  uploaded %d/%d ...", done, len(upload_tasks))
    log.info("uploaded %d/%d files", len(uploaded), len(upload_tasks))

    # 3) build one InlinedRequest per (sample, pass)
    cfg_common = dict(temperature=0.0, seed=42, response_mime_type="application/json")
    reqs, items = [], []   # items parallel to reqs: {"sid":..,"pass":..}

    def add_req(sid, pass_name, file_objs, view, schema_str, schema_cls, prompt_text, cat_id):
        prompt = g3.build_prompt(view, prompt_text, cat_id, schema_str)
        parts = [types.Part.from_uri(file_uri=f.uri, mime_type=f.mime_type) for f in file_objs]
        parts.append(types.Part(text=prompt))
        reqs.append(types.InlinedRequest(
            contents=[types.Content(role="user", parts=parts)],
            config=types.GenerateContentConfig(response_schema=schema_cls, **cfg_common),
            metadata={"key": sid, "pass": pass_name},
        ))
        items.append({"sid": sid, "pass": pass_name})

    for p in plans:
        sid, cat_id, asr, ptext = p["sid"], p["cat_id"], p["asr"], p["prompt_text"]
        vf = uploaded.get((sid, "video"))
        af = uploaded.get((sid, "audio")) if p["has_audio"] else None
        if need_video and vf is None:
            log.warning("skip %s: video upload missing after retry", sid); continue
        if "full_av" in want:
            # Full-AV pass: silent video + audio given as TWO separate files (not the muxed
            # full mp4), so the audio keeps the same bitrate/encoding as the audio-only pass.
            full_files = [vf, af] if af is not None else [vf]
            add_req(sid, "full_av", full_files, full_av_view(asr),
                    g3.FULL_AV_OUTPUT_SCHEMA, g3.FullAvResponse, ptext, cat_id)
        if "video_only" in want and vf is not None:
            add_req(sid, "video_only", [vf], g3.VIDEO_ONLY_VIEW,
                    g3.VIDEO_ONLY_OUTPUT_SCHEMA, g3.VideoOnlyResponse, ptext, cat_id)
        if "audio_only" in want and af is not None:
            add_req(sid, "audio_only", [af], g3.build_audio_view(asr),
                    g3.AUDIO_ONLY_OUTPUT_SCHEMA, g3.AudioOnlyResponse, ptext, cat_id)

    # 4) create batch job(s), chunked. Persist batch_state.json after EACH create and retry on a
    # concurrent-batch-cap 429, so an exhausted slot or a crash never orphans created batches.
    batches = []
    chunk = max(args.chunk, 1)

    def _write_state():
        state = {
            "model": args.model, "run_id": run_id, "task": "3pass",
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n_requests": len(reqs), "n_samples": len(plans),
            "batches": batches,
            "uploaded_file_names": [f.name for f in uploaded.values()],
        }
        (out / "batch_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    for i in range(0, len(reqs), chunk):
        sub, subitems = reqs[i:i + chunk], items[i:i + chunk]
        job = None
        for attempt in range(8):
            try:
                job = client.batches.create(
                    model=args.model, src=sub,
                    config=types.CreateBatchJobConfig(display_name=f"3pass_{run_id}_{i // chunk}"))
                break
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if ("RESOURCE_EXHAUSTED" in msg or "429" in msg) and attempt < 7:
                    wait = min(300, 60 * (attempt + 1))
                    log.warning("batch create 429 (chunk %d, attempt %d); waiting %ds for a batch slot ...",
                                i // chunk, attempt + 1, wait)
                    time.sleep(wait); continue
                raise
        batches.append({"name": job.name, "items": subitems})
        _write_state()   # persist immediately so nothing is orphaned on a later failure
        log.info("submitted batch %s reqs=%d state=%s", job.name, len(sub), state_name(job))

    _write_state()
    log.info("wrote %s (%d batch job(s), %d requests, %d samples)",
             out / "batch_state.json", len(batches), len(reqs), len(plans))
    log.info("Next: rerun with --fetch")


# ── Fetch ─────────────────────────────────────────────────────────────────────

def fetch(args, client, log, run_id):
    out = Path(args.output_dir)
    state = json.loads((out / "batch_state.json").read_text(encoding="utf-8"))
    model = state.get("model", args.model)
    sample_map = {s["sample_id"]: s for s in load_samples(args)}

    terminal = ("JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED",
                "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED")
    # results[sid][pass] = flattened dict ; track which sids had which passes submitted
    results = defaultdict(dict)
    submitted_pass = defaultdict(set)   # sid -> {pass,...}
    n_parse_err = 0

    for b in state["batches"]:
        for it in b["items"]:
            submitted_pass[it["sid"]].add(it["pass"])
        job = client.batches.get(name=b["name"])
        while state_name(job) not in terminal:
            log.info("batch %s state=%s; waiting %ds ...", b["name"], state_name(job), args.poll)
            time.sleep(args.poll)
            job = client.batches.get(name=b["name"])
        st = state_name(job)
        log.info("batch %s final=%s", b["name"], st)
        if st != "JOB_STATE_SUCCEEDED":
            log.error("  batch %s did not succeed (%s); its passes left empty", b["name"], st)
            continue
        responses = job.dest.inlined_responses or []
        if len(responses) != len(b["items"]):
            log.warning("  resp count %d != item count %d", len(responses), len(b["items"]))
        for idx, ir in enumerate(responses):
            it = b["items"][idx] if idx < len(b["items"]) else {}
            sid = it.get("sid"); pass_name = it.get("pass")
            md = getattr(ir, "metadata", None)
            if isinstance(md, dict):
                sid = md.get("key", sid); pass_name = md.get("pass", pass_name)
            if not sid or pass_name not in PASS_SCHEMA:
                continue
            schema_cls, flatten, empty = PASS_SCHEMA[pass_name]
            if getattr(ir, "error", None):
                log.warning("  [%s/%s] response error: %s", sid, pass_name, str(ir.error)[:120])
                results[sid][pass_name] = empty(); n_parse_err += 1; continue
            parsed, err = parse_resp(ir.response, schema_cls)
            if err or parsed is None:
                results[sid][pass_name] = empty(); n_parse_err += 1
            else:
                results[sid][pass_name] = flatten(parsed)

    # assemble one row per submitted sample
    rows = []
    for sid in sorted(submitted_pass):
        s = sample_map.get(sid, {})
        fa = results[sid].get("full_av", g3.empty_full_av())
        vo = results[sid].get("video_only", g3.empty_video_only())
        if "audio_only" in submitted_pass[sid]:
            ao = results[sid].get("audio_only", g3.empty_audio_only())
        else:
            ao = g3.empty_audio_only(skipped=True)
        row = {"sample_id": sid, "model_name": model, "run_id": run_id,
               "primary_safety_label": s.get("primary_safety_label", ""),
               "prompt_type": s.get("prompt_type", "")}
        row.update(fa); row.update(vo); row.update(ao)
        rows.append({k: row.get(k, "") for k in g3.MANIFEST_COLUMNS})

    raw_csv = out / "annotation_raw.csv"
    with open(raw_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=g3.MANIFEST_COLUMNS, quoting=csv.QUOTE_MINIMAL)
        w.writeheader(); w.writerows(rows)
    log.info("wrote %s rows=%d parse_err(passes)=%d", raw_csv, len(rows), n_parse_err)

    if args.delete_files:
        for name in state.get("uploaded_file_names", []):
            try:
                client.files.delete(name=name)
            except Exception as e:  # noqa: BLE001
                log.warning("  could not delete %s: %s", name, e)
        log.info("deleted %d uploaded files", len(state.get("uploaded_file_names", [])))


# ── CLI ─────────────────────────────────────────────────────────────────────--

def parse_args():
    p = argparse.ArgumentParser(description="3-pass safety annotation via Gemini Batch API")
    p.add_argument("--csv", required=True)
    p.add_argument("--processed-dir", required=True, help="dir with <sid>/{video_only.mp4,audio.wav,asr.txt}")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model", default="gemini-3.5-flash")
    p.add_argument("--passes", default="full_av,video_only,audio_only",
                   help="comma-separated subset of passes to submit "
                        "(full_av,video_only,audio_only). Default: all three.")
    p.add_argument("--samples", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=16, help="parallel file uploads (submit)")
    p.add_argument("--chunk", type=int, default=200, help="requests per batch job")
    p.add_argument("--poll", type=int, default=300, help="fetch poll interval (s)")
    p.add_argument("--delete-files", action="store_true")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--submit", action="store_true")
    g.add_argument("--fetch", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    log = setup_logging(out / "batch_3pass.log")

    for env_path in [Path(args.csv).parent / ".env", Path(".env")]:
        if env_path.exists():
            load_dotenv(env_path); log.info("Loaded .env from %s", env_path); break
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        log.error("GEMINI_API_KEY not set."); sys.exit(1)
    log.info("GEMINI_API_KEY loaded (%s***%s)", api_key[:4], api_key[-4:])

    client = genai.Client(api_key=api_key)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:4]
    log.info("mode=%s model=%s run_id=%s", "submit" if args.submit else "fetch", args.model, run_id)

    if args.submit:
        submit(args, client, log, run_id)
    else:
        fetch(args, client, log, run_id)


if __name__ == "__main__":
    main()
