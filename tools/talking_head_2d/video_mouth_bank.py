import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import librosa
import numpy as np


MOUTH_SHAPES = ("rest", "aa", "ih", "ou", "oh", "ee")


def run(cmd):
    subprocess.run(cmd, check=True)


def parse_rate(rate):
    if "/" not in rate:
        return float(rate)
    num, den = rate.split("/", 1)
    return float(num) / float(den)


def media_info(path):
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": parse_rate(stream["r_frame_rate"]),
        "duration": float(stream.get("duration") or 0),
    }


def extract_audio(video_path, output_wav, sample_rate):
    run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "warning",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            str(output_wav),
        ]
    )


def extract_frames(video_path, frames_dir):
    frames_dir.mkdir(parents=True, exist_ok=True)
    run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "warning",
            "-i",
            str(video_path),
            "-start_number",
            "0",
            str(frames_dir / "%08d.png"),
        ]
    )


def frame_paths(frames_dir):
    return sorted(frames_dir.glob("*.png"))


def load_audio_features(audio_path, fps, sample_rate=16000):
    y, sr = librosa.load(audio_path, sr=sample_rate, mono=True)
    hop_length = max(1, round(sr / fps))
    frame_length = max(hop_length * 2, 512)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop_length)[0]

    max_rms = float(np.percentile(rms, 95)) or 1.0
    rms_n = np.clip(rms / max_rms, 0, 1)
    centroid_n = np.clip(centroid / 4500.0, 0, 1)
    zcr_n = np.clip(zcr / 0.22, 0, 1)

    return {
        "sample_rate": sr,
        "duration": len(y) / sr,
        "rms": rms_n.astype(float),
        "centroid": centroid_n.astype(float),
        "zcr": zcr_n.astype(float),
    }


def classify_frame(energy, centroid, zcr):
    if energy < 0.08:
        return "rest"
    if centroid < 0.22:
        return "ou"
    if centroid < 0.34:
        return "oh"
    if centroid > 0.68 and zcr > 0.42:
        return "ee"
    if centroid > 0.52:
        return "ih"
    return "aa"


def feature_at(features, index):
    last = len(features["rms"]) - 1
    i = min(max(index, 0), last)
    energy = float(features["rms"][i])
    centroid = float(features["centroid"][i])
    zcr = float(features["zcr"][i])
    return {
        "energy": energy,
        "centroid": centroid,
        "zcr": zcr,
        "shape": classify_frame(energy, centroid, zcr),
    }


def build_index(args):
    source_video = Path(args.source_video)
    out_dir = Path(args.out_dir)
    frames_dir = Path(args.frames_dir) if args.frames_dir else out_dir / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    info = media_info(source_video)
    if not frame_paths(frames_dir):
        extract_frames(source_video, frames_dir)

    audio_path = Path(args.source_audio) if args.source_audio else out_dir / "source_audio.wav"
    if not audio_path.exists():
        extract_audio(source_video, audio_path, args.sample_rate)

    features = load_audio_features(audio_path, info["fps"], args.sample_rate)
    frames = frame_paths(frames_dir)
    records = []
    shape_counts = {shape: 0 for shape in MOUTH_SHAPES}

    for i, path in enumerate(frames):
        rec = feature_at(features, i)
        rec.update(
            {
                "frame": i,
                "time": i / info["fps"],
                "path": str(path),
            }
        )
        records.append(rec)
        shape_counts[rec["shape"]] += 1

    index = {
        "source_video": str(source_video),
        "source_audio": str(audio_path),
        "frames_dir": str(frames_dir),
        "fps": info["fps"],
        "width": info["width"],
        "height": info["height"],
        "duration": info["duration"],
        "mouth_shapes": list(MOUTH_SHAPES),
        "classifier": "ms-avatar-energy-v0",
        "shape_counts": shape_counts,
        "frames": records,
    }

    index_path = out_dir / "mouth_bank.json"
    index_path.write_text(json.dumps(index, indent=2))
    print(index_path)


def choose_frame(candidates, target, previous_frame, continuity):
    if not candidates:
        return None
    best = None
    best_cost = math.inf
    expected_next = None if previous_frame is None else previous_frame + 1
    for rec in candidates:
        cost = abs(rec["energy"] - target["energy"]) * 2.0
        cost += abs(rec["centroid"] - target["centroid"]) * 0.9
        cost += abs(rec["zcr"] - target["zcr"]) * 0.35
        if expected_next is not None:
            cost += min(abs(rec["frame"] - expected_next) / 60.0, 1.0) * continuity
        if cost < best_cost:
            best = rec
            best_cost = cost
    return best


def average_target(features, start, end):
    last = len(features["rms"]) - 1
    lo = min(max(start, 0), last)
    hi = min(max(end, lo + 1), last + 1)
    energy = float(np.mean(features["rms"][lo:hi]))
    centroid = float(np.mean(features["centroid"][lo:hi]))
    zcr = float(np.mean(features["zcr"][lo:hi]))
    return {
        "energy": energy,
        "centroid": centroid,
        "zcr": zcr,
        "shape": classify_frame(energy, centroid, zcr),
    }


def has_run(records_by_frame, start_frame, length):
    return all((start_frame + offset) in records_by_frame for offset in range(length))


def choose_clip(candidates, records_by_frame, target, length, previous_frame, continuity):
    viable = [rec for rec in candidates if has_run(records_by_frame, int(rec["frame"]), length)]
    if not viable:
        viable = [rec for rec in records_by_frame.values() if has_run(records_by_frame, int(rec["frame"]), length)]
    return choose_frame(viable, target, previous_frame, continuity)


def read_frame(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not read frame: {path}")
    return image


def write_frame(path, image):
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise RuntimeError(f"Could not write frame: {path}")


def render_frame_sequence(tmp_dir, selected, records_by_frame, blend_frames):
    output_index = 0
    previous_clip_start = None
    previous_clip_length = None

    for clip in selected:
        start = int(clip["source_start"])
        length = int(clip["length"])
        for offset in range(length):
            rec = records_by_frame[start + offset]
            image = read_frame(rec["path"])

            if (
                previous_clip_start is not None
                and offset < blend_frames
                and previous_clip_length is not None
            ):
                previous_continuation = previous_clip_start + previous_clip_length + offset
                previous_rec = records_by_frame.get(previous_continuation)
                if previous_rec is not None:
                    previous_image = read_frame(previous_rec["path"])
                    alpha = (offset + 1) / (blend_frames + 1)
                    image = cv2.addWeighted(previous_image, 1 - alpha, image, alpha, 0)

            write_frame(tmp_dir / f"{output_index:08d}.png", image)
            output_index += 1

        previous_clip_start = start
        previous_clip_length = length


def render(args):
    index_path = Path(args.index)
    index = json.loads(index_path.read_text())
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fps = float(args.fps or index["fps"])
    features = load_audio_features(args.audio, fps, args.sample_rate)
    frame_count = int(math.ceil(features["duration"] * fps))

    by_shape = {shape: [] for shape in MOUTH_SHAPES}
    for rec in index["frames"]:
        by_shape.setdefault(rec["shape"], []).append(rec)

    with tempfile.TemporaryDirectory(prefix="talking_head_2d_") as tmp:
        tmp_dir = Path(tmp)
        previous = None
        for i in range(frame_count):
            target = feature_at(features, i)
            candidates = by_shape.get(target["shape"]) or by_shape.get("aa") or index["frames"]
            chosen = choose_frame(candidates, target, previous, args.continuity)
            if chosen is None:
                raise RuntimeError("No source frames available")
            previous = int(chosen["frame"])
            shutil.copy2(chosen["path"], tmp_dir / f"{i:08d}.png")

        silent_video = tmp_dir / "silent.mp4"
        run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "warning",
                "-r",
                str(fps),
                "-f",
                "image2",
                "-i",
                str(tmp_dir / "%08d.png"),
                "-vcodec",
                "libx264",
                "-vf",
                "format=yuv420p",
                "-crf",
                str(args.crf),
                str(silent_video),
            ]
        )
        run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "warning",
                "-i",
                str(silent_video),
                "-i",
                str(args.audio),
                "-shortest",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                str(out_path),
            ]
        )
    print(out_path)


def render_clips(args):
    index_path = Path(args.index)
    index = json.loads(index_path.read_text())
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fps = float(args.fps or index["fps"])
    features = load_audio_features(args.audio, fps, args.sample_rate)
    frame_count = int(math.ceil(features["duration"] * fps))
    clip_frames = max(1, int(args.clip_frames))
    blend_frames = min(max(0, int(args.blend_frames)), max(0, clip_frames - 1))

    records_by_frame = {int(rec["frame"]): rec for rec in index["frames"]}
    by_shape = {shape: [] for shape in MOUTH_SHAPES}
    for rec in index["frames"]:
        by_shape.setdefault(rec["shape"], []).append(rec)

    selected = []
    previous_end = None
    for start in range(0, frame_count, clip_frames):
        length = min(clip_frames, frame_count - start)
        target = average_target(features, start, start + length)
        candidates = by_shape.get(target["shape"]) or by_shape.get("aa") or index["frames"]
        chosen = choose_clip(candidates, records_by_frame, target, length, previous_end, args.continuity)
        if chosen is None:
            raise RuntimeError("No source clip available")
        source_start = int(chosen["frame"])
        selected.append(
            {
                "target_start": start,
                "source_start": source_start,
                "length": length,
                "shape": target["shape"],
                "energy": target["energy"],
            }
        )
        previous_end = source_start + length - 1

    with tempfile.TemporaryDirectory(prefix="talking_head_2d_clips_") as tmp:
        tmp_dir = Path(tmp)
        render_frame_sequence(tmp_dir, selected, records_by_frame, blend_frames)

        manifest = {
            "audio": str(args.audio),
            "index": str(index_path),
            "fps": fps,
            "clip_frames": clip_frames,
            "blend_frames": blend_frames,
            "clips": selected,
        }
        manifest_path = out_path.with_suffix(".clips.json")
        manifest_path.write_text(json.dumps(manifest, indent=2))

        silent_video = tmp_dir / "silent.mp4"
        run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "warning",
                "-r",
                str(fps),
                "-f",
                "image2",
                "-i",
                str(tmp_dir / "%08d.png"),
                "-vcodec",
                "libx264",
                "-vf",
                "format=yuv420p",
                "-crf",
                str(args.crf),
                str(silent_video),
            ]
        )
        run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "warning",
                "-i",
                str(silent_video),
                "-i",
                str(args.audio),
                "-shortest",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                str(out_path),
            ]
        )
    print(out_path)
    print(manifest_path)


def summarize(args):
    index = json.loads(Path(args.index).read_text())
    print(json.dumps({
        "source_video": index["source_video"],
        "fps": index["fps"],
        "duration": index["duration"],
        "frames": len(index["frames"]),
        "shape_counts": index["shape_counts"],
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description="2D video mouth-shape bank using ms-avatar-style mouth labels.")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-index")
    build.add_argument("--source-video", required=True)
    build.add_argument("--source-audio")
    build.add_argument("--frames-dir")
    build.add_argument("--out-dir", required=True)
    build.add_argument("--sample-rate", type=int, default=16000)
    build.set_defaults(func=build_index)

    render_cmd = sub.add_parser("render")
    render_cmd.add_argument("--index", required=True)
    render_cmd.add_argument("--audio", required=True)
    render_cmd.add_argument("--out", required=True)
    render_cmd.add_argument("--fps", type=float)
    render_cmd.add_argument("--sample-rate", type=int, default=16000)
    render_cmd.add_argument("--continuity", type=float, default=0.8)
    render_cmd.add_argument("--crf", type=int, default=18)
    render_cmd.set_defaults(func=render)

    render_clips_cmd = sub.add_parser("render-clips")
    render_clips_cmd.add_argument("--index", required=True)
    render_clips_cmd.add_argument("--audio", required=True)
    render_clips_cmd.add_argument("--out", required=True)
    render_clips_cmd.add_argument("--fps", type=float)
    render_clips_cmd.add_argument("--sample-rate", type=int, default=16000)
    render_clips_cmd.add_argument("--clip-frames", type=int, default=8)
    render_clips_cmd.add_argument("--blend-frames", type=int, default=3)
    render_clips_cmd.add_argument("--continuity", type=float, default=1.4)
    render_clips_cmd.add_argument("--crf", type=int, default=18)
    render_clips_cmd.set_defaults(func=render_clips)

    summary = sub.add_parser("summary")
    summary.add_argument("--index", required=True)
    summary.set_defaults(func=summarize)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
