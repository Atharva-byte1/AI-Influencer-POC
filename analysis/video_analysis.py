"""Extract basic information, frames, and audio from a local video."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRAME_OUTPUT_DIR = PROJECT_ROOT / "data" / "extracted_frames"
AUDIO_OUTPUT_DIR = PROJECT_ROOT / "data" / "reference_audio"
FRAME_INTERVAL_SECONDS = 5


def extract_video_frames(
    capture: cv2.VideoCapture,
    duration: float,
    output_dir: Path,
) -> int:
    """Save one JPEG frame every five seconds and return the number saved."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in output_dir.glob("frame_*s.jpg"):
        old_frame.unlink()

    saved_frames = 0
    timestamp = 0

    while timestamp < duration:
        capture.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
        success, frame = capture.read()
        if not success:
            break

        frame_path = output_dir / "frame_{:04d}s.jpg".format(timestamp)
        if not cv2.imwrite(str(frame_path), frame):
            raise OSError("Could not save extracted frame: {}".format(frame_path))

        saved_frames += 1
        timestamp += FRAME_INTERVAL_SECONDS

    return saved_frames


def extract_audio(video_path: Path, output_path: Path) -> bool:
    """Extract audio from a video as a PCM WAV file using FFmpeg."""
    ffmpeg_value = os.environ.get("FFMPEG_PATH")
    if not ffmpeg_value:
        raise FileNotFoundError("FFMPEG_PATH environment variable is not configured.")

    ffprobe_value = os.environ.get("FFPROBE_PATH")
    if not ffprobe_value:
        raise FileNotFoundError("FFPROBE_PATH environment variable is not configured.")

    ffmpeg_path = Path(ffmpeg_value).expanduser()
    if not ffmpeg_path.is_file():
        raise FileNotFoundError(
            "FFmpeg executable from FFMPEG_PATH does not exist: {}".format(
                ffmpeg_path
            )
        )

    ffprobe_path = Path(ffprobe_value).expanduser()
    if not ffprobe_path.is_file():
        raise FileNotFoundError(
            "FFprobe executable from FFPROBE_PATH does not exist: {}".format(
                ffprobe_path
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    probe_result = subprocess.run(
        [
            str(ffprobe_path),
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe_result.returncode != 0:
        error = probe_result.stderr.strip() or "FFprobe could not inspect the video."
        raise RuntimeError(error)
    if not probe_result.stdout.strip():
        return False

    result = subprocess.run(
        [
            str(ffmpeg_path),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-map",
            "0:a:0",
            "-vn",
            "-acodec",
            "pcm_s16le",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        error = result.stderr.strip() or "FFmpeg could not extract audio."
        if "matches no streams" in error.lower():
            if output_path.exists():
                output_path.unlink()
            return False
        if output_path.exists():
            output_path.unlink()
        raise RuntimeError(error)
    return True


def analyze_video(video_file: str) -> int:
    """Analyze a local video, save its frames and audio, and print a summary."""
    video_path = Path(video_file).expanduser()
    if not video_path.is_file():
        print("Error: video file does not exist: {}".format(video_path), file=sys.stderr)
        return 1

    video_path = video_path.resolve()
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        print(
            "Error: could not open the video. The file may be unsupported or "
            "corrupted: {}".format(video_path),
            file=sys.stderr,
        )
        return 1

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
            print(
                "Error: the video has invalid metadata or is not supported: "
                "{}".format(video_path),
                file=sys.stderr,
            )
            return 1

        duration = frame_count / fps
        frame_output_dir = FRAME_OUTPUT_DIR / video_path.stem
        extracted_frames = extract_video_frames(
            capture, duration, frame_output_dir
        )
    except (OSError, cv2.error) as error:
        print("Error while extracting video frames: {}".format(error), file=sys.stderr)
        return 1
    finally:
        capture.release()

    audio_path = AUDIO_OUTPUT_DIR / "{}.wav".format(video_path.stem)
    audio_error = None
    has_audio = False
    try:
        has_audio = extract_audio(video_path, audio_path)
    except (FileNotFoundError, RuntimeError, OSError) as error:
        audio_error = str(error)

    print("\nVideo analysis summary")
    print("----------------------")
    print("File: {}".format(video_path))
    print("Duration: {:.2f} seconds".format(duration))
    print("FPS: {:.2f}".format(fps))
    print("Resolution: {} x {}".format(width, height))
    print("Total frames: {}".format(frame_count))
    print(
        "Video/frame analysis: successful - {} frames saved to {}".format(
            extracted_frames, frame_output_dir
        )
    )
    if audio_error is not None:
        print("Audio extraction: failed - {}".format(audio_error))
    elif has_audio:
        print("Audio: extracted to {}".format(audio_path))
    else:
        print("Audio: no audio stream found; nothing to extract.")
    return 2 if audio_error else 0


def main() -> int:
    """Read the video path from the command line."""
    parser = argparse.ArgumentParser(
        description="Analyze a local video and extract frames and audio."
    )
    parser.add_argument("video_path", help="Path to a local video file")
    args = parser.parse_args()
    return analyze_video(args.video_path)


if __name__ == "__main__":
    raise SystemExit(main())
