
"""Transcribe a local audio file with Faster Whisper."""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import av
from faster_whisper import WhisperModel


TRANSCRIPTS_DIR = Path(__file__).resolve().parent / "transcripts"
CHUNK_DURATION_SECONDS = 10


@dataclass
class TranscriptionSegment:
    start: float
    end: float
    text: str


def get_audio_duration_seconds(audio_path: Path) -> float:
    """Return an audio stream's duration in seconds."""
    with av.open(str(audio_path)) as container:
        audio_streams = container.streams.audio
        if audio_streams:
            audio_stream = audio_streams[0]
            if audio_stream.duration is not None and audio_stream.time_base is not None:
                duration = float(audio_stream.duration * audio_stream.time_base)
                if duration > 0:
                    return duration

        if container.duration is not None:
            duration = float(container.duration / av.time_base)
            if duration > 0:
                return duration

    raise RuntimeError("Could not determine audio duration: {}".format(audio_path))


def clamp_segment_to_chunk(
    local_start: float,
    local_end: float,
    text: str,
    chunk_index: int,
    segment_index: int,
    chunk_offset: float,
    chunk_duration: float,
    audio_duration: float,
) -> TranscriptionSegment:
    """Bound a Whisper segment to its chunk and the original audio duration."""
    absolute_start = chunk_offset + local_start
    absolute_end = chunk_offset + local_end
    if (
        local_start < 0
        or local_end < 0
        or local_start > chunk_duration
        or local_end > chunk_duration
        or absolute_start < 0
        or absolute_end < 0
        or absolute_start > audio_duration
        or absolute_end > audio_duration
    ):
        print(
            "Warning: chunk {} segment {} timestamps {:.3f}-{:.3f}s are outside "
            "the chunk/audio bounds; clamping.".format(
                chunk_index + 1,
                segment_index + 1,
                absolute_start,
                absolute_end,
            ),
            file=sys.stderr,
        )

    start = min(max(absolute_start, chunk_offset), chunk_offset + chunk_duration)
    end = min(max(absolute_end, chunk_offset), chunk_offset + chunk_duration)
    start = min(start, audio_duration)
    end = min(end, audio_duration)
    if end < start:
        print(
            "Warning: chunk {} segment {} end precedes its start; clamping end."
            .format(chunk_index + 1, segment_index + 1),
            file=sys.stderr,
        )
        end = start

    return TranscriptionSegment(start=start, end=end, text=text.strip())


def calculate_union_duration(segments: list[TranscriptionSegment]) -> float:
    """Return the duration covered by the union of segment intervals."""
    intervals = sorted(
        (segment.start, segment.end)
        for segment in segments
        if segment.end > segment.start
    )
    if not intervals:
        return 0.0

    total_duration = 0.0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total_duration += current_end - current_start
            current_start, current_end = start, end
    return total_duration + current_end - current_start


def report_overlapping_segments(segments: list[TranscriptionSegment]) -> None:
    """Report segments whose timestamp intervals overlap."""
    ordered_segments = sorted(segments, key=lambda segment: (segment.start, segment.end))
    furthest_end = None
    for index, segment in enumerate(ordered_segments, start=1):
        if furthest_end is not None and segment.start < furthest_end:
            print(
                "Warning: segment {} overlaps a previous segment.".format(index),
                file=sys.stderr,
            )
        furthest_end = (
            segment.end
            if furthest_end is None
            else max(furthest_end, segment.end)
        )


def transcribe_audio(
    audio_path: Path,
) -> tuple[str, str, float, list[TranscriptionSegment], float, int, float]:
    """Transcribe 10-second chunks and return timings and speech statistics."""
    ffmpeg_value = os.environ.get("FFMPEG_PATH")
    if not ffmpeg_value:
        raise FileNotFoundError("FFMPEG_PATH environment variable is not configured.")

    ffmpeg_path = Path(ffmpeg_value).expanduser()
    if not ffmpeg_path.is_file():
        raise FileNotFoundError(
            "FFmpeg executable from FFMPEG_PATH does not exist: {}".format(ffmpeg_path)
        )

    audio_duration = get_audio_duration_seconds(audio_path)
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments: list[TranscriptionSegment] = []
    chunk_transcriptions: list[str] = []
    first_info = None

    with TemporaryDirectory(prefix="faster-whisper-chunks-") as temporary_dir:
        chunk_pattern = str(Path(temporary_dir) / "chunk_%05d.wav")
        result = subprocess.run(
            [
                str(ffmpeg_path),
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(audio_path),
                "-map",
                "0:a:0",
                "-f",
                "segment",
                "-segment_time",
                str(CHUNK_DURATION_SECONDS),
                "-reset_timestamps",
                "1",
                "-c:a",
                "pcm_s16le",
                chunk_pattern,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            error = result.stderr.strip() or "FFmpeg could not split the audio."
            raise RuntimeError(error)

        chunk_paths = sorted(Path(temporary_dir).glob("chunk_*.wav"))
        if not chunk_paths:
            raise RuntimeError("FFmpeg did not produce any audio chunks.")

        for chunk_index, chunk_path in enumerate(chunk_paths):
            whisper_segments, info = model.transcribe(
                str(chunk_path),
                language="hi",
            )
            whisper_segments = list(whisper_segments)
            whisper_segments.sort(key=lambda segment: (segment.start, segment.end))
            if first_info is None:
                first_info = info

            chunk_offset = chunk_index * CHUNK_DURATION_SECONDS
            actual_chunk_duration = get_audio_duration_seconds(chunk_path)
            chunk_duration = min(
                actual_chunk_duration,
                CHUNK_DURATION_SECONDS,
                max(audio_duration - chunk_offset, 0.0),
            )
            chunk_transcriptions.append(
                "".join(segment.text for segment in whisper_segments)
            )
            segments.extend(
                clamp_segment_to_chunk(
                    segment.start,
                    segment.end,
                    segment.text,
                    chunk_index,
                    segment_index,
                    chunk_offset,
                    chunk_duration,
                    audio_duration,
                )
                for segment_index, segment in enumerate(whisper_segments)
            )

    transcription = "".join(chunk_transcriptions).strip()
    assert first_info is not None
    segments.sort(key=lambda segment: (segment.start, segment.end))
    report_overlapping_segments(segments)
    total_speech_duration = calculate_union_duration(segments)
    word_count = len(transcription.split())
    speaking_speed = (
        word_count * 60 / total_speech_duration if total_speech_duration > 0 else 0.0
    )
    return (
        transcription,
        first_info.language,
        first_info.language_probability,
        segments,
        total_speech_duration,
        word_count,
        speaking_speed,
    )


def save_transcription(transcription: str, output_path: Path) -> None:
    """Save the transcription as a UTF-8 text file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(transcription, encoding="utf-8")


def save_timing_data(
    segments: list[TranscriptionSegment],
    total_speech_duration: float,
    word_count: int,
    speaking_speed: float,
    output_path: Path,
) -> None:
    """Save segment timings and speech statistics as JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    timing_data = {
        "segments": [asdict(segment) for segment in segments],
        "total_speech_duration_seconds": round(total_speech_duration, 3),
        "approximate_word_count": word_count,
        "speaking_speed_words_per_minute": round(speaking_speed, 2),
    }
    output_path.write_text(
        json.dumps(timing_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    """Parse arguments, transcribe the audio, and save the result."""
    parser = argparse.ArgumentParser(
        description="Transcribe a local audio file with Faster Whisper."
    )
    parser.add_argument("audio_path", help="Path to a local audio file")
    args = parser.parse_args()

    audio_path = Path(args.audio_path).expanduser()
    if not audio_path.is_file():
        print("Error: audio file does not exist: {}".format(audio_path), file=sys.stderr)
        return 1

    audio_path = audio_path.resolve()
    output_path = TRANSCRIPTS_DIR / "{}.txt".format(audio_path.stem)
    timing_output_path = TRANSCRIPTS_DIR / "{}.json".format(audio_path.stem)

    try:
        (
            transcription,
            language,
            language_probability,
            segments,
            total_speech_duration,
            word_count,
            speaking_speed,
        ) = transcribe_audio(audio_path)
    except (av.error.FFmpegError, OSError, RuntimeError, ValueError) as error:
        print("Error transcribing audio: {}".format(error), file=sys.stderr)
        return 1

    try:
        save_transcription(transcription, output_path)
        save_timing_data(
            segments,
            total_speech_duration,
            word_count,
            speaking_speed,
            timing_output_path,
        )
    except OSError as error:
        print("Error saving transcription: {}".format(error), file=sys.stderr)
        return 1

    print("Detected language: {}".format(language))
    print("Language probability: {:.3f}".format(language_probability))
    print("Total speech duration: {:.3f} seconds".format(total_speech_duration))
    print("Approximate word count: {}".format(word_count))
    print("Speaking speed: {:.2f} words per minute".format(speaking_speed))
    print("\nTranscription:")
    print(transcription)
    print("\nSaved transcription to {}".format(output_path))
    print("Saved timing data to {}".format(timing_output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
