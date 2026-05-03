import os
import json
from faster_whisper import WhisperModel


def transcribe_audio(audio_path: str, output_path: str):
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    print("[INFO] Loading Whisper model...")
    model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)  

    print("[INFO] Transcribing audio...")
    segments, info = model.transcribe(audio_path, beam_size=5)

    transcription = []
    full_text = ""

    for segment in segments:
        segment_data = {
            "start": segment.start,
            "end": segment.end,
            "text": segment.text,
            "avg_logprob": segment.avg_logprob
        }
        transcription.append(segment_data)
        full_text += segment.text + " "

    result = {
        "full_transcript": full_text.strip(),
        "segments": transcription,
        "language": info.language,
        "duration": info.duration
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    print(f"[SUCCESS] Transcription saved to {output_path}")
    return result


if __name__ == "__main__":
    audio_file = "input/investor_sample.mp3"
    output_file = "output/transcript.json"

    transcribe_audio(audio_file, output_file)