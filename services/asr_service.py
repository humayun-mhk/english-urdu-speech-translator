from __future__ import annotations

from pathlib import Path

from config import ASR_MODEL, MODEL_DIR


class ASRService:
    def __init__(self) -> None:
        self._model = None

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            # int8 works on CPU and uses considerably less memory.
            self._model = WhisperModel(
                ASR_MODEL,
                device="cpu",
                compute_type="int8",
                download_root=str(MODEL_DIR / "whisper-small"),
            )
        return self._model

    def transcribe(self, audio_path: str | Path, language: str | None = None) -> dict:
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        segments, info = self._load().transcribe(
            str(path), language=language, beam_size=5, vad_filter=True
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        detected = info.language
        if detected not in ("en", "ur"):
            raise ValueError(
                f"Detected '{detected}'. This application currently supports English and Urdu only."
            )
        return {
            "text": text,
            "language": detected,
            "probability": float(info.language_probability),
        }

