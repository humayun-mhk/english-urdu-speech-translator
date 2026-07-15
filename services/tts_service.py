from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from config import MODEL_DIR, URDU_TTS_MODEL


class TTSService:
    def __init__(self) -> None:
        self._urdu = None
        self._english = None

    def _load_urdu(self):
        if self._urdu is None:
            from transformers import AutoTokenizer, VitsModel

            cache = str(MODEL_DIR / "mms-urdu")
            tokenizer = AutoTokenizer.from_pretrained(URDU_TTS_MODEL, cache_dir=cache)
            model = VitsModel.from_pretrained(URDU_TTS_MODEL, cache_dir=cache)
            model.eval()
            self._urdu = tokenizer, model
        return self._urdu

    def _urdu_audio(self, text: str) -> tuple[np.ndarray, int]:
        tokenizer, model = self._load_urdu()
        inputs = tokenizer(text, return_tensors="pt")
        with torch.inference_mode():
            waveform = model(**inputs).waveform.squeeze().cpu().numpy()
        return waveform, int(model.config.sampling_rate)

    def _english_audio(self, text: str) -> tuple[np.ndarray, int]:
        if self._english is None:
            from kokoro import KPipeline

            self._english = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
        chunks = [audio for _, _, audio in self._english(text, voice="af_heart", speed=1)]
        if not chunks:
            raise RuntimeError("Kokoro did not generate any audio.")
        return np.concatenate([np.asarray(chunk) for chunk in chunks]), 24000

    def synthesize(self, text: str, language: str, output_path: str | Path) -> Path:
        if not text.strip():
            raise ValueError("Cannot synthesize empty text.")
        waveform, sample_rate = (
            self._urdu_audio(text) if language == "ur" else self._english_audio(text)
        )
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(output, waveform, sample_rate)
        return output

