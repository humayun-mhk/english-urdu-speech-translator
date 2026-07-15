from __future__ import annotations

from pathlib import Path

import torch

from config import LANGUAGES, MODEL_DIR, TRANSLATION_MODEL


class TranslationService:
    def __init__(self) -> None:
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            cache = str(MODEL_DIR / "nllb-600m")
            # Once the PyTorch checkpoint is cached, force offline resolution for
            # this model. This prevents Hugging Face from fetching the separate
            # 2.46 GB SafeTensor representation of the same weights.
            has_pytorch_weights = any(Path(cache).rglob("pytorch_model.bin"))
            self._tokenizer = AutoTokenizer.from_pretrained(TRANSLATION_MODEL, cache_dir=cache)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                TRANSLATION_MODEL,
                cache_dir=cache,
                dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                # The repository also contains a 2.46 GB SafeTensor copy. Use the
                # already-downloaded PyTorch weights instead of caching both.
                use_safetensors=False,
                local_files_only=has_pytorch_weights,
            )
            self._model.to("cuda" if torch.cuda.is_available() else "cpu")
            self._model.eval()
        return self._tokenizer, self._model

    def translate(self, text: str, source_language: str, target_language: str) -> str:
        if not text.strip():
            raise ValueError("The transcript is empty.")
        tokenizer, model = self._load()
        tokenizer.src_lang = LANGUAGES[source_language]["nllb"]
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {key: value.to(model.device) for key, value in inputs.items()}
        target_id = tokenizer.convert_tokens_to_ids(LANGUAGES[target_language]["nllb"])
        with torch.inference_mode():
            output = model.generate(**inputs, forced_bos_token_id=target_id, max_new_tokens=512)
        return tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()
