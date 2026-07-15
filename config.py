import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "inputs"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "translation_history.db"

ASR_MODEL = "small"
TRANSLATION_MODEL = "facebook/nllb-200-distilled-600M"
URDU_TTS_MODEL = "facebook/mms-tts-urd-script_arabic"
ENGLISH_TTS_MODEL = "hexgrad/Kokoro-82M"

LANGUAGES = {
    "en": {"name": "English", "nllb": "eng_Latn"},
    "ur": {"name": "Urdu", "nllb": "urd_Arab"},
}

for directory in (INPUT_DIR, OUTPUT_DIR, MODEL_DIR, DATA_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Keep Hugging Face/Kokoro downloads local to this project by default.
os.environ.setdefault("HF_HOME", str(MODEL_DIR / "huggingface"))
