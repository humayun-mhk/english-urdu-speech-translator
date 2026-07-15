# English-Urdu Speech Translator

An offline-first, bidirectional speech translation application for translating
spoken English into Urdu and spoken Urdu into English. The project combines
automatic speech recognition, neural machine translation, text-to-speech, a
Gradio interface, and persistent SQLite history in a modular Python pipeline.

Recommended GitHub repository name: **`english-urdu-speech-translator`**

## Features

- English and Urdu speech recognition
- Automatic spoken-language detection
- Manual source-language selection for short or ambiguous recordings
- English-to-Urdu and Urdu-to-English text translation
- Urdu speech synthesis with Meta MMS
- English speech synthesis with Kokoro
- Browser interface for uploading or recording audio
- Command-line translation for local audio files
- Local model caching after the first download
- SQLite history for successful and failed translations
- Searchable translation history with processing-time measurements
- CPU execution with optional CUDA acceleration for NLLB

## System Architecture

The application uses a cascaded architecture. Each stage has one responsibility
and can be tested, debugged, or replaced independently.

```mermaid
flowchart LR
    A[Audio file or microphone] --> B[Audio validation]
    B --> C[Faster Whisper Small]
    C --> D[Language and confidence]
    C --> E[Source transcript]
    D --> F{Detected language}
    E --> G[NLLB-200 600M]
    F -->|English| G
    F -->|Urdu| G
    G --> H[Translated text]
    H --> I{Target language}
    I -->|Urdu| J[Meta MMS Urdu TTS]
    I -->|English| K[Kokoro 82M TTS]
    J --> L[Translated WAV]
    K --> L
    D --> M[(SQLite history)]
    E --> M
    H --> M
    L --> M
```

### Processing pipeline

1. The user uploads, records, or provides the path to an audio file.
2. Faster Whisper detects English or Urdu and transcribes the speech.
3. The application chooses the opposite language as the target.
4. NLLB-200 translates the transcript.
5. MMS generates Urdu speech or Kokoro generates English speech.
6. The translated waveform is written to `outputs/` as a WAV file.
7. Metadata, text, model names, timing, status, and errors are saved in SQLite.

## Model Architecture

| Stage | Model | Responsibility | Approximate download |
|---|---|---|---:|
| ASR | `faster-whisper` Small | Transcription and language detection | 484 MB |
| Translation | `facebook/nllb-200-distilled-600M` | English/Urdu text translation | 2.46 GB |
| Urdu TTS | `facebook/mms-tts-urd-script_arabic` | Urdu waveform generation | 145 MB |
| English TTS | `hexgrad/Kokoro-82M` | English waveform generation | About 350 MB |

Models load lazily: launching the interface does not load every model into RAM.
A model is loaded when its stage is used for the first time and remains cached for
later requests. Downloads are stored under `models/` and are excluded from Git.

Allow at least 12-15 GB of free disk space for the environment, PyTorch, model
weights, caches, and generated audio. CPU inference works but the first request
can take several minutes because large models must be loaded into memory.

## Component Design

### Application layer

`app.py` connects the service layer to two entry points:

- A Gradio browser interface with audio upload/recording and history views
- A command-line interface that accepts a local audio path

### Service layer

- `ASRService` validates and transcribes audio with Faster Whisper.
- `TranslationService` maps `en`/`ur` to NLLB language codes and translates text.
- `TTSService` selects MMS or Kokoro and saves the translated waveform.
- `HistoryService` initializes SQLite and handles insert, search, list, and delete operations.

### Persistence layer

SQLite stores records in the `translation_history` table:

```text
translation_history
|-- id
|-- created_at
|-- input_audio_path
|-- detected_language
|-- language_probability
|-- source_language
|-- target_language
|-- original_text
|-- translated_text
|-- translated_audio_path
|-- asr_model
|-- translation_model
|-- tts_model
|-- processing_time
|-- status
`-- error_message
```

Failures are saved as well as successful translations, making it possible to
inspect errors and measure pipeline reliability.

## Project Structure

```text
english-urdu-speech-translator/
|-- app.py                         # Gradio and command-line entry point
|-- config.py                      # Paths, model IDs, and language mappings
|-- requirements.txt               # Python dependencies
|-- README.md
|-- services/
|   |-- asr_service.py             # Whisper transcription and detection
|   |-- translation_service.py     # NLLB translation
|   |-- tts_service.py             # MMS and Kokoro synthesis
|   `-- history_service.py         # SQLite operations
|-- inputs/                         # Optional local input audio
|-- outputs/                        # Generated translated WAV files
|-- models/                         # Automatically downloaded model cache
`-- data/
    `-- translation_history.db     # Local translation history
```

## Requirements

- Windows, Linux, or macOS
- 64-bit Python 3.10, 3.11, or 3.12
- Python 3.12 recommended
- At least 12-15 GB free disk space
- At least 8 GB RAM; 16 GB recommended for smoother CPU inference
- Internet access for the initial model downloads
- Optional NVIDIA GPU with a CUDA-compatible PyTorch installation

Python 3.13 is not supported because Kokoro 0.9.4 does not provide a compatible
package for it.

## Installation

### Option 1: Conda

```powershell
conda create --name speech python=3.12 pip -y
conda activate speech
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Option 2: Python virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Confirm that the active interpreter is compatible:

```powershell
python --version
```

## Usage

### Browser interface

Start the local application:

```powershell
python app.py
```

Open `http://127.0.0.1:7860` in a browser. Keep the terminal open while using
the application; pressing `Ctrl+C` stops the server.

The interface provides:

- Audio upload and microphone recording
- Automatic, English, or Urdu source-language selection
- Detected language and confidence
- Original transcript and translated text
- Translated-audio playback
- Searchable translation history
- History-record deletion

### Command-line interface

Automatic language detection:

```powershell
python app.py "path\to\audio.wav"
```

Manual English source:

```powershell
python app.py "path\to\english.mp3" --source English
```

Manual Urdu source:

```powershell
python app.py "path\to\urdu.mp3" --source Urdu
```

The terminal prints the detected language, target language, transcript,
translation, output path, and processing time. Generated speech is saved under
`outputs/` and the complete result is stored in the database.

## Language Mapping

| Application code | Language | NLLB code | Target voice |
|---|---|---|---|
| `en` | English | `eng_Latn` | Kokoro `af_heart` |
| `ur` | Urdu | `urd_Arab` | MMS Urdu Arabic script |

## Performance Notes

- The first translation is the slowest because models must download and load.
- Later requests reuse models held in memory until the application stops.
- CPU-only processing may take several minutes for the first request.
- Short, clean recordings produce more reliable language detection.
- Manual source selection can help when an audio clip contains very little speech.
- Model-download progress appears in the terminal, not in the browser interface.
- The `hf_xet` message is an optional download-performance suggestion, not an error.

## Privacy

Audio processing, generated speech, and history storage are local after model
weights have been downloaded. The application does not intentionally upload user
audio to a translation API. Hugging Face is contacted to retrieve missing model
files during initial use.

## Limitations

- Only English and Urdu are accepted by the application workflow.
- Translation quality depends on transcription accuracy and recording quality.
- The cascaded design can propagate an ASR mistake into translation and speech.
- Generated speech does not preserve the original speaker's identity or prosody.
- CPU inference is significantly slower than GPU inference.
- The interface handles one complete pipeline request before displaying results.

## Troubleshooting

### `No matching distribution found for kokoro`

The environment is probably using Python 3.13 or newer. Create a Python 3.12
environment and reinstall the requirements.

### `ModuleNotFoundError: No module named 'gradio'`

Dependency installation stopped before completion. Activate the correct environment
and rerun `pip install -r requirements.txt`.

### The page remains on `processing`

The models are loading or running on CPU. Watch the terminal for download progress
or an exception. The first request can take several minutes.

### `Too little data for declared Content-Length`

The browser connection ended before Gradio finished delivering an output file.
This is a web-response error rather than evidence that model inference failed.

## Development Roadmap

- Stream stage-level progress to the browser
- Add configurable model/device settings
- Add database export and richer history filtering
- Add automated service and integration tests
- Add audio preprocessing and duration limits
- Investigate quantized translation for faster CPU inference
- Experiment with direct end-to-end speech translation models

## License

Add an appropriate project license before public distribution. Each pretrained
model also has its own license and usage terms; review the corresponding model
card before commercial deployment.
