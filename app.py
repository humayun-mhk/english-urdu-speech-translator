from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import gradio as gr

from config import (
    ASR_MODEL,
    ENGLISH_TTS_MODEL,
    LANGUAGES,
    OUTPUT_DIR,
    TRANSLATION_MODEL,
    URDU_TTS_MODEL,
)
from services.asr_service import ASRService
from services.history_service import HistoryService
from services.translation_service import TranslationService
from services.tts_service import TTSService

asr = ASRService()
translator = TranslationService()
tts = TTSService()
history = HistoryService()


def translate_audio(audio_path: str, source_choice: str = "Automatic"):
    if not audio_path:
        raise gr.Error("Upload or record an audio file first.")
    started = time.perf_counter()
    manual = {"English": "en", "Urdu": "ur"}.get(source_choice)
    record = {"input_audio_path": str(audio_path), "status": "failed"}
    try:
        result = asr.transcribe(audio_path, language=manual)
        source = manual or result["language"]
        target = "ur" if source == "en" else "en"
        translated = translator.translate(result["text"], source, target)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output = OUTPUT_DIR / f"{source}_to_{target}_{stamp}.wav"
        tts.synthesize(translated, target, output)
        elapsed = time.perf_counter() - started
        record.update({
            "detected_language": result["language"],
            "language_probability": result["probability"],
            "source_language": source,
            "target_language": target,
            "original_text": result["text"],
            "translated_text": translated,
            "translated_audio_path": str(output),
            "asr_model": ASR_MODEL,
            "translation_model": TRANSLATION_MODEL,
            "tts_model": URDU_TTS_MODEL if target == "ur" else ENGLISH_TTS_MODEL,
            "processing_time": elapsed,
            "status": "success",
        })
        history.save(record)
        return (
            f"{LANGUAGES[source]['name']} ({result['probability']:.2%} confidence)",
            LANGUAGES[target]["name"], result["text"], translated, str(output),
            f"Completed in {elapsed:.2f} seconds",
        )
    except Exception as exc:
        record.update({"processing_time": time.perf_counter() - started, "error_message": str(exc)})
        history.save(record)
        raise gr.Error(str(exc)) from exc


def history_rows(search: str = ""):
    fields = ["id", "created_at", "detected_language", "target_language", "original_text", "translated_text", "processing_time", "status"]
    return [[row.get(field) for field in fields] for row in history.list(search)]


def delete_history(record_id):
    if record_id is not None:
        history.delete(int(record_id))
    return history_rows()


def build_ui():
    with gr.Blocks(title="English–Urdu Speech Translation") as demo:
        gr.Markdown("# English–Urdu Speech Translation\nUpload or record speech. Models download automatically on first use.")
        with gr.Tab("Translate"):
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Source speech")
            source = gr.Radio(["Automatic", "English", "Urdu"], value="Automatic", label="Source language")
            button = gr.Button("Translate", variant="primary")
            with gr.Row():
                detected = gr.Textbox(label="Detected language")
                target = gr.Textbox(label="Target language")
            original = gr.Textbox(label="Original transcript", lines=4)
            translated = gr.Textbox(label="Translation", lines=4)
            output_audio = gr.Audio(label="Translated speech")
            status = gr.Textbox(label="Status")
            button.click(translate_audio, [audio, source], [detected, target, original, translated, output_audio, status])
        with gr.Tab("History"):
            search = gr.Textbox(label="Search transcript or translation")
            refresh = gr.Button("Search / Refresh")
            table = gr.Dataframe(
                headers=["ID", "Created", "Source", "Target", "Transcript", "Translation", "Seconds", "Status"],
                value=history_rows(), interactive=False,
            )
            with gr.Row():
                delete_id = gr.Number(label="Record ID to delete", precision=0)
                delete_button = gr.Button("Delete record", variant="stop")
            refresh.click(history_rows, search, table)
            delete_button.click(delete_history, delete_id, table)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="?", help="Optional audio path for console mode")
    parser.add_argument("--source", choices=["Automatic", "English", "Urdu"], default="Automatic")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    if args.audio:
        labels = ("Detected", "Target", "Transcript", "Translation", "Audio", "Status")
        for label, value in zip(labels, translate_audio(args.audio, args.source)):
            print(f"{label}: {value}")
    else:
        build_ui().launch(share=args.share)

