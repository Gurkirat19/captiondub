"""Optional real providers. All optional; demo mode needs zero keys."""
import os, json, urllib.request

def llm_translate(texts, target="en"):
    """Gemini or Groq translation if a key is configured; else None."""
    prompt = ("Translate each line to English. Return ONLY a JSON array of strings, "
              f"same length ({len(texts)}):\n" + json.dumps(texts, ensure_ascii=False))
    try:
        if os.getenv("GEMINI_API_KEY"):
            url = ("https://generativelanguage.googleapis.com/v1beta/models/"
                   "gemini-2.0-flash:generateContent?key=" + os.environ["GEMINI_API_KEY"])
            body = {"contents":[{"parts":[{"text":prompt}]}]}
            req = urllib.request.Request(url, json.dumps(body).encode(),
                                         {"Content-Type":"application/json"})
            data = json.load(urllib.request.urlopen(req, timeout=60))
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        elif os.getenv("GROQ_API_KEY"):
            body = {"model":"llama-3.3-70b-versatile",
                    "messages":[{"role":"user","content":prompt}]}
            req = urllib.request.Request(
                "https://api.groq.com/openai/v1/chat/completions",
                json.dumps(body).encode(),
                {"Content-Type":"application/json",
                 "Authorization":"Bearer " + os.environ["GROQ_API_KEY"]})
            data = json.load(urllib.request.urlopen(req, timeout=60))
            text = data["choices"][0]["message"]["content"]
        else:
            return None
        out = json.loads(text[text.index("["):text.rindex("]")+1])
        return out if isinstance(out, list) and len(out) == len(texts) else None
    except Exception:
        return None

def real_tts(text, out_path):
    """edge-tts if installed (no key, needs network). Returns path or None."""
    try:
        import asyncio, edge_tts
        asyncio.run(edge_tts.Communicate(text, "en-US-AriaNeural").save(str(out_path)))
        return out_path
    except Exception:
        return None


def whisper_transcribe(audio_path, model_size="base"):
    """Real ASR stage: Whisper speech-to-text with timestamps.
    Uses faster-whisper if installed, else openai-whisper, else None
    (pipeline then falls back to YouTube captions / labelled demo).
    Returns list of Segment or None."""
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        rows, _info = model.transcribe(str(audio_path), word_timestamps=False)
        from .pipeline import Segment
        return [Segment(float(r.start), float(r.end), r.text.strip()) for r in rows if r.text.strip()]
    except Exception:
        pass
    try:
        import whisper
        result = whisper.load_model(model_size).transcribe(str(audio_path))
        from .pipeline import Segment
        return [Segment(float(r["start"]), float(r["end"]), r["text"].strip())
                for r in result.get("segments", []) if r.get("text", "").strip()]
    except Exception:
        return None
