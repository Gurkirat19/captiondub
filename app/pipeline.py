"""Core caption + dubbing pipeline. Zero-key demo mode included."""
from __future__ import annotations
import math, re, struct, subprocess, wave
from dataclasses import dataclass, field, asdict
from pathlib import Path
from urllib.parse import urlparse, parse_qs

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

def parse_youtube_url(url: str) -> str:
    url = (url or "").strip()
    if VIDEO_ID_RE.match(url):
        return url
    p = urlparse(url)
    host = p.netloc.lower().removeprefix("www.").removeprefix("m.")
    vid = None
    if host in ("youtube.com", "music.youtube.com"):
        if p.path == "/watch":
            vid = (parse_qs(p.query).get("v") or [None])[0]
        else:
            m = re.match(r"^/(?:shorts|embed|live|v)/([A-Za-z0-9_-]{11})", p.path)
            vid = m.group(1) if m else None
    elif host == "youtu.be":
        vid = p.path.strip("/").split("/")[0]
    if not vid or not VIDEO_ID_RE.match(vid):
        raise ValueError("Not a valid YouTube video URL")
    return vid

@dataclass
class Segment:
    start: float
    end: float
    text: str
    translated: str = ""
    confidence: float = 0.0  # heuristic proxy, set by ml.analyse()
    def to_dict(self): return asdict(self)

# Demo transcript (Hindi, romanised in comments) so the whole flow works offline.
DEMO_SEGMENTS = [
    Segment(0.0, 3.2, "नमस्ते दोस्तों, आज हम एक नया प्रोजेक्ट बनाएंगे।"),
    Segment(3.2, 6.8, "यह प्रोजेक्ट किसी भी वीडियो के लिए कैप्शन बनाता है।"),
    Segment(6.8, 10.5, "आप लिंक पेस्ट करें और कैप्शन डाउनलोड करें।"),
    Segment(10.5, 14.6, "कैप्शन में हर लाइन का सही समय होता है।"),
    Segment(14.6, 18.9, "आप कैप्शन को अंग्रेज़ी में भी बदल सकते हैं।"),
    Segment(18.9, 23.4, "धन्यवाद, अगले वीडियो में फिर मिलेंगे।"),
]
DEMO_TRANSLATIONS = [
    "Hello friends, today we will build a new project.",
    "This project creates captions for any video.",
    "Paste the link and download the captions.",
    "Every caption line carries its correct timestamp.",
    "You can also translate the captions into English.",
    "Thank you, see you in the next video.",
]
# Small built-in glossary for demo-mode word fallback (honest, limited).
GLOSSARY = {"नमस्ते":"hello","धन्यवाद":"thank you","वीडियो":"video","कैप्शन":"captions",
            "प्रोजेक्ट":"project","लिंक":"link","समय":"time","अंग्रेज़ी":"English"}

def fetch_transcript(video_id: str, languages=("hi","en")):
    """Real transcript via youtube-transcript-api if installed; else demo data.
    Returns (segments, source_label). Never fabricates for a real video silently:
    demo fallback is labelled."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
        try:
            fetched = YouTubeTranscriptApi().fetch(video_id, languages=list(languages))
            rows = fetched.to_raw_data()
        except Exception:
            rows = YouTubeTranscriptApi.get_transcript(video_id, languages=list(languages))
        segs = [Segment(float(r["start"]), float(r["start"])+float(r.get("duration",2.0)),
                        r["text"].replace("\n"," ").strip()) for r in rows if r.get("text")]
        if segs:
            return segs, "youtube-captions"
    except Exception:
        pass
    return [Segment(s.start,s.end,s.text) for s in DEMO_SEGMENTS], "demo-transcript (install youtube-transcript-api for live captions)"

def translate_segments(segments, target="en", source_label=""):
    """Translate to English. Demo transcript has curated translation; live text
    uses Gemini/Groq if a key is set (providers.py), else glossary fallback."""
    from .providers import llm_translate
    texts = [s.text for s in segments]
    if source_label.startswith("demo") and len(texts) == len(DEMO_TRANSLATIONS):
        out = DEMO_TRANSLATIONS
    else:
        out = llm_translate(texts, target) or [
            " ".join(GLOSSARY.get(w.strip("।.,"), w) for w in t.split()) for t in texts]
    for s, t in zip(segments, out):
        s.translated = t
    return segments

def fmt_ts(seconds: float, vtt=False) -> str:
    seconds = max(0.0, seconds)
    h, rem = divmod(int(seconds), 3600); m, s = divmod(rem, 60)
    ms = int(round((seconds - int(seconds)) * 1000))
    if ms == 1000: s += 1; ms = 0
    sep = "." if vtt else ","
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"

def to_srt(segments, translated=False) -> str:
    lines = []
    for i, s in enumerate(segments, 1):
        text = (s.translated if translated and s.translated else s.text)
        lines += [str(i), f"{fmt_ts(s.start)} --> {fmt_ts(s.end)}", text, ""]
    return "\n".join(lines)

def to_vtt(segments, translated=False) -> str:
    lines = ["WEBVTT", ""]
    for s in segments:
        text = (s.translated if translated and s.translated else s.text)
        lines += [f"{fmt_ts(s.start,True)} --> {fmt_ts(s.end,True)}", text, ""]
    return "\n".join(lines)

def synth_demo_voice(segments, out_path: Path, rate=22050):
    """Zero-key placeholder voice: soft pitched tone per word, timed to segments.
    Clearly a demo placeholder, not speech. Real TTS: edge-tts/gTTS via providers."""
    total = max((s.end for s in segments), default=0) + 0.3
    frames = bytearray()
    for seg in segments:
        words = max(1, len((seg.translated or seg.text).split()))
        seg_dur = max(0.4, seg.end - seg.start)
        for w in range(words):
            dur = seg_dur / words
            freq = 130 + 40 * math.sin(w * 1.7)
            n = int(rate * dur * 0.82)
            for i in range(n):
                env = math.sin(math.pi * i / max(1, n)) ** 1.5
                val = int(9000 * env * (math.sin(2*math.pi*freq*i/rate)
                        + 0.35*math.sin(4*math.pi*freq*i/rate)))
                frames += struct.pack("<h", max(-32767, min(32767, val)))
            frames += b"\x00\x00" * int(rate * dur * 0.18)
    # pad/truncate to total duration
    target = int(rate * total) * 2
    frames = frames[:target] + b"\x00" * max(0, target - len(frames))
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(rate)
        wf.writeframes(bytes(frames))
    return out_path

def make_dubbed_video(audio: Path, srt: Path, out_path: Path, title="Dubbed video"):
    """Mux dubbed audio + burned-in caption track onto a generated title card
    (demo). With a real source file, swap lavfi input for the downloaded video."""
    dur = 24
    try:
        with wave.open(str(audio)) as wf:
            dur = max(2, int(wf.getnframes() / wf.getframerate()) + 1)
    except Exception:
        pass
    safe = title.replace("'", "").replace(":", " ")[:60]
    cmd = ["ffmpeg","-y","-f","lavfi","-i",f"color=c=0x14161a:s=1280x720:r=25:d={dur}",
           "-i",str(audio),"-i",str(srt),
           "-vf",f"drawtext=text='{safe}':fontcolor=white:fontsize=42:x=(w-text_w)/2:y=(h-text_h)/2",
           "-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac","-c:s","mov_text",
           "-shortest",str(out_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        # retry without subtitles/drawtext (font/subtitle support varies)
        cmd2 = ["ffmpeg","-y","-f","lavfi","-i",f"color=c=0x14161a:s=1280x720:r=25:d={dur}",
                "-i",str(audio),"-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac",
                "-shortest",str(out_path)]
        r = subprocess.run(cmd2, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            raise RuntimeError("ffmpeg mux failed: " + r.stderr[-400:])
    return out_path
