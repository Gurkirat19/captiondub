import sys; sys.path.insert(0, ".")
import pytest
from app.pipeline import (parse_youtube_url, fmt_ts, to_srt, to_vtt, Segment,
                          fetch_transcript, translate_segments, synth_demo_voice)

@pytest.mark.parametrize("url", [
    "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "https://youtu.be/dQw4w9WgXcQ?t=9",
    "https://www.youtube.com/shorts/dQw4w9WgXcQ",
    "https://m.youtube.com/watch?v=dQw4w9WgXcQ&list=x",
    "dQw4w9WgXcQ"])
def test_parse_ok(url): assert parse_youtube_url(url) == "dQw4w9WgXcQ"

@pytest.mark.parametrize("url", ["https://example.com/watch?v=dQw4w9WgXcQ",
                                 "https://www.youtube.com/watch?v=short", "", "hello"])
def test_parse_bad(url):
    with pytest.raises(ValueError): parse_youtube_url(url)

def test_timestamps():
    assert fmt_ts(0) == "00:00:00,000"
    assert fmt_ts(3661.5) == "01:01:01,500"
    assert fmt_ts(61.25, vtt=True) == "00:01:01.250"

def test_srt_vtt():
    segs = [Segment(0, 2.5, "नमस्ते", "Hello"), Segment(2.5, 5, "धन्यवाद", "Thanks")]
    srt = to_srt(segs); assert "00:00:00,000 --> 00:00:02,500" in srt and "नमस्ते" in srt
    assert "Hello" in to_srt(segs, translated=True)
    vtt = to_vtt(segs, translated=True)
    assert vtt.startswith("WEBVTT") and "00:00:02.500" in vtt and "Thanks" in vtt

def test_demo_transcript_and_translation():
    segs, source = fetch_transcript("dQw4w9WgXcQ")
    assert segs and all(s.end > s.start for s in segs)
    translate_segments(segs, "en", source)
    if source.startswith("demo"):
        assert "captions" in segs[1].translated.lower()

def test_demo_voice_wav(tmp_path):
    segs, _ = fetch_transcript("dQw4w9WgXcQ")
    out = synth_demo_voice(segs, tmp_path / "dub.wav")
    assert out.exists() and out.stat().st_size > 100_000
