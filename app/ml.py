"""ML layer for CaptionDub — Gurkirat's AI/ML + GenAI domain framing.

Everything here runs with zero API keys and zero heavy dependencies:
- WER via word-level Levenshtein (edit distance), the standard ASR metric.
- Confidence is a transparent heuristic proxy (speech rate + segment length),
  labelled as such — it is NOT a model probability.
- Embeddings are TF-IDF vectors built from scratch + cosine similarity
  (semantic search over the transcript; swap in sentence-transformers /
  Cohere / Pinecone in production — same interface).
- Summary is extractive (TF-scored sentences), chapters split on topic
  shift (keyword overlap drop), sentiment is a small lexicon scorer.
Optional real models plug in via providers.py (Whisper ASR, Gemini/Groq
translation, edge-tts neural voice) without changing this interface.
"""
from __future__ import annotations
import math, re
from collections import Counter

MODEL_REGISTRY = [
    {"stage": "asr", "name": "Whisper (OpenAI)", "task": "Speech-to-text (ASR)",
     "role": "Transcribes audio to timestamped text when no captions exist",
     "fallback": "YouTube captions API → labelled demo transcript",
     "install": "pip install faster-whisper  # or openai-whisper"},
    {"stage": "translation", "name": "Gemini 2.0 Flash / Llama-3.3-70B (Groq)",
     "task": "NLP machine translation", "role": "Segment-wise translation to English",
     "fallback": "Curated demo translation + glossary", "install": "set GEMINI_API_KEY or GROQ_API_KEY"},
    {"stage": "tts", "name": "edge-tts (Microsoft neural voices)", "task": "Text-to-speech",
     "role": "Timed dubbed voice track per segment",
     "fallback": "Zero-key placeholder tone (labelled demo)", "install": "pip install edge-tts"},
    {"stage": "embeddings", "name": "TF-IDF embeddings (from scratch)",
     "task": "Semantic search / RAG retrieval",
     "role": "Cosine search over transcript segments",
     "fallback": "— (always available, no key)",
     "install": "production: sentence-transformers + ChromaDB/Pinecone"},
    {"stage": "nlp", "name": "Extractive summarisation + lexicon sentiment",
     "task": "NLP analytics", "role": "Summary, chapters, sentiment per segment",
     "fallback": "— (always available, no key)",
     "install": "production: LLM summarisation via Gemini/Groq"},
]

STOP = set("the a an and or of to in is are was were for on with as at by it this that "
           "you your we our they he she i me my be will can do does have has had not but "
           "if then so such into from about over after before".split())
POS = set("great good excellent amazing love happy best awesome thank thanks welcome "
          "beautiful perfect wonderful enjoy success win glad fantastic brilliant".split())
NEG = set("bad terrible hate worst problem error fail failed wrong difficult sad angry "
          "poor broken danger risk loss unfortunately sorry hard".split())

def tokens(text: str):
    return re.findall(r"[a-z0-9']+", (text or "").lower())

def word_error_rate(reference: str, hypothesis: str) -> dict:
    """WER = (S + D + I) / N via word-level Levenshtein. Standard ASR metric."""
    ref, hyp = tokens(reference), tokens(hypothesis)
    if not ref:
        return {"wer": None, "note": "reference transcript required"}
    # DP edit distance with backtrace counts
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = i
    for j in range(m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    edits = dp[n][m]
    return {"wer": round(edits / n, 4), "word_accuracy": round(max(0.0, 1 - edits / n), 4),
            "edits": edits, "reference_words": n, "hypothesis_words": m}

def segment_confidence(seg) -> float:
    """Heuristic confidence proxy in [0.5, 0.99]: penalises very fast/slow
    speech and ultra-short segments. Labelled proxy, not a model probability."""
    dur = max(0.1, seg.end - seg.start)
    wpm = len(tokens(seg.translated or seg.text)) / dur * 60
    rate_penalty = min(0.35, abs(wpm - 150) / 400)          # ~150 wpm is natural
    len_penalty = 0.08 if dur < 1.0 else 0.0
    return round(max(0.5, min(0.99, 0.97 - rate_penalty - len_penalty)), 3)

def alignment_metrics(segments, reference_text: str = "") -> dict:
    if not segments:
        return {}
    confs = [segment_confidence(s) for s in segments]
    total_dur = max(s.end for s in segments) - min(s.start for s in segments)
    speech = sum(s.end - s.start for s in segments)
    words = sum(len(tokens(s.translated or s.text)) for s in segments)
    gaps = [max(0.0, segments[i + 1].start - segments[i].end)
            for i in range(len(segments) - 1)]
    hyp = " ".join(s.translated or s.text for s in segments)
    wer = word_error_rate(reference_text, hyp) if reference_text else \
        {"wer": None, "note": "pass reference_text to score WER against ground truth"}
    return {
        "segments": len(segments), "words": words,
        "duration_s": round(total_dur, 1),
        "speech_coverage": round(speech / total_dur, 3) if total_dur else 0,
        "words_per_minute": round(words / (speech / 60)) if speech else 0,
        "avg_confidence_proxy": round(sum(confs) / len(confs), 3),
        "min_confidence_proxy": min(confs),
        "avg_gap_s": round(sum(gaps) / len(gaps), 2) if gaps else 0,
        "wer": wer,
    }

# ---- TF-IDF embeddings + cosine semantic search (from scratch) ----
class TfidfIndex:
    def __init__(self, docs: list[str]):
        self.docs = docs
        self.doc_tokens = [tokens(d) for d in docs]
        df = Counter()
        for toks in self.doc_tokens:
            df.update(set(toks))
        n = max(1, len(docs))
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self.vectors = [self._vec(toks) for toks in self.doc_tokens]

    def _vec(self, toks):
        tf = Counter(toks)
        v = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    def search(self, query: str, top_k: int = 3):
        qv = self._vec(tokens(query))
        scored = []
        for i, dv in enumerate(self.vectors):
            score = sum(qv.get(t, 0) * w for t, w in dv.items())
            scored.append((round(score, 4), i))
        scored.sort(reverse=True)
        return [{"index": i, "score": s, "text": self.docs[i]}
                for s, i in scored[:top_k] if s > 0]

def semantic_search(segments, query: str, top_k: int = 3):
    texts = [(s.translated or s.text) for s in segments]
    hits = TfidfIndex(texts).search(query, top_k)
    for h in hits:
        seg = segments[h["index"]]
        h["start"], h["end"] = seg.start, seg.end
    return hits

# ---- NLP analytics: summary, chapters, sentiment ----
def summarise(segments, max_sentences: int = 3) -> str:
    texts = [(s.translated or s.text).strip() for s in segments if (s.translated or s.text).strip()]
    if not texts:
        return ""
    freq = Counter(t for txt in texts for t in tokens(txt) if t not in STOP)
    scored = []
    for i, txt in enumerate(texts):
        toks = [t for t in tokens(txt) if t not in STOP]
        score = sum(freq[t] for t in toks) / max(1, len(toks))
        scored.append((score, i, txt))
    top = sorted(sorted(scored, reverse=True)[:max_sentences], key=lambda x: x[1])
    return " ".join(t for _, _, t in top)

def chapters(segments, min_gap_s: float = 20.0):
    """Split into chapters on long pauses or topic shift (keyword overlap)."""
    if not segments:
        return []
    out, start_idx = [], 0
    def keywords(i, j):
        return set(t for s in segments[i:j] for t in tokens(s.translated or s.text)
                   if t not in STOP and len(t) > 3)
    for i in range(1, len(segments)):
        gap = segments[i].start - segments[i - 1].end
        prev, cur = keywords(max(start_idx, i - 3), i), keywords(i, min(len(segments), i + 3))
        overlap = len(prev & cur) / max(1, min(len(prev), len(cur))) if prev and cur else 1
        long_enough = segments[i].start - segments[start_idx].start >= min_gap_s
        if long_enough and (gap > 2.0 or overlap < 0.08):
            out.append(_chapter(segments, start_idx, i))
            start_idx = i
    out.append(_chapter(segments, start_idx, len(segments)))
    return out

def _chapter(segments, i, j):
    title_src = (segments[i].translated or segments[i].text).strip()
    title = " ".join(title_src.split()[:6]).rstrip(".,") or f"Part {i + 1}"
    return {"title": title, "start": segments[i].start,
            "end": segments[j - 1].end, "segments": j - i}

def sentiment(segments) -> dict:
    per, pos_total, neg_total = [], 0, 0
    for s in segments:
        toks = tokens(s.translated or s.text)
        p = sum(t in POS for t in toks); n = sum(t in NEG for t in toks)
        pos_total += p; neg_total += n
        score = (p - n) / max(1, p + n)
        per.append({"start": s.start, "score": round(score, 2),
                    "label": "positive" if score > 0.2 else "negative" if score < -0.2 else "neutral"})
    overall = (pos_total - neg_total) / max(1, pos_total + neg_total)
    return {"overall_score": round(overall, 2),
            "overall_label": "positive" if overall > 0.2 else "negative" if overall < -0.2 else "neutral",
            "positive_hits": pos_total, "negative_hits": neg_total, "per_segment": per}

def analyse(segments, reference_text: str = "") -> dict:
    for s in segments:
        s.confidence = segment_confidence(s)
    return {"metrics": alignment_metrics(segments, reference_text),
            "summary": summarise(segments),
            "chapters": chapters(segments),
            "sentiment": sentiment(segments)}
