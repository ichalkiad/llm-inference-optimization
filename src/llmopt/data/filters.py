"""
Filters for calibration prompts and images: duplicates, overlap with the benchmarks, language, personal data, junk.

Overlap with a benchmark is the one that invalidates results silently: a recipe tuned on benchmark items looks better
than it is. Text is compared by shared sequences of 13 words, images by perceptual hash.
"""

import collections
import io
import re
from pathlib import Path

import numpy as np

NGRAM, PHASH_DISTANCE = 13, 4
WORD = re.compile(r"\w+")
_MULTIPLIER = np.uint64(1099511628211)
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_COUNTED = re.compile(f"[{_CJK}]|[^\\W{_CJK}]+")        # Chinese and Japanese: each character counts as a word


def words(text):
    return WORD.findall(text.lower())


def word_count(text):
    return len(_COUNTED.findall(text))


def ngram_hashes(text, n=NGRAM):
    """Hashes of all word n-grams (uint64; empty for fewer than n words)."""
    import xxhash
    tokens = words(text)
    if len(tokens) < n:
        return np.empty(0, np.uint64)
    unique = {t: xxhash.xxh3_64_intdigest(t.encode()) for t in set(tokens)}
    hashed = np.fromiter((unique[t] for t in tokens), dtype=np.uint64, count=len(tokens))
    combined = np.zeros(len(tokens) - n + 1, np.uint64)
    with np.errstate(over="ignore"):
        for k in range(n):
            combined = combined * _MULTIPLIER + hashed[k:k + len(combined)]
    return combined


def open_image(data):
    from PIL import Image
    return Image.open(io.BytesIO(data["bytes"] if isinstance(data, dict) else data))


def perceptual_hash(image):
    import imagehash
    return int(str(imagehash.phash(image.convert("RGB"))), 16)


def _distance(value, hashes):
    return np.bitwise_count(np.bitwise_xor(hashes, np.uint64(value)))


class EvaluationIndex:
    """13-grams and image hashes of every evaluation set (stages/02_calibration_data/build_eval_index.py)."""

    def __init__(self, folder):
        self.ngrams = {p.stem: np.load(p) for p in sorted(Path(folder).glob("*.npy"))}
        if not self.ngrams:
            raise SystemExit(f"no evaluation index in {folder}: run build_eval_index.py first")
        self.images = np.load(Path(folder) / "images.npz")["hashes"]

    def text_hits(self, text):
        """The evaluation sets that share a 13-word sequence with the text."""
        grams, hits = np.unique(ngram_hashes(text)), []
        for name, table in self.ngrams.items():
            if len(grams) and len(table):
                position = np.minimum(np.searchsorted(table, grams), len(table) - 1)
                if np.any(table[position] == grams):
                    hits.append(name)
        return hits

    def image_hit(self, value):
        return bool(len(self.images)) and bool((_distance(value, self.images) <= PHASH_DISTANCE).any())


class Duplicates:
    """Exact and near duplicates of texts (MinHash over word 5-grams, Jaccard 0.8) and of images."""

    def __init__(self):
        from datasketch import MinHashLSH
        self.exact, self.images = set(), []
        self.near, self.signatures = MinHashLSH(threshold=0.8, num_perm=128), {}

    def _signature(self, text):
        from datasketch import MinHash
        tokens, signature = words(text), MinHash(num_perm=128, seed=1)
        signature.update_batch([s.encode() for s in {" ".join(tokens[i:i + 5])
                                                     for i in range(max(len(tokens) - 4, 1))}])
        return signature

    def new_text(self, text):
        """True, and remembered, if no similar text was seen before."""
        key, signature = " ".join(text.lower().split()), self._signature(text)
        if key in self.exact or any(signature.jaccard(self.signatures[k]) >= 0.8 for k in self.near.query(signature)):
            return False
        self.exact.add(key)
        name = str(len(self.signatures))
        self.near.insert(name, signature)
        self.signatures[name] = signature
        return True

    def new_image(self, value):
        if self.images and (_distance(value, np.array(self.images, np.uint64)) <= PHASH_DISTANCE).any():
            return False
        self.images.append(value)
        return True


_CODE_OR_MATH = re.compile(r"```.*?```|\$\$.*?\$\$|\$[^$\n]*\$|\\\(.*?\\\)|\\\[.*?\\\]|https?://\S+", re.S)


class Language:
    """The language of a text's prose as an ISO 639-3 code; None if there is too little prose."""

    def __init__(self):
        from lingua import LanguageDetectorBuilder
        self.detector = LanguageDetectorBuilder.from_all_languages().build()

    def __call__(self, text):
        prose = _CODE_OR_MATH.sub(" ", text)[:2000]
        found = self.detector.detect_language_of(prose) if len(words(prose)) >= 3 else None
        return found.iso_code_639_3.name.lower() if found else None


EMAIL = re.compile(r"\b[\w.+-]+@((?:[\w-]+\.)+[A-Za-z]{2,})\b")
PLACEHOLDER = re.compile(r"(?:^|\.)(?:example\.(?:com|org|net)|test|invalid|localhost|domain\.com)$", re.I)
PHONE = re.compile(r"\+\d{1,3}[\s.-]?\(?\d{1,4}\)?(?:[\s.-]?\d{2,4}){2,4}\b|\(?\b\d{3}\)?[-.\s]\d{3}[-.]\d{4}\b"
                   r"|(?i:\b(?:phone|tel|mobile|cell|telefon|t[ée]l[ée]phone|telefono|handy)\b)\W{0,5}[\d\s()+./-]{8,}")
SECRET = re.compile(r"\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}|sk-(?:ant-)?[A-Za-z0-9_-]{20,}"
                    r"|hf_[A-Za-z0-9]{30,}|xox[abprs]-[\w-]{10,}|AIza[0-9A-Za-z_-]{35}|glpat-[\w-]{20,})"
                    r"|-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"
                    r"|(?i:\b(?:api[_-]?key|secret|token|password|passwd|bearer)\b)\s*[:=]\s*['\"]?"
                    r"[A-Za-z0-9_\-/+=]{16,}")


def personal_or_secret(text):
    """Contains an e-mail address (placeholder domains excepted), a phone number or a credential."""
    return any(not PLACEHOLDER.search(m[1]) for m in EMAIL.finditer(text)) or bool(PHONE.search(text)
                                                                                   or SECRET.search(text))


def junk(text):
    """Over 20% unprintable characters, or an encoded blob."""
    bad = sum(c == "\ufffd" or (not c.isprintable() and c not in "\n\r\t") for c in text)
    return not text or bad > 0.2 * len(text) or bool(re.search(r"[A-Za-z0-9+/=]{500,}", text))


def looping(tokens, window=50, repeats=10):
    """A window of output tokens that occurs `repeats` times: the generation got stuck."""
    if len(tokens) < window * repeats:
        return False
    counts = collections.Counter(tuple(tokens[i:i + window]) for i in range(len(tokens) - window + 1))
    return counts.most_common(1)[0][1] >= repeats


class Screen:
    """All filters in a fixed order; counts why candidates were dropped, per source."""

    def __init__(self, index, count_tokens, image_tokens):
        self.index, self.count_tokens, self.image_tokens = index, count_tokens, image_tokens
        self.language, self.duplicates, self.dropped = Language(), Duplicates(), collections.Counter()

    def accepts(self, candidate, max_tokens):
        reason = self._problem(candidate, max_tokens)
        if reason:
            self.dropped[(candidate["group"], reason)] += 1
        return reason is None

    def _problem(self, c, max_tokens):
        text, image = c["check"], c.get("image")
        if text:
            if junk(text):
                return "junk"
            if word_count(text) < 5 and image is None:
                return "too short"
            if personal_or_secret(text):
                return "personal data"
            found = self.language(text) if c.get("language") else None
            if c.get("language") and found != c["language"] and not (found is None and c.get("formulas")):
                return "language"
            if self.index.text_hits(text):
                return "benchmark overlap"
        tokens = self.count_tokens(c["messages"], c.get("tools"))
        if image is not None:
            picture = open_image(image)
            tokens += self.image_tokens(*picture.size)
        if max_tokens and tokens > max_tokens:
            return "too many tokens"
        if image is not None:            # different images may share a question: only the image must be new
            value = perceptual_hash(picture)
            if self.index.image_hit(value):
                return "benchmark overlap (image)"
            if not self.duplicates.new_image(value):
                return "duplicate image"
        elif not self.duplicates.new_text(text):
            return "duplicate"
        return None
