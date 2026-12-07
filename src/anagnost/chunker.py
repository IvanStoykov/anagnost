"""Text normalization + cadence-preserving sentence chunking.

Rules from the Kokoro optimization research:
- never micro-chunk mid-clause: full sentences, clause-split only past budget
- shorter FIRST unit so time-to-first-audio stays low
- '__PAUSE__' markers carry paragraph breaks
- list enumerators ("1.", "2)") stay attached to their item, not dropped
"""

from __future__ import annotations

import re

IDEAL_BUDGET = 220        # chars; clause-split only beyond this
FIRST_BUDGET = 130        # first speakable unit -> faster TTFA
MAX_CHUNK_CHARS = 420     # hard cap (ONNX graph limit is 510 phonemes)
PAUSE_MARKER = "__PAUSE__"

ABBREV = [
    (r"\be\.g\.", "for example"),
    (r"\bi\.e\.", "that is"),
    (r"\bDr\.", "Doctor"),
    (r"\bMr\.", "Mister"),
    (r"\bMrs\.", "Missus"),
    (r"\bMs\.", "Miss"),
    (r"\bSt\.", "Saint"),
    (r"\bvs\.", "versus"),
    (r"\betc\.", "etcetera"),
    (r"\bNo\.(?=\s*\d)", "number"),
]

def _normalize_currency(m: re.Match) -> str:
    """'$10,000.52' -> '10000 dollars and 52 cents' (espeak vocalizes plain
    integers correctly, but says '$5' as 'dollar five' — hence the rewrite)."""
    dollars = m.group(1).replace(",", "").lstrip("0") or "0"
    cents = m.group(2)
    if cents and int(cents):
        cents = str(int(cents))
        if dollars == "0":
            return f"{cents} cents"
        return f"{dollars} dollars and {cents} cents"
    if dollars == "0":
        return "zero dollars"
    return f"{dollars} dollars"


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Markdown links/images: keep the readable label
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_`#]+", "", text)
    # URLs would be spelled letter-by-letter; say "link" instead
    text = re.sub(r"https?://\S+", " link ", text)
    # TUI / box-drawing characters
    text = re.sub(r"[─-╿│┃┆┊]", " ", text)
    text = text.replace("•", ". ").replace("·", ". ")
    # Currency first (needs comma-aware parsing), then strip thousands
    # separators: espeak vocalizes plain integers ("10000" -> "ten thousand")
    # but "10,000" comes out as digits.
    text = re.sub(r"\$(\d[\d,]*)(?:\.(\d{2}))?\b", _normalize_currency, text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    # Acronyms are left alone: espeak-ng already says NASA as "nasa" and
    # FBI/CPU/USA as letter names; spacing them out breaks the letter "A".
    for pat, rep in ABBREV:
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    # Keep paragraph breaks; collapse other whitespace runs
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_ENUMERATOR = re.compile(r"^\d{1,2}[.)]$")


def split_chunks(text: str) -> list[str]:
    """Split into speakable units; PAUSE_MARKER between paragraphs."""
    text = clean_text(text)
    if not text:
        return []

    paragraphs = re.split(r"\n\s*\n", text)
    chunks: list[str] = []
    first_unit = True

    for pi, para in enumerate(paragraphs):
        para = para.strip()
        if not para:
            continue
        if pi > 0:
            chunks.append(PAUSE_MARKER)

        parts = re.split(r"(?<=[.!?])\s+|\n+", para)
        pending_enum = ""
        for part in parts:
            part = part.strip(" \t-–—")
            if not part:
                continue
            if _ENUMERATOR.match(part):
                # "1." alone: attach to its item instead of dropping it
                pending_enum = part.rstrip(".)") + ". "
                continue
            if pending_enum:
                part = pending_enum + part
                pending_enum = ""
            budget = FIRST_BUDGET if first_unit else IDEAL_BUDGET
            if len(part) <= budget:
                chunks.append(part)
                first_unit = False
                continue
            clauses = re.split(r"(?<=[,;:])\s+", part)
            buf = ""
            for clause in clauses:
                clause = clause.strip()
                if not clause:
                    continue
                if not buf:
                    buf = clause
                elif len(buf) + 1 + len(clause) <= budget:
                    buf = f"{buf} {clause}"
                else:
                    for piece in _hard_wrap(buf, budget if first_unit else MAX_CHUNK_CHARS):
                        chunks.append(piece)
                        first_unit = False
                    buf = clause
                    budget = IDEAL_BUDGET
            if buf:
                for piece in _hard_wrap(buf, budget if first_unit else MAX_CHUNK_CHARS):
                    chunks.append(piece)
                    first_unit = False
        if pending_enum:
            # Trailing enumerator with no item: speak it rather than vanish
            chunks.append(pending_enum.strip())

    return chunks


def _hard_wrap(s: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    if len(s) <= limit:
        return [s] if len(s) >= 2 else []
    out: list[str] = []
    cur = ""
    for token in re.split(r"(,\s+|\s+)", s):
        if len(cur) + len(token) > limit and cur.strip():
            out.append(cur.strip())
            cur = token.lstrip()
        else:
            cur += token
    if cur.strip():
        out.append(cur.strip())
    return out
