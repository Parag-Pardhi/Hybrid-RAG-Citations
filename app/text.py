"""Tokenisation and chunking shared by every retriever."""
import re

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by for from how in is it of on or that the this to was what when which with do does did i my me you your can".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case alphanumeric tokens; dotted names such as shutil.copytree split into shutil, copytree."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [" ".join(p.split()) for p in parts if p.strip()]  # whitespace normalised


def chunk(text: str, size: int = 3, overlap: int = 1) -> list[str]:
    """Sentence windows of `size` with `overlap` sentences shared between neighbours."""
    s = sentences(text)
    if len(s) <= size:
        return [" ".join(s)] if s else []
    step = max(1, size - overlap)
    out = []
    for i in range(0, len(s), step):
        out.append(" ".join(s[i : i + size]))
        if i + size >= len(s):
            break
    return out
