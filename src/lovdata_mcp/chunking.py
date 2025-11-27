from __future__ import annotations

from typing import Callable, Iterable, Iterator


def _get_tokenizer() -> tuple[list[int], Callable[[Iterable[int | str]], str], bool]:
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return [], enc.decode, True
    except Exception:
        return [], lambda toks: " ".join(str(t) for t in toks), False


def chunk_text(text: str, chunk_tokens: int = 300, chunk_overlap: int = 60) -> Iterator[str]:
    _, decode, has_tiktoken = _get_tokenizer()

    if has_tiktoken:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(text)
        step = max(1, chunk_tokens - chunk_overlap)
        for start in range(0, len(tokens), step):
            yield decode(tokens[start : start + chunk_tokens])
    else:
        words = text.split()
        step = max(1, chunk_tokens - chunk_overlap)
        for start in range(0, len(words), step):
            yield decode(words[start : start + chunk_tokens])
