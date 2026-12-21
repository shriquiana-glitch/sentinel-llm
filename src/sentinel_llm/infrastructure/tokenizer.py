"""Local token estimates when there is no authoritative provider usage."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import tiktoken

from sentinel_llm.infrastructure.download_model import verified

_CHECKSUMS = {
    "cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
    "o200k_base": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
}
_DIRECTORY = Path(os.environ.setdefault("TIKTOKEN_CACHE_DIR", ".models/tiktoken"))


@lru_cache(maxsize=2)
def offline_encoding(name: str) -> tiktoken.Encoding | None:
    # Match tiktoken's cache layout. Only the explicit installer may fetch a vocabulary.
    url = f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken"
    filename = hashlib.sha1(url.encode(), usedforsecurity=False).hexdigest()
    if not verified(_DIRECTORY / filename, _CHECKSUMS[name]):
        return None
    return tiktoken.get_encoding(name)


if __name__ == "__main__":
    for encoding in _CHECKSUMS:
        tiktoken.get_encoding(encoding)
        if offline_encoding(encoding) is None:
            raise ValueError("Missing or invalid tokenizer vocabulary")
        print("Verified", encoding)
