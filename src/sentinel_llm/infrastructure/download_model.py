"""Explicit, reproducible provisioning. The gateway itself never downloads weights."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import httpx

from sentinel_llm.infrastructure.settings import Settings

_BASE = (
    "https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q/resolve/"
    "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
)
FILES = {
    "model_optimized.onnx": "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "config.json": "13582bcf2effc85b7bf3d3f5532e686bc1c9ce86bb009d10f0ec33cbe92299dd",
    "special_tokens_map.json": "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
    "tokenizer_config.json": "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}


def verified(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() == expected


def provision(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for name, expected in FILES.items():
            target = directory / name
            if verified(target, expected):
                continue
            with NamedTemporaryFile(dir=directory, delete=False) as file:
                staging = Path(file.name)
            try:
                with client.stream("GET", f"{_BASE}/{name}") as response, staging.open("wb") as out:
                    response.raise_for_status()
                    for block in response.iter_bytes(1024 * 1024):
                        out.write(block)
                if not verified(staging, expected):
                    raise ValueError(f"Invalid checksum for {name}")
                staging.chmod(0o644)
                staging.replace(target)
            finally:
                staging.unlink(missing_ok=True)


if __name__ == "__main__":
    destination = Settings().embedding_dir
    provision(destination)
    print(f"Verified {len(FILES)} FastEmbed files in {destination}")
