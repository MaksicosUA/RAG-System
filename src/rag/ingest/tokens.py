"""Token counting with the embedding model's tokenizer (TS§3.3, A§4.2): `tokenizers`, no torch.

Only `tokenizer.json` is used; `make tools` downloads it into the Hugging Face cache in
`data/models/`. At run time it is read from that cache only, never downloaded.
"""

from pathlib import Path

from tokenizers import Tokenizer

from rag.core.errors import ConfigError

TOKENIZER_FILE = "tokenizer.json"


def tokenizer_dir(data_dir: Path) -> Path:
    """The Hugging Face cache for models and tokenizers: `data/models/`."""
    return data_dir / "models"


def fetch_tokenizer(model: str, models_dir: Path) -> Path:
    """Download the tokenizer of `model` (not its weights) into `models_dir`."""
    return _download(model, models_dir, local_files_only=False)


def _download(model: str, models_dir: Path, *, local_files_only: bool) -> Path:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        model, TOKENIZER_FILE, cache_dir=models_dir, local_files_only=local_files_only
    )
    if not isinstance(path, str):  # only a dry run returns file info instead of a path
        raise TypeError(f"unexpected hf_hub_download result: {path!r}")
    return Path(path)


class HfTokenCounter:
    """`TokenCounter` over a Hugging Face tokenizer; special tokens are not counted."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self._tokenizer = tokenizer

    @classmethod
    def from_cache(cls, model: str, models_dir: Path) -> "HfTokenCounter":
        try:
            path = _download(model, models_dir, local_files_only=True)
        except OSError as exc:  # LocalEntryNotFoundError is a FileNotFoundError
            raise ConfigError(
                f"tokenizer of {model} is not in {models_dir}; run `make tools`"
            ) from exc
        return cls(Tokenizer.from_file(str(path)))

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        offsets = self._tokenizer.encode(text, add_special_tokens=False).offsets
        if len(offsets) < max_tokens:
            return text  # shorter: the whole text; exactly max_tokens is cut after the last one
        keep = max_tokens
        while keep > 0:
            # Tokenizing a prefix may merge differently at the cut: check, keep fewer if needed.
            prefix = text[: offsets[keep - 1][1]].rstrip()
            if self.count(prefix) <= max_tokens:
                return prefix
            keep -= 1
        return ""
