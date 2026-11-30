"""Vocabulary and custom BPE tokenizer using vocab.json and merges.txt."""

from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _byte_to_char() -> dict[int, str]:
    """Build GPT-2's byte -> printable-unicode mapping.

    Returns:
        A dict from each byte value (0-255) to the single character
        used to represent it in ``vocab.json``.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    byte_to_uni = {b: chr(b) for b in printable}
    next_code = 0
    for b in range(256):
        if b not in byte_to_uni:
            byte_to_uni[b] = chr(256 + next_code)
            next_code += 1
    return byte_to_uni


class Vocabulary:
    """Two-way mapping between token IDs and their real text."""

    def __init__(
        self,
        vocab_path: str | Path,
        merges_path: str | Path | None = None,
    ) -> None:
        """Load the vocabulary file and optional merges file.

        Args:
            vocab_path: Path to the model's ``vocab.json``.
            merges_path: Optional path to ``merges.txt`` for BPE encode.

        Raises:
            OSError: If the file cannot be read.
            ValueError: If the file is not a valid token->id mapping.
        """
        with Path(vocab_path).open("r", encoding="utf-8") as handle:
            raw: dict[str, int] = json.load(handle)
        if not isinstance(raw, dict):
            raise ValueError("vocab.json must be a token->id object.")

        byte_to_uni = _byte_to_char()
        self._byte_to_uni = byte_to_uni
        self._char_to_byte = {c: b for b, c in byte_to_uni.items()}

        self._encoded_to_id: dict[str, int] = dict(raw)
        self._id_to_encoded: dict[int, str] = {
            tid: tok for tok, tid in raw.items()
        }
        self._bpe_ranks: dict[tuple[str, str], int] = {}
        if merges_path is not None and Path(merges_path).exists():
            self._load_merges(Path(merges_path))

    def _load_merges(self, path: Path) -> None:
        """Load BPE merge rules from merges.txt."""
        with path.open("r", encoding="utf-8") as handle:
            lines = [
                line.strip()
                for line in handle
                if line.strip() and not line.startswith("#")
            ]
        for rank, line in enumerate(lines):
            parts = line.split()
            if len(parts) == 2:
                self._bpe_ranks[(parts[0], parts[1])] = rank

    def token_text(self, token_id: int) -> str:
        """Return the real text a token contributes.

        Args:
            token_id: The token's integer ID.

        Returns:
            The decoded string (e.g. id 279 -> " the").

        Raises:
            KeyError: If the token ID is not in the vocabulary.
        """
        encoded = self._id_to_encoded[token_id]
        data = bytes(
            self._char_to_byte[ch]
            for ch in encoded
            if ch in self._char_to_byte
        )
        return data.decode("utf-8", errors="replace")

    def _bpe(self, token: str) -> list[str]:
        """Apply byte-pair encoding merges to a single byte-encoded chunk."""
        word = list(token)
        if len(word) <= 1 or not self._bpe_ranks:
            return word
        while len(word) > 1:
            pairs = [
                (self._bpe_ranks.get((word[i], word[i + 1]), 10**9), i)
                for i in range(len(word) - 1)
            ]
            best_rank, best_idx = min(pairs)
            if best_rank >= 10**9:
                break
            first, second = word[best_idx], word[best_idx + 1]
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if (
                    i < len(word) - 1
                    and word[i] == first
                    and word[i + 1] == second
                ):
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        return word

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs using vocab.json and BPE merges.

        Args:
            text: Plain UTF-8 string to tokenize.

        Returns:
            List of integer token IDs.
        """
        if not text:
            return []
        raw_bytes = text.encode("utf-8")
        mapped = "".join(self._byte_to_uni[b] for b in raw_bytes)
        if self._bpe_ranks:
            pieces = self._bpe(mapped)
        else:
            pieces = self._greedy_pieces(mapped)
        ids: list[int] = []
        for piece in pieces:
            if piece in self._encoded_to_id:
                ids.append(self._encoded_to_id[piece])
            else:
                for ch in piece:
                    if ch in self._encoded_to_id:
                        ids.append(self._encoded_to_id[ch])
        return ids

    def _greedy_pieces(self, mapped: str) -> list[str]:
        """Greedy longest-match tokenization fallback."""
        pieces: list[str] = []
        i = 0
        n = len(mapped)
        while i < n:
            best_end = i + 1
            for end in range(min(n, i + 32), i, -1):
                if mapped[i:end] in self._encoded_to_id:
                    best_end = end
                    break
            pieces.append(mapped[i:best_end])
            i = best_end
        return pieces

    def decode(self, token_ids: list[int]) -> str:
        """Decode a list of token IDs back into a UTF-8 string.

        Args:
            token_ids: Sequence of integer token IDs.

        Returns:
            Reconstructed string.
        """
        all_bytes = bytearray()
        for tid in token_ids:
            encoded = self._id_to_encoded.get(tid, "")
            for ch in encoded:
                if ch in self._char_to_byte:
                    all_bytes.append(self._char_to_byte[ch])
        return all_bytes.decode("utf-8", errors="replace")

    def __len__(self) -> int:
        """Return the number of tokens in the vocabulary."""
        return len(self._id_to_encoded)
