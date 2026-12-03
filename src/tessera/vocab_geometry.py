"""Vocabulary ownership shared by export pricing and the embedding loader."""


def vocab_parallel_rows(rows: int, tp_size: int, *, padding: int = 64) -> int:
    """Rows one rank holds of a vocab-parallel table: the runtime pads the
    vocabulary to a multiple of ``padding`` before cutting it ``tp_size`` ways."""
    rows, tp_size, padding = int(rows), int(tp_size), int(padding)
    if rows <= 0 or tp_size <= 0 or padding <= 0:
        raise ValueError("invalid vocab-parallel geometry")
    padded = -(-rows // padding) * padding
    return -(-padded // tp_size)


def require_untied_embedding(ties, target):
    if not ties or any(value is not False for value in ties):
        raise ValueError(f"{target}: independent gather requires tie_word_embeddings explicitly false")


def embedding_partition(rows, tp_size, rank):
    """Return the padded rank width and its half-open range of original rows."""
    padded = vocab_parallel_rows(rows, 1)
    if tp_size < 1 or padded % tp_size or not 0 <= rank < tp_size:
        raise ValueError(f"invalid rank {rank} or TP size {tp_size} for padded vocabulary {padded}")
    width = padded // tp_size
    return width, min(rank * width, rows), min((rank + 1) * width, rows)
