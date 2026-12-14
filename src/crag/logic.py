import re
from collections.abc import Callable, Sequence


def classify_scores(
    scores: Sequence[float],
    upper_threshold: float,
    lower_threshold: float,
) -> tuple[str, str]:
    if any(score > upper_threshold for score in scores):
        return (
            "CORRECT",
            f"At least one retrieved chunk scored > {upper_threshold}.",
        )

    if scores and all(score < lower_threshold for score in scores):
        return "INCORRECT", f"All retrieved chunks scored < {lower_threshold}."

    return (
        "AMBIGUOUS",
        f"No chunk scored > {upper_threshold}, but not all were < "
        f"{lower_threshold}.",
    )


def decompose_to_sentences(text: str) -> list[str]:
    normalized_text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", normalized_text)
    return [sentence.strip() for sentence in sentences if len(sentence.strip()) > 20]


def filter_sentences_in_batches(
    sentences: Sequence[str],
    judge: Callable[[list[str]], Sequence[bool]],
    batch_size: int = 20,
) -> list[str]:
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")

    kept_sentences: list[str] = []
    for start in range(0, len(sentences), batch_size):
        batch = list(sentences[start : start + batch_size])
        keep_flags = judge(batch)
        if len(keep_flags) != len(batch):
            raise ValueError(
                "Sentence filter returned a different number of decisions "
                "than sentences."
            )
        kept_sentences.extend(
            sentence
            for sentence, keep in zip(batch, keep_flags, strict=True)
            if keep
        )
    return kept_sentences
