from crag.logic import (
    classify_scores,
    decompose_to_sentences,
    filter_sentences_in_batches,
)


def test_classifies_high_confidence_and_keeps_threshold_boundaries():
    assert classify_scores([0.71, 0.2], 0.7, 0.3)[0] == "CORRECT"
    assert classify_scores([0.7], 0.7, 0.3)[0] == "AMBIGUOUS"
    assert classify_scores([0.3, 0.2], 0.7, 0.3)[0] == "AMBIGUOUS"
    assert classify_scores([0.29, 0.2], 0.7, 0.3)[0] == "INCORRECT"


def test_empty_scores_are_ambiguous():
    assert classify_scores([], 0.7, 0.3)[0] == "AMBIGUOUS"


def test_decomposes_normalized_text_and_omits_short_sentences():
    text = "Short.  A sentence long enough to remain.\nAnother long sentence remains!"

    assert decompose_to_sentences(text) == [
        "A sentence long enough to remain.",
        "Another long sentence remains!",
    ]


def test_filters_sentences_in_batches_and_preserves_input_order():
    batches: list[list[str]] = []

    def judge(sentences: list[str]) -> list[bool]:
        batches.append(sentences)
        return [sentence.startswith("keep") for sentence in sentences]

    sentences = [
        f"keep {index}" if index % 2 == 0 else f"drop {index}"
        for index in range(5)
    ]

    kept = filter_sentences_in_batches(sentences, judge, batch_size=2)

    assert kept == ["keep 0", "keep 2", "keep 4"]
    assert [len(batch) for batch in batches] == [2, 2, 1]


def test_sentence_filter_rejects_mismatched_decision_count():
    try:
        filter_sentences_in_batches(["first", "second"], lambda _: [True])
    except ValueError as error:
        assert "different number of decisions" in str(error)
    else:
        raise AssertionError("Mismatched sentence filter output must fail.")
