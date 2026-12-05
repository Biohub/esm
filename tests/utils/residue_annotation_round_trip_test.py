"""Residue annotations -> tokens -> residue annotations must return the annotations."""

import pytest

from esm.tokenization import get_esm3_model_tokenizers
from esm.utils.function.encode_decode import (
    decode_residue_annotation_tokens,
    encode_function_annotations,
)
from esm.utils.types import FunctionAnnotation


@pytest.fixture(scope="module")
def tokenizers():
    return get_esm3_model_tokenizers()


def _round_trip(sequence, annotations, tokenizers):
    _, residue_tokens = encode_function_annotations(
        sequence,
        annotations,
        tokenizers.function,
        tokenizers.residue_annotations,
        add_special_tokens=True,
    )
    decoded = decode_residue_annotation_tokens(
        residue_tokens,
        tokenizers.residue_annotations,
        annotation_min_length=None,
        annotation_gap_merge_max=None,
    )
    return sorted((a.label, a.start, a.end) for a in decoded)


@pytest.mark.parametrize(
    "label",
    # Cleaned labels, as the decoder returns them; the second has no raw description
    # that is equal to it.
    ["zinc binding site", "atp binding site"],
)
def test_residue_annotation_round_trip(tokenizers, label):
    sequence = "A" * 40
    annotations = [FunctionAnnotation(label=label, start=5, end=12)]

    assert _round_trip(sequence, annotations, tokenizers) == [(label, 5, 12)]


def test_every_residue_annotation_label_round_trips(tokenizers):
    sequence = "A" * 20
    failed = [
        label
        for label in tokenizers.residue_annotations._labels
        if _round_trip(sequence, [FunctionAnnotation(label, 3, 10)], tokenizers)
        != [(label, 3, 10)]
    ]

    assert failed == []
