"""Split-integrity tests. Run with synthetic data so they need no downloads."""

import numpy as np
import pandas as pd
import pytest

from finsent.data import (
    DataConfig,
    build_phrasebank_splits,
    dedupe,
    fiqa_score_to_label,
    normalise,
    stratified_split,
)

CFG = DataConfig(seed=42)


def make_df(n: int, shares=(0.13, 0.60, 0.27), prefix="s", seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = rng.choice(["negative", "neutral", "positive"], size=n, p=shares)
    return pd.DataFrame({"text": [f"{prefix} sentence {i}" for i in range(n)], "label": labels})


@pytest.fixture
def phrasebank():
    pb_50 = make_df(2000)
    pb_all = pb_50.sample(900, random_state=1)  # allagree is a subset of 50agree
    return build_phrasebank_splits(pb_50, pb_all, CFG)


def keys(df, split):
    return set(df.loc[df["split"] == split, "text"].map(normalise))


@pytest.mark.parametrize("name", ["phrasebank_50agree", "phrasebank_allagree"])
def test_no_overlap_between_splits(phrasebank, name):
    df = phrasebank[name]
    tr, va, te = (keys(df, s) for s in ("train", "validation", "test"))
    assert not tr & va and not tr & te and not va & te


def test_no_leak_across_agreement_levels(phrasebank):
    """An allagree test sentence must never be in 50agree train (and vice versa)."""
    all_, fifty = phrasebank["phrasebank_allagree"], phrasebank["phrasebank_50agree"]
    for split in ("validation", "test"):
        assert not keys(all_, split) & keys(fifty, "train")
        assert not keys(fifty, split) & keys(all_, "train")


def test_split_sizes():
    df = stratified_split(make_df(2000), CFG)
    share = df["split"].value_counts(normalize=True)
    assert share["train"] == pytest.approx(0.70, abs=0.01)
    assert share["validation"] == pytest.approx(0.15, abs=0.01)
    assert share["test"] == pytest.approx(0.15, abs=0.01)


def test_class_balance_preserved():
    df = stratified_split(make_df(2000), CFG)
    overall = df["label"].value_counts(normalize=True)
    for split in ("train", "validation", "test"):
        part = df.loc[df["split"] == split, "label"].value_counts(normalize=True)
        assert (part - overall).abs().max() < 0.02, split


def test_splits_are_deterministic():
    a = stratified_split(make_df(500), CFG)
    b = stratified_split(make_df(500), CFG)
    pd.testing.assert_frame_equal(a, b)


def test_dedupe_drops_conflicting_duplicates():
    df = pd.DataFrame(
        {
            "text": ["Profit rose.", "profit  rose.", "Sales fell.", "SALES FELL."],
            "label": ["positive", "positive", "negative", "neutral"],
        }
    )
    out = dedupe(df)
    assert out["text"].map(normalise).tolist() == ["profit rose."]


@pytest.mark.parametrize(
    "score,label", [(0.5, "positive"), (-0.5, "negative"), (0.05, "neutral"), (-0.1, "neutral")]
)
def test_fiqa_threshold(score, label):
    assert fiqa_score_to_label(score, band=0.1) == label


def test_bad_fractions_rejected():
    with pytest.raises(ValueError):
        DataConfig(train_frac=0.8, val_frac=0.15, test_frac=0.15)
