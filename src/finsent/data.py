"""Load Financial PhraseBank + FiQA headlines and build fixed, reproducible splits.

Every model in the project reads splits from ``data/splits/`` so they all see
exactly the same examples.

Design notes
------------
* PhraseBank's agreement configs are nested: every ``allagree`` sentence is also
  in ``50agree``. We split the 50agree superset ONCE and let the allagree subset
  inherit those assignments. Splitting each config separately would leak
  allagree test sentences into 50agree train.
* Sentences are deduplicated (after whitespace/case normalisation) before
  splitting, so the same sentence can't end up in both train and test.
* FiQA scores are continuous in [-1, 1]; they are mapped to 3 classes with a
  configurable neutral band. FiQA's own train/valid/test split is ignored and
  the pooled headlines are re-split 70/15/15 like PhraseBank.

Usage:
    python -m finsent.data --config configs/data.yaml
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
SPLITS = ("train", "validation", "test")


@dataclass
class DataConfig:
    seed: int = 42
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    fiqa_neutral_band: float = 0.1  # |score| <= band -> neutral
    fiqa_headlines_only: bool = True
    out_dir: str = "data/splits"

    def __post_init__(self) -> None:
        total = self.train_frac + self.val_frac + self.test_frac
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split fractions must sum to 1, got {total}")


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate sentences. If copies disagree on label, drop all of them."""
    df = df.assign(_key=df["text"].map(normalise))
    n_labels = df.groupby("_key")["label"].nunique()
    conflicting = n_labels[n_labels > 1].index
    df = df[~df["_key"].isin(conflicting)].drop_duplicates("_key")
    return df.drop(columns="_key").reset_index(drop=True)


def stratified_split(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Return df with a 'split' column, stratified on label."""
    train, rest = train_test_split(
        df, train_size=cfg.train_frac, stratify=df["label"], random_state=cfg.seed
    )
    val_share = cfg.val_frac / (cfg.val_frac + cfg.test_frac)
    val, test = train_test_split(
        rest, train_size=val_share, stratify=rest["label"], random_state=cfg.seed
    )
    return pd.concat(
        [train.assign(split="train"), val.assign(split="validation"), test.assign(split="test")]
    ).reset_index(drop=True)


# ---------------------------------------------------------------- loaders

def load_phrasebank(config_name: str) -> pd.DataFrame:
    from datasets import load_dataset  # imported lazily so tests don't need it

    ds = load_dataset("takala/financial_phrasebank", config_name, split="train")
    df = ds.to_pandas().rename(columns={"sentence": "text"})
    df["label"] = df["label"].map(lambda i: LABELS[i])  # HF ids: 0 neg, 1 neu, 2 pos
    return df[["text", "label"]]


def fiqa_score_to_label(score: float, band: float) -> str:
    if score > band:
        return "positive"
    if score < -band:
        return "negative"
    return "neutral"


def load_fiqa(cfg: DataConfig) -> pd.DataFrame:
    from datasets import load_dataset

    dsd = load_dataset("TheFinAI/fiqa-sentiment-classification")
    df = pd.concat([dsd[s].to_pandas() for s in dsd], ignore_index=True)
    if cfg.fiqa_headlines_only:
        df = df[df["type"] == "headline"]
    df = df.rename(columns={"sentence": "text"})
    df["label"] = df["score"].map(lambda s: fiqa_score_to_label(s, cfg.fiqa_neutral_band))
    return df[["text", "label"]]


# ---------------------------------------------------------------- build

def build_phrasebank_splits(
    pb_50: pd.DataFrame, pb_all: pd.DataFrame, cfg: DataConfig
) -> dict[str, pd.DataFrame]:
    """Split the 50agree superset once; allagree inherits assignments."""
    pb_50 = stratified_split(dedupe(pb_50), cfg)
    keys = pb_50.assign(_key=pb_50["text"].map(normalise)).set_index("_key")["split"]
    pb_all = dedupe(pb_all)
    pb_all = pb_all.assign(split=pb_all["text"].map(normalise).map(keys))
    missing = pb_all["split"].isna().sum()
    if missing:
        raise ValueError(f"{missing} allagree sentences not found in 50agree superset")
    return {"phrasebank_50agree": pb_50, "phrasebank_allagree": pb_all}


def save(datasets: dict[str, pd.DataFrame], cfg: DataConfig) -> None:
    out = Path(cfg.out_dir)
    summary = {}
    for name, df in datasets.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        df = df.assign(label_id=df["label"].map(LABEL2ID))
        summary[name] = {}
        for split in SPLITS:
            part = df[df["split"] == split].drop(columns="split")
            part.to_csv(out / name / f"{split}.csv", index=False)
            summary[name][split] = {
                "n": len(part),
                "class_share": part["label"].value_counts(normalize=True).round(3).to_dict(),
            }
    meta = {"seed": cfg.seed, "fiqa_neutral_band": cfg.fiqa_neutral_band, "summary": summary}
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(summary, indent=2))


def load_split(name: str, split: str, root: str = "data/splits") -> pd.DataFrame:
    """What every model script should call to get its data."""
    return pd.read_csv(Path(root) / name / f"{split}.csv")


def main() -> None:
    import yaml

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/data.yaml")
    cfg = DataConfig(**yaml.safe_load(Path(p.parse_args().config).read_text()))

    datasets = build_phrasebank_splits(
        load_phrasebank("sentences_50agree"), load_phrasebank("sentences_allagree"), cfg
    )
    datasets["fiqa_headlines"] = stratified_split(dedupe(load_fiqa(cfg)), cfg)
    save(datasets, cfg)


if __name__ == "__main__":
    main()
