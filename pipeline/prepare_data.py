#!/usr/bin/env python3
"""
Builds a manifest CSV linking extracted feature files to their
sentence annotations. Needed before training.

Output CSV columns: name, feature_path, translation
"""

import os
import glob
import argparse
import pandas as pd


def build_manifest(corpus_csv, features_dir, output_path):
    # corpus file uses pipe separator
    corpus = pd.read_csv(corpus_csv, sep="|", dtype=str)
    entries = []

    for _, row in corpus.iterrows():
        name = row["name"]
        npy_path = os.path.join(features_dir, f"{name}.npy")

        # check if feature file exists, try recursive search if not
        if not os.path.exists(npy_path):
            found = glob.glob(
                os.path.join(features_dir, "**", f"{name}.npy"),
                recursive=True,
            )
            if found:
                npy_path = found[0]
            else:
                print(f"[missing] {name} — expected at {npy_path}")
                continue

        # grab translation, fall back to orth column
        text = row.get("translation", "")
        if not text or str(text).strip() == "":
            text = row.get("orth", "")

        entries.append({
            "name": name,
            "feature_path": npy_path,
            "translation": text,
        })

    result = pd.DataFrame(entries)
    result.to_csv(output_path, index=False)
    print(f"Saved {len(result)} entries -> {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build data manifest")
    parser.add_argument("--corpus", required=True, help="annotation CSV")
    parser.add_argument("--features", required=True, help="features directory")
    parser.add_argument("--output", required=True, help="output CSV path")
    args = parser.parse_args()
    build_manifest(args.corpus, args.features, args.output)
