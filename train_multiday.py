import argparse
import json
from pathlib import Path

import pandas as pd

import network_guard_v3 as training


def load_development_files(paths, max_rows):
    frames = []
    sources = []

    for index, path in enumerate(paths):
        seed = 43 + index
        frame = training.load(path, max_rows, seed)

        sources.append({
            "filename": path.name,
            "sha256": training.file_sha256(path),
            "sampling_seed": seed,
            "sampled_rows": len(frame),
        })

        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)

    # Recalculate ambiguity across all development files.
    identities = training.identities(combined)

    label_counts = (
        combined.assign(_identity=identities)
        .groupby("_identity")["Label"]
        .nunique()
    )

    ambiguous_ids = label_counts[label_counts > 1].index
    combined["_ambiguous"] = identities.isin(ambiguous_ids).to_numpy()

    combined.attrs["cleaning"] = {
        "sources": sources,
        "sampled_rows": len(combined),
        "ambiguous_groups_retained": len(ambiguous_ids),
        "ambiguous_rows_retained": int(combined["_ambiguous"].sum()),
        "rows_removed": 0,
    }

    return combined, sources


def main():
    parser = argparse.ArgumentParser(
        description="Train using multiple development captures."
    )

    parser.add_argument("--normal-csv", type=Path, required=True)
    parser.add_argument(
        "--development-csv",
        type=Path,
        nargs="+",
        required=True,
    )
    parser.add_argument("--max-rows", type=int, default=50000)
    parser.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()

    paths = [args.normal_csv] + args.development_csv

    if len({path.resolve() for path in paths}) != len(paths):
        parser.error("Each input must be a different file.")

    if args.max_rows < 1000:
        parser.error("--max-rows must be at least 1000.")

    if args.out.exists():
        parser.error("Choose a fresh output folder.")

    manifest = training.create_run_manifest(
        args.normal_csv,
        args.development_csv[0],
        args.max_rows,
    )

    normal = training.load(args.normal_csv, args.max_rows, 42)

    development, sources = load_development_files(
        args.development_csv,
        args.max_rows,
    )

    manifest["inputs"]["development"] = sources
    manifest["sampling_seeds"]["development"] = [
        source["sampling_seed"] for source in sources
    ]
    manifest["code_sha256"]["train_multiday.py"] = (
        training.file_sha256(__file__)
    )

    training.evaluate(normal, development, args.out)

    manifest["model_sha256"] = training.file_sha256(
        args.out / "models.joblib"
    )

    (args.out / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("Finished:", args.out.resolve())


if __name__ == "__main__":
    main()