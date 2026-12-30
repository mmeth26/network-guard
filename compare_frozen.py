import argparse
import json
from pathlib import Path

import numpy as np

import network_guard_v3 as training
from detection import (
    load_model_bundle,
    prepare_measurements,
    score_measurements,
)
from evaluate_saved import metrics


def load_recorded_run(folder, data_folder):
    manifest = json.loads(
        (folder / "run_manifest.json").read_text()
    )

    model_path = folder / "models.joblib"

    if training.file_sha256(model_path) != manifest["model_sha256"]:
        raise ValueError(f"Model hash mismatch: {folder}")

    sources = [(
        manifest["inputs"]["normal"],
        manifest["sampling_seeds"]["normal"],
    )]

    development = manifest["inputs"]["development"]

    if isinstance(development, dict):
        sources.append((
            development,
            manifest["sampling_seeds"]["development"],
        ))
    else:
        sources.extend(
            (source, source["sampling_seed"])
            for source in development
        )

    previous_identities = set()
    input_hashes = set()

    for source, seed in sources:
        path = data_folder / source["filename"]
        checksum = training.file_sha256(path)

        if checksum != source["sha256"]:
            raise ValueError(f"Input hash mismatch: {path.name}")

        input_hashes.add(checksum)

        sample = training.load(
            path,
            manifest["max_rows_per_file"],
            seed,
        )

        previous_identities.update(training.identities(sample))

    return (
        load_model_bundle(model_path),
        previous_identities,
        input_hashes,
        manifest["model_sha256"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-folder", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.out.exists():
        parser.error("Choose a fresh output folder.")

    folders = {
        "tuesday_baseline": Path("baseline_recorded_run1"),
        "multiday": Path("multiday_development_run1"),
    }

    runs = {}
    all_previous = set()
    previous_hashes = set()

    for name, folder in folders.items():
        bundle, identities, hashes, model_hash = load_recorded_run(
            folder,
            args.data_folder,
        )

        runs[name] = (bundle, model_hash)
        all_previous.update(identities)
        previous_hashes.update(hashes)

    test_hash = training.file_sha256(args.test_csv)

    if test_hash in previous_hashes:
        raise ValueError("Evaluation file was used in development.")

    test = training.load(args.test_csv, 50000, 45)
    overlap = training.identities(test).isin(all_previous).to_numpy()
    truth = training.labels(test)

    report = {
        "evaluation": "Frozen cross-capture comparison; no retraining.",
        "test_filename": args.test_csv.name,
        "test_sha256": test_hash,
        "sampling_seed": 45,
        "sampled_rows": len(test),
        "previous_feature_overlap_rows": int(overlap.sum()),
        "models": {},
    }

    scored = test.copy()
    scored["previous_feature_overlap"] = overlap

    for name, (bundle, model_hash) in runs.items():
        measurements, missing_cells = prepare_measurements(
            test,
            bundle["features"],
        )

        scores = score_measurements(measurements, bundle)

        result = {
            "model_sha256": model_hash,
            "thresholds": bundle["thresholds"],
            "missing_measurement_cells": missing_cells,
            "cohorts": {},
        }

        for cohort, mask in {
            "all_sampled": np.ones(len(test), dtype=bool),
            "no_previous_feature_overlap": ~overlap,
        }.items():
            result["cohorts"][cohort] = {}

            for detector, values in scores.items():
                predicted = values > bundle["thresholds"][detector]

                if mask.any():
                    result["cohorts"][cohort][detector] = metrics(
                        truth[mask],
                        predicted[mask],
                        values[mask],
                    )

        for detector, values in scores.items():
            scored[f"{name}_{detector}_score"] = values
            scored[f"{name}_{detector}_alert"] = (
                values > bundle["thresholds"][detector]
            )

        report["models"][name] = result

    args.out.mkdir(parents=True)
    scored.to_csv(args.out / "scored_comparison.csv", index=False)

    (args.out / "comparison.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("Comparison saved to:", args.out.resolve())


if __name__ == "__main__":
    main()