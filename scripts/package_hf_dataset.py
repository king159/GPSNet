"""Stage GPSBench cell tables and molecule data for a Hugging Face dataset repository."""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq

from src.data.gene2int import LUNG_GENE2INT, NIH3T3_GENE2INT, U2OS_GENE2INT


VOCABULARIES = {"NIH3T3": NIH3T3_GENE2INT, "U2OS": U2OS_GENE2INT, "Lung": LUNG_GENE2INT}
SPLITS = {"train": "train", "val": "validation", "test": "test"}
CELLS_PER_SHARD = 128
ROOT = Path(__file__).resolve().parents[1]
SOURCE_REPO = "IcecreamArtist/st-data-distil"


def read_split(source):
    key = source.name
    manifest = json.loads((source / "manifest.json").read_text())
    name, split = key.split("_")
    if (
        not manifest["complete"]
        or (manifest["dataset"], manifest["split"], manifest["k"]) != (name, split, 256)
        or manifest["format_version"] != (2 if name == "Lung" else 1)
        or manifest["vocabulary_size"] != len(VOCABULARIES[name])
    ):
        raise ValueError(f"Unexpected split metadata: {source}")
    cells_path = source / f"{key}_cells.parquet"
    table = pq.read_table(cells_path, columns=["cell_id", "fov", "molecule_count"])
    cell_ids = table["cell_id"].to_pylist()
    fovs = set(table["fov"].to_pylist())
    if (
        len(cell_ids) != len(set(cell_ids))
        or len(cell_ids) != manifest["cells"]
        or sum(table["molecule_count"].to_pylist()) != manifest["molecules"]
        or fovs != set(manifest["fovs"])
    ):
        raise ValueError(f"Split metadata disagrees with cell table: {source}")
    spots = []
    if name != "Lung":
        spots = sorted(source.glob(f"{key}_spots_*.parquet"))
        expected = {f"{key}_spots_{cell_id}.parquet" for cell_id in cell_ids}
        if {path.name for path in spots} != expected:
            raise ValueError(f"Spot file inventory mismatch: {source}")
    return manifest, cells_path, spots, set(cell_ids), fovs


def write_spot_archive(target, key, job):
    number, spots = job
    path = target / f"spots-{number:03d}.tar"
    with tarfile.open(path, mode="w", format=tarfile.USTAR_FORMAT, copybufsize=1024**2) as archive:
        for spot in spots:
            info = tarfile.TarInfo(Path(key, spot.name).as_posix())
            with spot.open("rb") as source:
                info.size = source.seek(0, 2)
                source.seek(0)
                archive.addfile(info, source)
    print(f"{key}: {path.name}, {len(spots):,} cell files", flush=True)


def write_spots(target, key, spots, workers):
    target.mkdir(parents=True)
    shards = (spots[start : start + CELLS_PER_SHARD] for start in range(0, len(spots), CELLS_PER_SHARD))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for _ in executor.map(partial(write_spot_archive, target, key), enumerate(shards, start=1)):
            pass


def copy_lung_fovs(source, target, split):
    staging = json.loads((source / "manifest.json").read_text())
    fovs = split["fovs"]
    if (
        not staging["complete"]
        or split["revision"] != staging["revision"]
        or not all(fov.isascii() and fov.isdecimal() for fov in fovs)
        or sum(staging["cells_by_fov"][fov] for fov in fovs) != split["cells"]
        or sum(staging["molecules_by_fov"][fov] for fov in fovs) != split["molecules"]
    ):
        raise ValueError(f"Lung staging metadata disagrees with {split['split']} split")
    target.mkdir(parents=True, exist_ok=True)
    for fov in fovs:
        name = f"fov_{fov}.parquet"
        path = source / name
        if pq.ParquetFile(path).metadata.num_rows != staging["molecules_by_fov"][fov]:
            raise ValueError(f"Lung staging molecule count mismatch: {path}")
        shutil.copyfile(path, target / name)
    print(f"Lung/{split['split']}: copied {len(fovs)} FOV files", flush=True)


def write_card(output, datasets, rows):
    metadata = [
        "---",
        "pretty_name: GPSBench",
        "license: other",
        "license_name: dataset-source-terms",
        "license_link: LICENSE",
        "language: [en]",
        "tags: [biology, spatial-transcriptomics, rna-localization, point-cloud]",
        "configs:",
    ]
    totals = ["| Dataset | Cells | RNA molecules | Genes |", "| --- | ---: | ---: | ---: |"]
    cell_count = molecule_count = 0
    for name in datasets:
        metadata.extend([f"- config_name: {name}", "  data_files:"])
        cells = molecules = 0
        for split, hub_split in SPLITS.items():
            key = f"{name}_{split}"
            row = rows[key]
            cells += row["cells"]
            molecules += row["molecules"]
            metadata.extend([f"  - split: {hub_split}", f"    path: data/{key}/{key}_cells.parquet"])
        totals.append(f"| {name} | {cells:,} | {molecules:,} | {len(VOCABULARIES[name]):,} |")
        cell_count += cells
        molecule_count += molecules
    metadata.append("---")
    documentation = (ROOT / "docs" / "gpsbench_dataset_card.md").read_text(encoding="utf-8")
    card = documentation.split("<!-- Detailed documentation for the GPSNet repository -->", 1)[0].rstrip() + "\n"
    dataset_noun = "dataset" if len(datasets) == 1 else "datasets"
    overview = [
        "## Dataset overview",
        "",
        f"This snapshot contains **{len(datasets)} {dataset_noun}, {cell_count:,} cells, and",
        f"{molecule_count:,} retained RNA molecules**.",
        "",
        *totals,
    ]
    card = card.replace("## Dataset overview", "\n".join(overview), 1)
    (output / "README.md").write_text("\n".join(metadata) + "\n\n" + card, encoding="utf-8")
    terms = ["GPSBench source terms", "", "Each subset retains its source terms."]
    if set(datasets) & {"NIH3T3", "U2OS"}:
        terms.extend(
            [
                "",
                "The NIH3T3 and U2OS subsets derive from Bento data under the MIT license.",
                "See Bento-data-MIT.txt and https://doi.org/10.6084/m9.figshare.15109236.v2.",
                "The original NIH3T3 data are from Eng et al. (https://doi.org/10.1038/s41586-019-1049-y).",
                "The U2OS data and Bento reference labels are from Mah et al. (https://doi.org/10.1186/s13059-024-03217-7).",
            ]
        )
    if "Lung" in datasets:
        terms.extend(
            [
                "",
                "The Lung subset is modified NanoString CosMx SMI Lung5 Rep1 data.",
                "It is subject to the original NanoString data agreement for non-commercial use.",
                "https://zenodo.org/records/15487520/files/NanoString_Data_License_Agreement.pdf",
                "The split files are organized by field of view. GPSBench filters unassigned",
                "transcripts and out-of-vocabulary probes, indexes the retained vocabulary,",
                "normalizes coordinates per cell, computes neighbors, and aggregates transcript",
                "compartment flags into cell–gene labels. Boundary metadata and original",
                "coordinate frames are retained.",
                "The original data are from NanoString (https://www.nanostring.com/) and He et al.",
                "https://brukerspatialbiology.com/resources/smi-ffpe-dataset-lung5-rep1-data/",
                "https://doi.org/10.1038/s41587-022-01483-z",
            ]
        )
    (output / "LICENSE").write_text("\n".join(terms) + "\n")


def write_checksums(output):
    files = sorted(path for path in output.rglob("*") if path.is_file())
    with (output / "checksums.sha256").open("w") as checksums:
        for path in files:
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
                    digest.update(chunk)
            checksums.write(f"{digest.hexdigest()}  {path.relative_to(output).as_posix()}\n")


def write_release_manifest(output, source_revision, rows):
    splits = {}
    for key, row in rows.items():
        splits[key] = {
            "cells": row["cells"],
            "molecules": row["molecules"],
            "cell_table": f"data/{key}/{key}_cells.parquet",
            "split_manifest": f"data/{key}/manifest.json",
            "vocabulary": f"vocabularies/{row['dataset']}.json",
            "spot_archives": [
                path.relative_to(output).as_posix() for path in sorted((output / "spots" / key).glob("*.tar"))
            ],
        }
        if row["dataset"] == "Lung":
            splits[key]["molecule_shards"] = [f"staging/Lung/fov_{fov}.parquet" for fov in row["fovs"]]
    release = {
        "format_version": 1,
        "source_repo": SOURCE_REPO,
        "source_revision": source_revision,
        "cells": sum(row["cells"] for row in rows.values()),
        "molecules": sum(row["molecules"] for row in rows.values()),
        "splits": splits,
    }
    (output / "manifest.json").write_text(json.dumps(release, indent=2) + "\n")


def stage(source, output, datasets, workers=4, lung_staging=Path("data/gpsnet_staging/Lung")):
    (output / "vocabularies").mkdir()
    rows, revisions = {}, set()
    for name in datasets:
        genes = sorted(VOCABULARIES[name], key=VOCABULARIES[name].__getitem__)
        (output / "vocabularies" / f"{name}.json").write_text(json.dumps(genes, indent=2) + "\n")
        seen_cells, seen_fovs = set(), set()
        for split in SPLITS:
            key = f"{name}_{split}"
            manifest, cells_path, spots, cell_ids, fovs = read_split(source / key)
            if cell_ids & seen_cells or fovs & seen_fovs:
                raise ValueError(f"Overlapping cell or FOV split: {key}")
            seen_cells.update(cell_ids)
            seen_fovs.update(fovs)
            revisions.add(manifest["revision"])
            rows[key] = manifest
            target = output / "data" / key
            target.mkdir(parents=True)
            shutil.copyfile(cells_path, target / cells_path.name)
            for field in ("reference_source", "molecule_source", "cell_file"):
                manifest[field] = Path(manifest[field]).name
            (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            if name == "Lung":
                copy_lung_fovs(lung_staging, output / "staging" / "Lung", manifest)
            else:
                write_spots(output / "spots" / key, key, spots, workers)
    if len(revisions) != 1:
        raise ValueError("All packaged splits must share a source revision")
    if set(datasets) & {"NIH3T3", "U2OS"}:
        shutil.copyfile(ROOT / "licenses" / "Bento-data-MIT.txt", output / "Bento-data-MIT.txt")
    write_card(output, datasets, rows)
    write_release_manifest(output, revisions.pop(), rows)
    write_checksums(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("kongzhuan"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=VOCABULARIES, default=list(VOCABULARIES))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lung-staging", type=Path, default=Path("data/gpsnet_staging/Lung"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.workers < 1:
        parser.error("workers must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    datasets = list(dict.fromkeys(args.datasets))
    with tempfile.TemporaryDirectory(prefix=".gpsbench-", dir=args.output.parent) as temporary:
        stage_root = Path(temporary) / "release"
        stage_root.mkdir()
        stage(args.input, stage_root, datasets, args.workers, args.lung_staging)
        stage_root.rename(args.output)
    print(f"Staged Hugging Face dataset at {args.output}", flush=True)


if __name__ == "__main__":
    main()
