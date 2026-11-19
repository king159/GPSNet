"""Download a pinned dataset snapshot and verify its file sizes and LFS hashes."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import disable_progress_bars


def get_json(url):
    with urlopen(Request(url, headers={"User-Agent": "GPSNet-data-preparation"}), timeout=60) as response:
        return json.load(response), response.headers.get("Link", "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="IcecreamArtist/st-data-distil")
    parser.add_argument("--revision", default="999c83feb172fbfcb12df1cb3fcb13f30f01a856")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    entries, pagination = get_json(
        f"https://huggingface.co/api/datasets/{args.repo}/tree/{quote(args.revision, safe='')}"
        "?recursive=true&limit=1000"
    )
    if pagination:
        raise RuntimeError("Unexpected paginated listing; retrieve all pages before downloading.")
    files = [entry for entry in entries if entry["type"] == "file"]
    total_size = sum(entry["size"] for entry in files)
    missing_size = sum(
        max(0, entry["size"] - ((args.output / entry["path"]).stat().st_size if (args.output / entry["path"]).is_file() else 0))
        for entry in files
    )
    if shutil.disk_usage(args.output).free < missing_size + 2 * 1024**3:
        raise RuntimeError("Insufficient disk space for the snapshot and a 2 GiB reserve.")
    manifest_path = args.output / "download_manifest.json"
    manifest = {"repo": args.repo, "revision": args.revision, "total_bytes": total_size, "files": files, "verified": []}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Snapshot: {args.repo}@{args.revision}; {len(files)} files; {total_size:,} bytes", flush=True)
    disable_progress_bars()

    def download(entry):
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe dataset path: {relative}")
        print(f"Downloading {relative} ({entry['size']:,} bytes)", flush=True)
        path = Path(hf_hub_download(
            repo_id=args.repo, repo_type="dataset", filename=entry["path"],
            revision=args.revision, local_dir=args.output, token=False,
        ))
        if path.stat().st_size != entry["size"]:
            raise RuntimeError(f"Size mismatch: {relative}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024**2), b""):
                digest.update(block)
        actual_hash = digest.hexdigest()
        expected_hash = entry.get("lfs", {}).get("oid")
        if expected_hash and actual_hash != expected_hash:
            raise RuntimeError(f"SHA-256 mismatch: {relative}")
        print(f"Verified {relative}", flush=True)
        return {"path": entry["path"], "bytes": entry["size"], "sha256": actual_hash}

    order = {"NIH3T3": 0, "U2OS": 1, "CosMx_Lung": 2}
    files.sort(key=lambda item: (order.get(item["path"].split("/")[0], -1), item["size"]))
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(download, entry) for entry in files]
        for future in as_completed(futures):
            manifest["verified"].append(future.result())
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["complete"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"All {len(files)} files downloaded and verified in {args.output}", flush=True)


if __name__ == "__main__":
    main()
