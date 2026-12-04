"""Stage 01: download BdSLW60 video clips (v2, 30 FPS) from Kaggle and extract them.

original_dataset/   : the Kaggle archive exactly as downloaded + word list PDF + metadata (never modified)
extracted_dataset/  : unzipped clips (treated as read-only by every later stage)

Requires a Kaggle API token in %USERPROFILE%\\.kaggle\\kaggle.json. Re-running skips finished work.
"""
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

from common import atomic_write_json, load_config, log, path, sha256_file

cfg = load_config()
ref = cfg["dataset"]["kaggle_ref"]
version = int(cfg["dataset"].get("kaggle_version", 2))
orig = path(cfg, "dataset", "original_dir")
ext = path(cfg, "dataset", "extracted_dir")
orig.mkdir(parents=True, exist_ok=True)
ext.mkdir(parents=True, exist_ok=True)

slug = ref.split("/")[1]
zip_path = orig / f"{slug}_v{version}.zip"
meta_path = orig / "download_metadata.json"
done_marker = ext / ".extraction_complete.json"


def http_download(url, dest):
    """Anonymous download of a public Kaggle file (follows the signed-URL redirect), atomic."""
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "bsl-preprocessing/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)


def have_token():
    import os
    return (Path.home() / ".kaggle" / "kaggle.json").exists() or bool(os.environ.get("KAGGLE_USERNAME"))


def kaggle_api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except Exception as e:  # noqa: BLE001
        sys.exit(f"kaggle package not importable: {e!r}")
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as e:  # noqa: BLE001
        sys.exit("Kaggle authentication failed. Put kaggle.json in %USERPROFILE%\\.kaggle\\ . " + repr(e))
    return api


# ---- public metadata (no auth needed) ----
def public_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


if not meta_path.exists():
    view = public_json(f"https://www.kaggle.com/api/v1/datasets/view/{ref}")
    parent = public_json(f"https://www.kaggle.com/api/v1/datasets/view/{cfg['dataset']['kaggle_parent_ref']}")
    atomic_write_json(meta_path, {"dataset": ref, "requested_version": version, "view": view,
                                  "parent_dataset": cfg["dataset"]["kaggle_parent_ref"], "parent_view": parent})
    log(cfg, "01", f"saved metadata: license={view.get('licenseName')} totalBytes={view.get('totalBytes')}")

# ---- archive ----
if zip_path.exists() and zipfile.is_zipfile(zip_path):
    log(cfg, "01", f"archive present: {zip_path.name} ({zip_path.stat().st_size/2**20:.1f} MB)")
else:
    log(cfg, "01", f"downloading {ref} version {version} ...")
    if have_token():
        api = kaggle_api()
        tmp_dir = orig / "_download_tmp"
        tmp_dir.mkdir(exist_ok=True)
        api.dataset_download_files(f"{ref}/versions/{version}", path=str(tmp_dir), unzip=False, quiet=False, force=True)
        zips = list(tmp_dir.glob("*.zip"))
        if len(zips) != 1:
            sys.exit(f"expected one zip in {tmp_dir}, found {zips}")
        zips[0].replace(zip_path)
        tmp_dir.rmdir()
    else:
        http_download(f"https://www.kaggle.com/api/v1/datasets/download/{ref}?datasetVersionNumber={version}", zip_path)
    if not zipfile.is_zipfile(zip_path):
        sys.exit(f"{zip_path} is not a valid zip")
    log(cfg, "01", f"downloaded {zip_path.name} ({zip_path.stat().st_size/2**20:.1f} MB)")

# word list PDF from the parent dataset
pdf_path = orig / "BdSLW60.pdf"
if not pdf_path.exists():
    parent = cfg["dataset"]["kaggle_parent_ref"]
    dl = orig / "BdSLW60.pdf.download"
    if have_token():
        kaggle_api().dataset_download_file(parent, "BdSLW60.pdf", path=str(orig), force=True, quiet=True)
        for cand in orig.glob("BdSLW60.pdf*.zip"):
            cand.replace(dl)
    else:
        http_download(f"https://www.kaggle.com/api/v1/datasets/download/{parent}/BdSLW60.pdf", dl)
    if dl.exists():
        if zipfile.is_zipfile(dl):
            with zipfile.ZipFile(dl) as z:
                z.extract("BdSLW60.pdf", orig)
            dl.unlink()
        else:
            dl.replace(pdf_path)
    log(cfg, "01", f"word list present: {pdf_path.exists()}")

# ---- checksums of the original archive ----
sums = orig / "SHA256SUMS.txt"
if not sums.exists():
    lines = [f"{sha256_file(p)}  {p.name}" for p in sorted(orig.iterdir()) if p.is_file() and p.name != sums.name]
    sums.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(cfg, "01", "wrote SHA256SUMS.txt")

# ---- extraction ----
if done_marker.exists():
    log(cfg, "01", "extraction already complete; skipping")
else:
    with zipfile.ZipFile(zip_path) as z:
        bad = z.testzip()
        if bad:
            sys.exit(f"CRC error in archive member {bad}")
        members = [m for m in z.infolist() if not m.is_dir()]
        log(cfg, "01", f"archive CRC OK; extracting {len(members)} files ...")
        z.extractall(ext)
    atomic_write_json(done_marker, {"archive": zip_path.name, "files": len(members),
                                    "uncompressed_bytes": sum(m.file_size for m in members)})
    log(cfg, "01", f"extracted {len(members)} files to {ext}")
