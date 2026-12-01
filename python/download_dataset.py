"""Download a balanced subset of the AIRTLab Violence Detection video dataset into python/dataset/.

Source dataset:
  https://github.com/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos

Creates:
  python/dataset/normal/*.mp4
  python/dataset/suspicious/*.mp4
"""
import argparse
import json
from pathlib import Path
import urllib.request

import cv2

import config

API_ROOT = "https://api.github.com/repos/airtlab/A-Dataset-for-Automatic-Violence-Detection-in-Videos/contents"
HEADERS = {"User-Agent": "SentinelCCTV-Dataset-Downloader"}


def _get_json(url):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _collect_mp4_entries(path_prefix, limit):
    entries = []
    items = _get_json(f"{API_ROOT}/{path_prefix}")
    for item in items:
        if len(entries) >= limit:
            break
        if item["type"] == "file" and item["name"].lower().endswith(".mp4"):
            entries.append(item)
        elif item["type"] == "dir":
            sub = _get_json(item["url"])
            for sub_item in sub:
                if sub_item["type"] == "file" and sub_item["name"].lower().endswith(".mp4"):
                    entries.append(sub_item)
                    if len(entries) >= limit:
                        break
    return entries[:limit]


def _download_file(url, dest: Path):
    if dest.exists() and dest.stat().st_size > 20_000:
        return True
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = resp.read()
    if len(data) < 5_000:
        return False
    dest.write_bytes(data)
    cap = cv2.VideoCapture(str(dest))
    ok = cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= config.SEQUENCE_LENGTH
    cap.release()
    if not ok:
        dest.unlink(missing_ok=True)
        return False
    return True


def download_airtlab_subset(per_class=15):
    dataset_dir = config.BASE_DIR / "dataset"
    normal_dir = dataset_dir / "normal"
    suspicious_dir = dataset_dir / "suspicious"
    normal_dir.mkdir(parents=True, exist_ok=True)
    suspicious_dir.mkdir(parents=True, exist_ok=True)

    root_items = _get_json(API_ROOT)
    dir_names = {item["name"].lower(): item["name"] for item in root_items if item["type"] == "dir"}

    # Check common folder layout (violence-detection-dataset/ or non-violent/ & violent/)
    non_violent_path = None
    violent_path = None
    for k, orig in dir_names.items():
        if "non" in k and "viol" in k:
            non_violent_path = orig
        elif "viol" in k:
            violent_path = orig

    if not non_violent_path or not violent_path:
        # Check one level deeper (e.g. "data/" or "dataset/")
        for k, orig in dir_names.items():
            sub_items = _get_json(f"{API_ROOT}/{orig}")
            for s in sub_items:
                if s["type"] == "dir":
                    sl = s["name"].lower()
                    if "non" in sl and "viol" in sl:
                        non_violent_path = f"{orig}/{s['name']}"
                    elif "viol" in sl:
                        violent_path = f"{orig}/{s['name']}"

    if not non_violent_path or not violent_path:
        raise RuntimeError(f"Could not locate violent/non-violent directories in AIRTLab repo. Found: {list(dir_names.values())}")

    print(f"Found dataset folders: normal='{non_violent_path}', suspicious='{violent_path}'")

    mapping = [
        ("normal", non_violent_path, normal_dir),
        ("suspicious", violent_path, suspicious_dir),
    ]

    for label, api_path, out_dir in mapping:
        entries = _collect_mp4_entries(api_path, per_class)
        saved = 0
        for item in entries:
            out_file = out_dir / item["name"]
            dl_url = item.get("download_url")
            if not dl_url:
                continue
            try:
                if _download_file(dl_url, out_file):
                    saved += 1
                    print(f"  [{label}] {saved}/{len(entries)}: {item['name']} ({out_file.stat().st_size // 1024} KB)")
            except Exception as exc:
                print(f"  [warn] skipped {item['name']}: {exc}")
        print(f"Total valid '{label}' videos ready: {saved}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=15, help="Number of MP4 videos per class to fetch")
    args = parser.parse_args()
    download_airtlab_subset(per_class=args.per_class)
