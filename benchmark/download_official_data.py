from __future__ import annotations

import argparse
import os
import re
import shutil
import time
from pathlib import Path
from typing import Dict, List, Optional

import config

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_INVALID_WIN_CHARS = re.compile(r'[<>:"/\\|?*]+')


def _safe_filename(name: str) -> str:
    return _INVALID_WIN_CHARS.sub("_", name).strip()


def _hf_download_with_retry(
    repo_id: str,
    remote_path: str,
    dest_path: Path,
    max_retries: int = 4,
) -> Path:
    from huggingface_hub import hf_hub_download

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return dest_path

    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            cached = hf_hub_download(
                repo_id=repo_id,
                filename=remote_path,
                repo_type="dataset",
            )
            tmp_dest = dest_path.with_suffix(dest_path.suffix + ".tmp")
            shutil.copy2(cached, tmp_dest)
            os.replace(tmp_dest, dest_path)
            return dest_path
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries:
                break
            time.sleep(1.5 * (2 ** attempt))
    raise RuntimeError(f"Failed to download {remote_path}: {last_exc}")


def download_official_assets(
    limit_pdfs: Optional[int] = None,
    skip_pdfs: bool = False,
    build_db: bool = True,
    repo_id: str = config.OFFICIAL_HF_DATASET_ID,
) -> Dict[str, object]:
    from huggingface_hub import HfApi

    api = HfApi()
    all_files: List[str] = api.list_repo_files(repo_id, repo_type="dataset")

    selected_jsons = sorted(
        f for f in all_files if f.startswith("data/selected_papers/") and f.endswith(".json")
    )
    sampled_pdfs = sorted(
        f for f in all_files if f.startswith("data/sampled_papers/") and f.endswith(".pdf")
    )

    if limit_pdfs is not None and limit_pdfs >= 0:
        sampled_pdfs = sampled_pdfs[:limit_pdfs]

    config.OFFICIAL_SELECTED_DIR.mkdir(parents=True, exist_ok=True)
    config.OFFICIAL_PAPERS_DIR.mkdir(parents=True, exist_ok=True)

    downloaded_jsons: List[str] = []
    print(f"Downloading {len(selected_jsons)} conference metadata JSON files...")
    for idx, remote in enumerate(selected_jsons, start=1):
        fname = _safe_filename(Path(remote).name)
        dest = config.OFFICIAL_SELECTED_DIR / fname
        existed = dest.is_file() and dest.stat().st_size > 0
        _hf_download_with_retry(repo_id, remote, dest)
        downloaded_jsons.append(str(dest))
        status = "cached" if existed else "downloaded"
        print(f"  [{idx}/{len(selected_jsons)}] {fname} ({status})")

    downloaded_pdfs: List[str] = []
    if not skip_pdfs:
        print(f"Downloading {len(sampled_pdfs)} official PaperArena PDFs...")
        for idx, remote in enumerate(sampled_pdfs, start=1):
            fname = _safe_filename(Path(remote).name)
            dest = config.OFFICIAL_PAPERS_DIR / fname
            existed = dest.is_file() and dest.stat().st_size > 0
            _hf_download_with_retry(repo_id, remote, dest)
            downloaded_pdfs.append(str(dest))
            if idx == 1 or idx % 10 == 0 or idx == len(sampled_pdfs):
                status = "cached" if existed else "downloaded"
                print(f"  [{idx}/{len(sampled_pdfs)}] {fname[:70]} ({status})")

    db_rows = 0
    if build_db:
        from benchmark.dataset import build_official_conference_db

        db_rows = build_official_conference_db(
            selected_dir=config.OFFICIAL_SELECTED_DIR,
            db_path=config.OFFICIAL_DB_PATH,
        )
        print(f"Built official conference SQLite DB: {config.OFFICIAL_DB_PATH} ({db_rows:,} papers)")

    return {
        "selected_jsons": len(downloaded_jsons),
        "pdfs": len(downloaded_pdfs),
        "db_rows": db_rows,
        "papers_dir": str(config.OFFICIAL_PAPERS_DIR),
        "db_path": str(config.OFFICIAL_DB_PATH),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download official PaperArena-Data assets (PDFs + conference DB) from Hugging Face."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max number of PDFs to download (default: all 100).",
    )
    parser.add_argument(
        "--skip-pdfs",
        action="store_true",
        help="Only download selected_papers/*.json and build the SQLite database.",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="Skip building conferences_official.db after downloading.",
    )
    args = parser.parse_args()

    summary = download_official_assets(
        limit_pdfs=args.limit,
        skip_pdfs=args.skip_pdfs,
        build_db=not args.no_db,
    )
    print(f"\nDone: {summary}")


if __name__ == "__main__":
    main()
