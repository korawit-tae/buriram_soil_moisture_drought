"""Stage minimal backend files and push to a Hugging Face Docker Space."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPACE_README = """---
title: Buriram Drought Intelligence API
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# Buriram Drought Intelligence (BDI) Backend API

FastAPI backend for the Buriram soil moisture and SPI-3 drought research dashboard (`2015–2026`, trained on `2015–2023`).

- Swagger UI: `/docs`
- Health check: `/health`
- Performance & climatology comparison: `/api/v1/performance`

> Experimental research API only — not an operational drought warning system.
"""


def stage_space_files(dest_dir: Path) -> None:
    copy_files = [
        "Dockerfile",
        ".dockerignore",
        "config.py",
        "01_boundaries/buriram_district_boundaries.geojson",
        "06_processed/district_month_rice_weighted.csv",
        "09_results/spi3_drought_classification/spi3_district_month_labels.csv",
        "09_results/soil_moisture_regression/regression_metrics.csv",
        "09_results/soil_moisture_regression/training_summary.json",
        "09_results/soil_moisture_regression/nested_model_benchmark/outer_spatial_pooled_metrics.csv",
    ]
    for rel in copy_files:
        src = ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Required backend file missing: {src}")
        target = dest_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)

    shutil.copytree(
        ROOT / "research",
        dest_dir / "research",
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
    )

    clim_src = ROOT / "09_results" / "climatology_baseline"
    if clim_src.is_dir():
        shutil.copytree(clim_src, dest_dir / "09_results" / "climatology_baseline", dirs_exist_ok=True)

    shutil.copytree(
        ROOT / "bdi-backend",
        dest_dir / "bdi-backend",
        ignore=shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache", "data", "*.joblib", "*.sqlite3"),
    )
    (dest_dir / "README.md").write_text(SPACE_README, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy bdi-backend to a Hugging Face Docker Space.")
    parser.add_argument("--repo-id", default="taeezx444/buriram-drought-api")
    parser.add_argument("--token", default=os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN"))
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Stage files into a temp dir and inspect without uploading.")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="bdi_hf_space_") as tmp:
        stage_dir = Path(tmp)
        stage_space_files(stage_dir)
        files = sorted(p.relative_to(stage_dir).as_posix() for p in stage_dir.rglob("*") if p.is_file())
        total_mb = sum(p.stat().st_size for p in stage_dir.rglob("*") if p.is_file()) / (1024 * 1024)
        print(f"Staged {len(files)} files ({total_mb:.2f} MB) for {args.repo_id}")

        if args.dry_run:
            for item in files:
                print(" ", item)
            return

        if not args.token:
            raise RuntimeError(
                "Missing Hugging Face Write token. Set HF_TOKEN=hf_... or pass --token."
            )

        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError(
                "Install huggingface_hub first: pip install huggingface_hub"
            ) from exc

        api = HfApi(token=args.token)
        api.create_repo(
            repo_id=args.repo_id,
            repo_type="space",
            space_sdk="docker",
            private=args.private,
            exist_ok=True,
        )
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=args.repo_id,
            repo_type="space",
            commit_message="Deploy BDI backend API (V2: 2015-2023 training, 2015-2026 data)",
        )
        print(f"Deployed Space: https://huggingface.co/spaces/{args.repo_id}")


if __name__ == "__main__":
    main()
