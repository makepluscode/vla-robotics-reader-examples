#!/usr/bin/env python3

"""Upload an SO-ARM101 LeRobot dataset."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import disable_progress_bars

LOCAL_DATASET_ID = "local/so_arm101_block_picking_main"
DATASET_ROOT = Path("./datasets")
LOCAL_DATASET_PATH = DATASET_ROOT / LOCAL_DATASET_ID
HUB_REPO_ID = "makepluscode/so_arm101_block_picking_main"
PRIVATE_REPO = False


def list_local_files(folder_path: Path) -> list[str]:
    """List paths relative to the repository root."""
    return sorted(
        path.relative_to(folder_path).as_posix()
        for path in folder_path.rglob("*")
        if path.is_file()
    )


def read_codebase_version(dataset_path: Path) -> str:
    """Read the LeRobot codebase_version from meta/info.json."""
    info = json.loads((dataset_path / "meta" / "info.json").read_text())
    return info["codebase_version"]


def main() -> None:
    # 1. Disable Hub progress indicators.
    disable_progress_bars()

    # 2. Check the local dataset directory.
    if not LOCAL_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Local dataset directory not found: {LOCAL_DATASET_PATH}"
        )

    api = HfApi()

    # 3. Check the Hub dataset repository.
    print(f"Checking Hub dataset repository: {HUB_REPO_ID}")
    api.create_repo(
        repo_id=HUB_REPO_ID,
        private=PRIVATE_REPO,
        repo_type="dataset",
        exist_ok=True,
    )

    # 4. Set the visibility of an existing repository to PRIVATE_REPO as well.
    api.update_repo_settings(
        repo_id=HUB_REPO_ID,
        repo_type="dataset",
        private=PRIVATE_REPO,
    )
    print(f"Repository visibility synchronized: private={PRIVATE_REPO}")

    # 5. Compare the local and Hub file lists.
    print("Reading the existing file list from the Hub.")
    hub_files = set(api.list_repo_files(repo_id=HUB_REPO_ID, repo_type="dataset"))
    local_files = list_local_files(LOCAL_DATASET_PATH)

    skipped_files = [path for path in local_files if path in hub_files]
    upload_files = [path for path in local_files if path not in hub_files]

    # 6. Report existing files that will be skipped.
    for path in skipped_files:
        print(f"Skipping existing file: {path}")

    # 7. Upload new files.
    if upload_files:
        print(f"Uploading {len(upload_files)} new files.")
        for path in upload_files:
            print(f"File to upload: {path}")
        api.upload_folder(
            repo_id=HUB_REPO_ID,
            folder_path=LOCAL_DATASET_PATH,
            repo_type="dataset",
            allow_patterns=upload_files,
            commit_message="Upload dataset files",
        )
        print("New files uploaded.")
    else:
        print("There are no new files to upload.")

    # 8. Sync the codebase_version tag used by LeRobotDataset when loading.
    codebase_version = read_codebase_version(LOCAL_DATASET_PATH)
    try:
        api.create_tag(
            repo_id=HUB_REPO_ID,
            tag=codebase_version,
            repo_type="dataset",
            exist_ok=True,
        )
    except TypeError:
        api.create_tag(
            repo_id=HUB_REPO_ID,
            tag=codebase_version,
            repo_type="dataset",
        )
    print(f"codebase_version tag synchronized: {codebase_version}")

    # 9. Verify the uploaded dataset.
    info = api.dataset_info(repo_id=HUB_REPO_ID)

    print("Upload verified.")
    print(f"Dataset URL: https://huggingface.co/datasets/{HUB_REPO_ID}")
    print(f"Dataset ID: {info.id}")
    print(f"Latest commit: {info.sha}")
    print(f"Private: {info.private}")


if __name__ == "__main__":
    main()
