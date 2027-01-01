"""Check the Chapter 6 upload helper functions."""

import json
from pathlib import Path

from upload import list_local_files, read_codebase_version


def test_list_local_files_returns_relative_posix(tmp_path: Path):
    # 1. Return sorted POSIX-style relative paths.
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text("{}")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "chunk.parquet").write_bytes(b"x")

    paths = list_local_files(tmp_path)
    assert paths == ["data/chunk.parquet", "meta/info.json"]


def test_read_codebase_version_parses_info_json(tmp_path: Path):
    # 1. Parse the codebase_version from meta/info.json.
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "info.json").write_text(json.dumps({"codebase_version": "v3.0"}))
    assert read_codebase_version(tmp_path) == "v3.0"
