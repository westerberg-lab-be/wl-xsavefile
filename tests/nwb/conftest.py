"""Folders for the tests that write large files: gone when the test ends, whether it passes, fails or stops halfway.
pytest keeps the folders of its last three runs."""

from __future__ import annotations

import shutil

import pytest


@pytest.fixture
def large_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("large")
    yield folder
    shutil.rmtree(folder)


@pytest.fixture(scope="module")
def shared_large_folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shared-large")
    yield folder
    shutil.rmtree(folder)
