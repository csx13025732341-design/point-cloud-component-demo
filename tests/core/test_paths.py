from pathlib import Path

from pipeline_points.core.paths import repo_root, resolve_repo_path


def test_repo_root_contains_pytest_ini():
    assert (repo_root() / "pytest.ini").is_file()


def test_resolve_repo_path_returns_absolute_path():
    p = resolve_repo_path("configs/datasets/pipeline_semantic.yaml")
    assert p.is_absolute()
    assert p == repo_root() / Path("configs/datasets/pipeline_semantic.yaml")
