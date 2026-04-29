from pathlib import Path


def test_refactor_config_files_exist():
    root = Path(__file__).resolve().parents[2]
    assert (root / "configs/datasets/pipeline_semantic.yaml").is_file()
    assert (root / "configs/experiments/semantic_pointnet_baseline.yaml").is_file()


def test_src_package_exists():
    root = Path(__file__).resolve().parents[2]
    assert (root / "src/pipeline_points/__init__.py").is_file()
    assert (root / "src/pipeline_points/core/__init__.py").is_file()
    assert (root / "src/pipeline_points/semantic/__init__.py").is_file()
