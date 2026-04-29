from tools.inspect_pointclouds import pointcloud_root


def test_inspect_tool_uses_refactored_data_path():
    assert pointcloud_root().as_posix().endswith("data/raw/PointCloudModel")
