from __future__ import annotations
import json
from pathlib import Path

import panorama_demo.stitch_sequence as sequence
from panorama_demo.synthetic import generate_sequence

def test_rtabmap_rgbd_backend_end_to_end(tmp_path: Path) -> None:
    # 1. Generate synthetic session
    session = generate_sequence(
        tmp_path / "session",
        frame_count=7,
        frame_width=320,
        frame_height=200,
        step=60,
        seed=19,
    )
    output = tmp_path / "output"
    
    # 2. Find configs path
    config_path = Path(__file__).resolve().parents[1] / "configs" / "rtabmap_windows.yaml"
    assert config_path.exists()
    
    # 3. Parse arguments
    args = sequence._parser().parse_args([
        str(session),
        "--output", str(output),
        "--config", str(config_path)
    ])
    
    # 4. Run the pipeline
    report = sequence.run(args)
    assert report["odometry"]["backend"] == "rtabmap_rgbd"
    
    # 5. Verify deliverables exist
    assert (output / "panorama.jpg").is_file()
    assert (output / "delivery.json").is_file()
    assert (output / "transforms.json").is_file()
    assert (output / "render_transforms.json").is_file()
    assert (output / "report.json").is_file()
    
    # Verify RTAB-Map specific deliverables
    assert (output / "map.db").is_file()
    assert (output / "cloud.ply").is_file()

    # Verify the auditable 3D export report required by the proposal
    # (node/edge/loop counts, valid depth ratio, connectivity, unit, version).
    export_report_path = output / "rtabmap_export_report.json"
    assert export_report_path.is_file()
    export_report = json.loads(export_report_path.read_text(encoding="utf-8"))
    for key in (
        "export_version",
        "node_count",
        "edge_count",
        "loop_closure_count",
        "minimum_valid_depth_ratio",
        "mean_valid_depth_ratio",
        "pose_graph_connected",
        "internal_pose_scale_unit",
        "map_db_scale_unit",
    ):
        assert key in export_report, f"3D export report missing {key}"
    assert export_report["node_count"] >= 2
    assert export_report["edge_count"] >= 1
    assert export_report["pose_graph_connected"] is True
    assert export_report["internal_pose_scale_unit"] == "mm"

    # Read transforms and check structure
    transforms = json.loads((output / "transforms.json").read_text(encoding="utf-8"))
    assert transforms["backend"] == "rtabmap_rgbd"
    assert len(transforms["nodes"]) >= 2
    
    # Read delivery and check structure
    delivery = json.loads((output / "delivery.json").read_text(encoding="utf-8"))
    assert delivery["quality_pass"] is True
    assert delivery["pose_backend"] == "rtabmap_rgbd"
    three_d = delivery["three_d_deliverables"]
    assert three_d["map_db"] is not None
    assert three_d["cloud_ply"] is not None
    assert three_d["summary"]["node_count"] == export_report["node_count"]

    # report.json must attribute the pose backend correctly (not hard-coded).
    report_json = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report_json["odometry"]["backend"] == "rtabmap_rgbd"
    assert report_json["three_d_deliverables"]["summary"]["node_count"] >= 2
