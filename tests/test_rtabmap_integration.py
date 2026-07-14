from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
import pytest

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
    
    # 5. Verify deliverables exist
    assert (output / "panorama.jpg").is_file()
    assert (output / "delivery.json").is_file()
    assert (output / "transforms.json").is_file()
    assert (output / "render_transforms.json").is_file()
    assert (output / "report.json").is_file()
    
    # Verify RTAB-Map specific deliverables
    assert (output / "map.db").is_file()
    assert (output / "cloud.ply").is_file()
    
    # Read transforms and check structure
    transforms = json.loads((output / "transforms.json").read_text(encoding="utf-8"))
    assert transforms["backend"] == "rtabmap_rgbd"
    assert len(transforms["nodes"]) >= 2
    
    # Read delivery and check structure
    delivery = json.loads((output / "delivery.json").read_text(encoding="utf-8"))
    assert delivery["quality_pass"] is True
    assert delivery["pose_backend"] == "rtabmap_rgbd"
