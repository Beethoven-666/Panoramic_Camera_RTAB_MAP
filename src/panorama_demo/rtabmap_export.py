from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
from .rgbd_odometry import PoseGraphResult, PoseEdge

def load_rtabmap_result(output_dir: Path) -> PoseGraphResult:
    """
    Read RTAB-Map raw poses from raw json output, reconstruct
    and return a validated PoseGraphResult object for downstream pipeline.
    """
    json_path = output_dir / "rtabmap_raw_poses.json"
    if not json_path.exists():
        raise FileNotFoundError(f"RTAB-Map bridge raw poses not found: {json_path}")
        
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
        
    keyframes = data["keyframes"]
    edges_data = data["edges"]
    
    node_ids = tuple(int(kf["frame_id"]) for kf in keyframes)
    camera_to_world = tuple(np.array(kf["camera_to_world"], dtype=np.float64) for kf in keyframes)
    
    edges = []
    for edge in edges_data:
        edges.append(
            PoseEdge(
                reference_node_id=int(edge["reference_node_id"]),
                source_node_id=int(edge["source_node_id"]),
                source_to_reference=np.array(edge["source_to_reference"], dtype=np.float64),
                converged=True,
                fitness=float(edge["fitness"]),
                rmse_mm=float(edge["rmse_mm"]),
                information=np.array(edge["information"], dtype=np.float64),
                reference_valid_depth_ratio=1.0,
                source_valid_depth_ratio=1.0,
                uncertain=False,
                backend="rtabmap_rgbd"
            )
        )
        
    residuals = data.get("edge_residuals", [])
    if not residuals:
        residuals = []
        pose_by_id = dict(zip(node_ids, camera_to_world))
        for edge in edges:
            predicted = np.linalg.inv(pose_by_id[edge.reference_node_id]) @ pose_by_id[edge.source_node_id]
            delta = np.linalg.inv(edge.source_to_reference) @ predicted
            cosine = float(np.clip((np.trace(delta[:3, :3]) - 1.0) * 0.5, -1.0, 1.0))
            rotation_deg = math.degrees(math.acos(cosine))
            residuals.append({
                "reference_node_id": edge.reference_node_id,
                "source_node_id": edge.source_node_id,
                "translation_residual_mm": float(np.linalg.norm(delta[:3, 3])),
                "rotation_residual_deg": rotation_deg,
            })
            
    return PoseGraphResult(
        node_ids=node_ids,
        camera_to_world=camera_to_world,
        edges=tuple(edges),
        optimized=True,
        connected=True,
        reference_node_id=node_ids[0],
        backend="rtabmap_rgbd",
        edge_residuals=tuple(residuals)
    )
