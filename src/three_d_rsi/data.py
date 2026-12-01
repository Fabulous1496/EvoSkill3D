"""Local task reader. Keep index labels and evaluator GT outside model prompts."""
import json
from pathlib import Path

def load_tasks(root, category="all", split="test"):
    root = Path(root).resolve()
    if category not in {"all", "s1", "s2", "s3", "s4", "s5", "hardset"} or split not in {"train", "test"}:
        raise ValueError("Unknown category or split")
    path = root / "metadata" / category / (split + ".jsonl")
    if category == "hardset" and split == "train":
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]

def model_input(root, record):
    root = Path(root).resolve()
    camera_keys = {"camera_id", "image", "resolution", "pixel_aspect", "projection", "T_world_from_camera", "near_m", "far_m", "ortho_scale_m", "camera_to_pixel", "K", "lens_mm", "sensor_width_mm", "sensor_height_mm", "sensor_fit", "shift_x", "shift_y"}
    cameras = json.loads((root / record["cameras"]).read_text())
    return {"instruction": record["instruction"], "images": [root / p for p in record["images"]],
            "cameras": {"unit": "m", "coordinate_frame": "Blender world", "cameras": [{k: v for k, v in c.items() if k in camera_keys} for c in cameras["cameras"]]}}
