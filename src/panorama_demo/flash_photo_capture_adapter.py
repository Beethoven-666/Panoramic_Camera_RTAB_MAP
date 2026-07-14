from __future__ import annotations
from pathlib import Path
from .photo_capture import run_photo_sequence

def run_photo_capture(
    output_dir: Path,
    width: int = 1280,
    height: int = 800,
    exposure_us: int = 800,
    config_path: Path | None = None,
) -> Path:
    """
    Run software-triggered single photo capture without preview.
    Preheats pipeline with gate off, wait for quiescence, enables SBU,
    triggers exactly once, saves photo, restores device, and exits.
    """
    class MockArgs:
        def __init__(self):
            self.config = config_path
            self.output = output_dir
            self.width = width
            self.height = height
            self.max_frames = 1  # Exactly 1 trigger per CLI/API invocation
            self.duration = None

    args = MockArgs()
    return run_photo_sequence(args)
