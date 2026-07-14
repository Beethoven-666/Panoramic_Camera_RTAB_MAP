from __future__ import annotations
import argparse
from pathlib import Path
from .capture_orbbec import run_capture

def run_video_capture(
    output_dir: Path,
    width: int = 1280,
    height: int = 800,
    fps: int = 30,
    exposure_us: int = 800,
    trigger_out_delay_us: int = 0,
    duration: float | None = None,
    max_frames: int | None = None,
    no_preview: bool = True,
    config_path: Path | None = None,
) -> Path:
    """
    Run continuous video stream capture without GUI preview.
    Uses AlignFilter and frame sync to record paired BGR + depth images.
    """
    class MockArgs:
        def __init__(self):
            self.config = config_path
            self.output = output_dir
            self.photo_mode = False
            self.width = width
            self.height = height
            self.fps = fps
            self.warmup_frames = 30
            self.queue_size = 64
            self.auto_exposure = False
            self.diagnostic_unrestricted_auto_exposure = False
            self.exposure_us = exposure_us
            self.gain = None
            self.white_balance = None
            self.duration = duration
            self.max_frames = max_frames
            self.no_preview = no_preview
            self.raw_depth = False

    args = MockArgs()
    return run_capture(args)
