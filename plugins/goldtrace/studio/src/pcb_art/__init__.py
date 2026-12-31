"""GoldTrace Studio — One-click artistic PCB board generator."""

__version__ = "4.14.0"

from .models import ProcessConfig
from .pipeline import PipelineOutput, process_artwork, run_pipeline

__all__ = ["PipelineOutput", "ProcessConfig", "process_artwork", "run_pipeline"]
