"""Re-export of the top-level `models` package for the installed wheel.

Model definitions live in the repo-level `models/` package (shared with
training). This module keeps imports stable from inside `cli`.
"""

from dora_tts.models.v03 import DoraV03Predictor, DoraV03Vocoder

__all__ = ["DoraV03Predictor", "DoraV03Vocoder"]
