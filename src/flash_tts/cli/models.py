"""Re-export of the top-level `models` package for the installed wheel.

Model definitions live in the repo-level `models/` package (shared with
training). This module keeps imports stable from inside `cli`.
"""

from flash_tts.models.v03 import FlashV03Predictor, FlashV03Vocoder

__all__ = ["FlashV03Predictor", "FlashV03Vocoder"]
