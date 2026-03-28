"""
The Empathy Engine – Emotion-aware Text-to-Speech system.
"""

from .emotion_detector import EmotionDetector
from .voice_modulator import VoiceModulator
from .tts_engine import TTSEngine

__all__ = ["EmotionDetector", "VoiceModulator", "TTSEngine"]
__version__ = "1.0.0"
