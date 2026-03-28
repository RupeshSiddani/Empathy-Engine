"""
Voice modulation module.
Maps detected emotions + intensity to concrete TTS vocal parameters.

Parameters controlled
---------------------
rate         : speech rate in words-per-minute  (pyttsx3 native)
volume       : amplitude 0.0–1.0                (pyttsx3 native)
pitch_factor : multiplier applied to audio frame-rate via pydub (post-processing)
               1.0 = no change, > 1.0 = higher pitch, < 1.0 = lower pitch
"""

from dataclasses import dataclass, asdict


# ---------------------------------------------------------------------------
# Emotion → Voice Profile table
# Each entry defines the target parameters at MAXIMUM intensity.
# At zero intensity the values converge toward the NEUTRAL profile.
# ---------------------------------------------------------------------------

_NEUTRAL_PROFILE = {
    "rate":         150,
    "volume":       0.80,
    "pitch_factor": 1.00,
}

_EMOTION_PROFILES: dict[str, dict] = {
    "joyful": {
        "rate":         195,
        "volume":       1.00,
        "pitch_factor": 1.18,
        "description":  "Fast, loud, and high-pitched to convey excitement.",
    },
    "positive": {
        "rate":         170,
        "volume":       0.90,
        "pitch_factor": 1.09,
        "description":  "Slightly faster and warmer than neutral.",
    },
    "neutral": {
        "rate":         150,
        "volume":       0.80,
        "pitch_factor": 1.00,
        "description":  "Baseline conversational delivery.",
    },
    "sad": {
        "rate":         115,
        "volume":       0.65,
        "pitch_factor": 0.91,
        "description":  "Slow, quiet, and low-pitched to convey sorrow.",
    },
    "frustrated": {
        "rate":         180,
        "volume":       0.98,
        "pitch_factor": 0.87,
        "description":  "Fast and forceful but with a low, tense pitch.",
    },
    "surprised": {
        "rate":         185,
        "volume":       0.95,
        "pitch_factor": 1.13,
        "description":  "Rapid and high-pitched to convey astonishment.",
    },
}


@dataclass
class VoiceParams:
    rate:         int
    volume:       float
    pitch_factor: float
    emotion:      str
    label:        str
    intensity:    float
    description:  str

    def to_dict(self) -> dict:
        return asdict(self)


class VoiceModulator:
    """
    Produces a :class:`VoiceParams` by interpolating between the neutral
    baseline and the target emotion profile according to detected intensity.

    Intensity scaling
    -----------------
    A result with intensity=0.0 yields neutral parameters regardless of emotion.
    A result with intensity=1.0 yields the full target profile.
    Values in between are linearly interpolated, giving natural gradations such
    as "slightly happy" vs "extremely happy".
    """

    def get_params(self, emotion_result: dict) -> VoiceParams:
        """
        Parameters
        ----------
        emotion_result : dict returned by :meth:`EmotionDetector.detect`

        Returns
        -------
        VoiceParams
        """
        emotion   = emotion_result.get("emotion", "neutral")
        intensity = float(emotion_result.get("intensity", 0.5))
        label     = emotion_result.get("label", "Neutral / Calm")

        target = _EMOTION_PROFILES.get(emotion, _EMOTION_PROFILES["neutral"])
        neutral = _NEUTRAL_PROFILE

        rate         = self._interp(neutral["rate"],         target["rate"],         intensity)
        volume       = self._interp(neutral["volume"],       target["volume"],       intensity)
        pitch_factor = self._interp(neutral["pitch_factor"], target["pitch_factor"], intensity)

        return VoiceParams(
            rate         = int(round(rate)),
            volume       = round(volume, 3),
            pitch_factor = round(pitch_factor, 4),
            emotion      = emotion,
            label        = label,
            intensity    = round(intensity, 4),
            description  = target.get("description", ""),
        )

    @staticmethod
    def _interp(base: float, target: float, t: float) -> float:
        """Linear interpolation: base + t * (target - base)."""
        return base + t * (target - base)

    @staticmethod
    def profiles() -> dict:
        """Return all emotion profiles for documentation / UI display."""
        return {k: dict(v) for k, v in _EMOTION_PROFILES.items()}
