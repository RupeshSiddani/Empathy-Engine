"""
Emotion detection module using VADER sentiment analysis.
Classifies text into 6 granular emotional categories with intensity scoring.
"""

import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


SURPRISE_KEYWORDS = [
    "wow", "omg", "oh my", "unbelievable", "shocking", "unexpected",
    "amazing", "astonishing", "incredible", "mind-blowing", "what the",
    "no way", "seriously", "really?", "wait what", "surprised", "stunned",
]

EMOTION_LABELS = {
    "joyful":     "Joyful / Excited",
    "positive":   "Positive / Happy",
    "neutral":    "Neutral / Calm",
    "sad":        "Sad / Melancholic",
    "frustrated": "Frustrated / Angry",
    "surprised":  "Surprised / Inquisitive",
}


class EmotionDetector:
    """
    Detects emotions from text using VADER compound scores and keyword heuristics.

    Emotion Categories & Thresholds
    --------------------------------
    joyful     : compound >= 0.60
    positive   : 0.20 <= compound < 0.60
    neutral    : -0.20 < compound < 0.20
    sad        : -0.55 < compound <= -0.20
    frustrated : compound <= -0.55
    surprised  : any compound, but surprise keywords detected
    """

    def __init__(self):
        self._analyzer = SentimentIntensityAnalyzer()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, text: str) -> dict:
        """
        Analyse *text* and return an emotion result dict.

        Returns
        -------
        {
            "emotion"    : str,   # emotion key (e.g. "joyful")
            "label"      : str,   # human-readable label
            "compound"   : float, # VADER compound [-1, 1]
            "intensity"  : float, # normalised intensity [0, 1]
            "scores"     : dict,  # raw VADER pos/neg/neu/compound
        }
        """
        if not text or not text.strip():
            return self._build_result("neutral", 0.0, {"pos": 0, "neg": 0, "neu": 1, "compound": 0.0})

        scores = self._analyzer.polarity_scores(text)
        compound = scores["compound"]

        emotion = self._classify(text, compound, scores)
        intensity = self._compute_intensity(compound, scores)

        return self._build_result(emotion, intensity, scores)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _classify(self, text: str, compound: float, scores: dict) -> str:
        if self._has_surprise(text):
            return "surprised"
        if compound >= 0.60:
            return "joyful"
        if compound >= 0.20:
            return "positive"
        if compound <= -0.55:
            return "frustrated"
        if compound <= -0.20:
            return "sad"
        return "neutral"

    def _has_surprise(self, text: str) -> bool:
        lowered = text.lower()
        has_exclaim = text.count("!") >= 1 or text.count("?") >= 2
        has_keyword = any(kw in lowered for kw in SURPRISE_KEYWORDS)
        return has_keyword and has_exclaim

    def _compute_intensity(self, compound: float, scores: dict) -> float:
        """
        Normalised intensity [0, 1].
        Uses the absolute compound value scaled non-linearly so mid-range
        emotions feel appropriately modulated.
        """
        abs_compound = abs(compound)
        dominant = max(scores["pos"], scores["neg"])
        raw = (abs_compound * 0.7) + (dominant * 0.3)
        return round(min(raw, 1.0), 4)

    @staticmethod
    def _build_result(emotion: str, intensity: float, scores: dict) -> dict:
        return {
            "emotion":   emotion,
            "label":     EMOTION_LABELS.get(emotion, emotion.title()),
            "compound":  round(scores["compound"], 4),
            "intensity": intensity,
            "scores":    {
                "positive": round(scores["pos"], 4),
                "negative": round(scores["neg"], 4),
                "neutral":  round(scores["neu"], 4),
                "compound": round(scores["compound"], 4),
            },
        }
