"""
TTS engine wrapper.

Supports two backends
---------------------
pyttsx3  (offline, default)  – no internet required; rate & volume set natively;
                               pitch applied via pydub frame-rate manipulation.
gtts     (online, optional)  – uses Google TTS for better voice quality;
                               all three parameters applied via pydub.

Pitch modulation technique
--------------------------
Pydub does not ship a DSP pitch-shifter, but we can approximate pitch change
by re-sampling the raw PCM data at a different frame-rate and then resampling
back to the original rate.  This shifts pitch without significantly altering
tempo for small factors (0.85 – 1.20).
"""

import os
import uuid
import tempfile
import logging

logger = logging.getLogger(__name__)


def _apply_pitch_and_volume(wav_path: str, pitch_factor: float,
                             volume: float, output_path: str) -> bool:
    """
    Use pydub to apply pitch shift and volume normalisation.
    Returns True on success, False if pydub / ffmpeg is unavailable.
    """
    try:
        from pydub import AudioSegment

        audio = AudioSegment.from_wav(wav_path)

        # --- Pitch shift via frame-rate trick ---
        if abs(pitch_factor - 1.0) > 0.005:
            new_rate = int(audio.frame_rate * pitch_factor)
            pitched = audio._spawn(
                audio.raw_data,
                overrides={"frame_rate": new_rate}
            )
            audio = pitched.set_frame_rate(audio.frame_rate)

        # --- Volume: pydub works in dBFS; convert linear factor ---
        if abs(volume - 1.0) > 0.005:
            import math
            db_change = 20 * math.log10(volume)
            audio = audio + db_change

        audio.export(output_path, format="wav")
        return True

    except ImportError:
        logger.warning("pydub not installed – pitch/volume post-processing skipped.")
        return False
    except Exception as exc:
        logger.warning("pydub processing failed (%s) – using raw TTS output.", exc)
        return False


# ---------------------------------------------------------------------------
# pyttsx3 backend
# ---------------------------------------------------------------------------

def _synthesize_pyttsx3(text: str, rate: int, volume: float,
                          pitch_factor: float, output_path: str) -> str:
    """Generate speech with pyttsx3 and apply post-processing."""
    try:
        import pyttsx3
    except ImportError as exc:
        raise RuntimeError("pyttsx3 is not installed. Run: pip install pyttsx3") from exc

    engine = pyttsx3.init()

    # Apply native pyttsx3 parameters
    engine.setProperty("rate",   rate)
    engine.setProperty("volume", min(volume, 1.0))

    # Save to a temp WAV first, then post-process
    tmp_wav = output_path + ".raw.wav"
    try:
        engine.save_to_file(text, tmp_wav)
        engine.runAndWait()

        # Post-process pitch + volume via pydub
        success = _apply_pitch_and_volume(tmp_wav, pitch_factor, 1.0, output_path)

        if not success:
            # Fallback: just copy the raw file
            import shutil
            shutil.copy2(tmp_wav, output_path)
    finally:
        engine.stop()
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass

    return output_path


# ---------------------------------------------------------------------------
# gTTS backend
# ---------------------------------------------------------------------------

def _synthesize_gtts(text: str, rate: int, volume: float,
                      pitch_factor: float, output_path: str,
                      lang: str = "en") -> str:
    """Generate speech with gTTS and apply post-processing via pydub."""
    try:
        from gtts import gTTS
    except ImportError as exc:
        raise RuntimeError("gTTS is not installed. Run: pip install gtts") from exc

    # gTTS outputs MP3; convert to WAV for pydub then final WAV
    tmp_mp3 = output_path + ".gtts.mp3"
    tmp_wav = output_path + ".gtts.wav"

    try:
        tts = gTTS(text=text, lang=lang)
        tts.save(tmp_mp3)

        # Convert MP3 → WAV with pydub (requires ffmpeg)
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_mp3(tmp_mp3)

            # Rate simulation: speed-up/slow-down via frame-rate
            speed_factor = rate / 150.0  # 150 wpm = baseline
            if abs(speed_factor - 1.0) > 0.02:
                new_rate = int(audio.frame_rate * speed_factor)
                audio = audio._spawn(
                    audio.raw_data,
                    overrides={"frame_rate": new_rate}
                )
                audio = audio.set_frame_rate(44100)

            audio.export(tmp_wav, format="wav")
            success = _apply_pitch_and_volume(tmp_wav, pitch_factor, volume, output_path)
            if not success:
                import shutil
                shutil.copy2(tmp_wav, output_path)

        except Exception as exc:
            logger.warning("pydub conversion failed (%s) – copying raw MP3 as WAV.", exc)
            import shutil
            shutil.copy2(tmp_mp3, output_path)

    finally:
        for f in (tmp_mp3, tmp_wav):
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass

    return output_path


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class TTSEngine:
    """
    High-level TTS engine that accepts :class:`VoiceParams` and emits a WAV.

    Parameters
    ----------
    backend : "pyttsx3" | "gtts"
        Which TTS engine to use.  Defaults to "pyttsx3".
    output_dir : str
        Directory where generated audio files are stored.
        Defaults to ``./output``.
    """

    SUPPORTED_BACKENDS = ("pyttsx3", "gtts")

    def __init__(self, backend: str = "pyttsx3", output_dir: str = "output"):
        if backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(f"backend must be one of {self.SUPPORTED_BACKENDS}")
        self.backend    = backend
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def synthesize(self, text: str, voice_params, filename: str = None) -> str:
        """
        Convert *text* to speech using *voice_params*.

        Parameters
        ----------
        text         : str
        voice_params : VoiceParams (or any object / dict with rate, volume, pitch_factor)
        filename     : optional output filename (without directory); auto-generated if None.

        Returns
        -------
        Absolute path to the generated WAV file.
        """
        if not text or not text.strip():
            raise ValueError("text must not be empty")

        # Accept both VoiceParams dataclass and plain dict
        if hasattr(voice_params, "rate"):
            rate         = voice_params.rate
            volume       = voice_params.volume
            pitch_factor = voice_params.pitch_factor
        else:
            rate         = voice_params["rate"]
            volume       = voice_params["volume"]
            pitch_factor = voice_params["pitch_factor"]

        if filename is None:
            filename = f"empathy_{uuid.uuid4().hex[:8]}.wav"
        elif not filename.endswith(".wav"):
            filename += ".wav"

        output_path = os.path.join(self.output_dir, filename)

        logger.info(
            "Synthesizing [%s] | rate=%d wpm | volume=%.2f | pitch=%.3f",
            self.backend, rate, volume, pitch_factor,
        )

        if self.backend == "pyttsx3":
            _synthesize_pyttsx3(text, rate, volume, pitch_factor, output_path)
        else:
            _synthesize_gtts(text, rate, volume, pitch_factor, output_path)

        logger.info("Audio saved → %s", output_path)
        return os.path.abspath(output_path)
