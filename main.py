"""
The Empathy Engine – CLI Entry Point
=====================================
Usage
-----
    python main.py --text "I am so happy today!"
    python main.py --text "This is terrible news." --backend gtts
    python main.py --text "Wow, seriously?!" --output my_audio.wav
    python main.py --text "Just a normal day." --no-play
"""

import argparse
import json
import logging
import os
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("empathy_engine.cli")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="empathy-engine",
        description="The Empathy Engine – Emotion-aware Text-to-Speech",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --text "Great job, keep it up!"
  python main.py --text "I can't believe this happened." --backend pyttsx3
  python main.py --text "Wow! No way!" --output surprised.wav --no-play
        """,
    )
    parser.add_argument(
        "--text", "-t",
        required=True,
        help="Input text to convert to speech.",
    )
    parser.add_argument(
        "--backend", "-b",
        choices=["pyttsx3", "gtts"],
        default="pyttsx3",
        help="TTS backend to use (default: pyttsx3).",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output WAV filename (default: auto-generated in ./output/).",
    )
    parser.add_argument(
        "--output-dir", "-d",
        default="output",
        help="Directory for audio output (default: ./output).",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Skip auto-playback after synthesis.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print emotion analysis result as JSON.",
    )
    return parser.parse_args()


def play_audio(filepath: str) -> None:
    """Attempt to play the generated audio file."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(filepath)
        elif sys.platform.startswith("darwin"):
            os.system(f'afplay "{filepath}"')
        else:
            os.system(f'aplay "{filepath}" 2>/dev/null || paplay "{filepath}" 2>/dev/null')
    except Exception as exc:
        logger.warning("Auto-play failed: %s", exc)


def print_banner() -> None:
    banner = r"""
  _____ _            _____                      _   _
 |_   _| |__   ___  | ____|_ __ ___  _ __  __ _| |_| |__  _   _
   | | | '_ \ / _ \ |  _| | '_ ` _ \| '_ \/ _` | __| '_ \| | | |
   | | | | | |  __/ | |___| | | | | | |_) | (_| | |_| | | | |_| |
   |_| |_| |_|\___| |_____|_| |_| |_| .__/ \__,_|\__|_| |_|\__, |
                                     |_|                      |___/
         E n g i n e   –   G i v i n g   A I   a   H u m a n   V o i c e
    """
    print(banner)


def main() -> None:
    args = parse_args()
    print_banner()

    from empathy_engine import EmotionDetector, VoiceModulator, TTSEngine

    # ── 1. Emotion Detection ──────────────────────────────────────────
    print("━" * 60)
    print(f"  📝  Input Text   : {args.text}")
    print("━" * 60)

    detector  = EmotionDetector()
    result    = detector.detect(args.text)

    if args.json:
        print(json.dumps(result, indent=2))

    emotion_label = result["label"]
    compound      = result["compound"]
    intensity     = result["intensity"]

    print(f"\n  🎭  Emotion       : {emotion_label}")
    print(f"  📊  Compound      : {compound:+.4f}")
    print(f"  💡  Intensity     : {intensity:.4f}")
    print(f"\n  Raw VADER scores : {result['scores']}")

    # ── 2. Voice Modulation ───────────────────────────────────────────
    modulator    = VoiceModulator()
    voice_params = modulator.get_params(result)

    print("\n  🎙️  Voice Parameters")
    print(f"     Rate         : {voice_params.rate} wpm")
    print(f"     Volume       : {voice_params.volume:.3f}")
    print(f"     Pitch Factor : {voice_params.pitch_factor:.4f}")
    print(f"     Description  : {voice_params.description}")

    # ── 3. TTS Synthesis ─────────────────────────────────────────────
    print(f"\n  🔊  Synthesizing with [{args.backend}] backend …")
    engine = TTSEngine(backend=args.backend, output_dir=args.output_dir)

    try:
        audio_path = engine.synthesize(args.text, voice_params, filename=args.output)
    except Exception as exc:
        logger.error("Synthesis failed: %s", exc)
        sys.exit(1)

    print(f"\n  ✅  Audio saved   : {audio_path}")
    print("━" * 60)

    # ── 4. Optional Playback ─────────────────────────────────────────
    if not args.no_play:
        print("  ▶️   Playing audio …")
        play_audio(audio_path)


if __name__ == "__main__":
    main()
