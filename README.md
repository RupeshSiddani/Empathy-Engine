# Empathy Engine

A text-to-speech system that detects the emotion in your text and adjusts the voice to match it.

## Project Description

Empathy Engine is a small emotional text-to-speech web app. You type a sentence, the app figures out the emotional tone using VADER sentiment analysis, maps that to voice settings, and generates an audio file. The idea is to make synthesized speech sound less robotic by actually reacting to what the text is saying.

## What it does

Give it some text and it will:
1. Detect the emotion behind it (joyful, sad, frustrated, surprised, etc.)
2. Adjust the voice speed, pitch, and volume to match that emotion
3. Generate a WAV file that sounds like it has some feeling behind it

The emotion intensity matters too. "This is pretty good" and "THIS IS THE BEST DAY OF MY LIFE" are both positive, but they come out sounding different.

## Setup and Run

### 1. Create a virtual environment and install dependencies

```bash
python -m venv venv

venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac / Linux

pip install -r requirements.txt
```

### 2. Install ffmpeg (needed for pitch shifting)

- Windows: download from https://www.gyan.dev/ffmpeg/builds, extract, and add the `bin/` folder to your PATH
- Mac: `brew install ffmpeg`
- Linux: `sudo apt install ffmpeg`

On Linux you also need espeak for the offline TTS engine:
```bash
sudo apt install espeak espeak-ng
```

### 3. Start the app

```bash
python app.py
```

Then open `http://localhost:5000` in your browser.

### 4. Or use the CLI

```bash
python main.py --text "I just got promoted!"
python main.py --text "This is so frustrating." --backend gtts
python main.py --text "Just another day." --output today.wav --no-play
python main.py --text "Wow seriously?!" --json
```

## Example

```python
from empathy_engine import EmotionDetector, VoiceModulator, TTSEngine

detector = EmotionDetector()
modulator = VoiceModulator()
engine    = TTSEngine()

result = detector.detect("I am so excited about this project!")
params = modulator.get_params(result)
audio  = engine.synthesize("I am so excited about this project!", params)

# Output:
# Emotion: joyful (intensity: 0.72)
# Voice: rate=182 wpm, volume=0.944, pitch=1.130x
# Audio saved to: output/empathy_a3f9bc12.wav
```

## Architecture

```
┌─────────────────────────────────────────┐
│             Text Input                  │
│   "I am so excited about this!"         │
│   via Web UI / CLI / REST API           │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│          Emotion Detection              │
│  ┌───────────────────────────────────┐  │
│  │ VADER Sentiment Analysis          │  │
│  │ - Compute compound score (-1..1)  │  │
│  │ - Classify into 6 emotions        │  │
│  │ - Check surprise keywords         │  │
│  │ - Calculate intensity (0..1)      │  │
│  └───────────────────────────────────┘  │
└──────────────────┬──────────────────────┘
                   │
                   ▼
          Emotion: "joyful"
          Intensity: 0.72
                   │
                   ▼
┌─────────────────────────────────────────┐
│          Voice Modulation               │
│  ┌───────────────────────────────────┐  │
│  │ Map emotion + intensity to params │  │
│  │ - Rate:   182 wpm  (fast)         │  │
│  │ - Volume: 0.94     (loud)         │  │
│  │ - Pitch:  1.13x    (higher)       │  │
│  │ Intensity scales between neutral  │  │
│  │ and the target profile            │  │
│  └───────────────────────────────────┘  │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│          Speech Synthesis               │
│  ┌───────────────────────────────────┐  │
│  │ pyttsx3 (offline, default)        │  │
│  │ - Apply rate and volume natively  │  │
│  │ - Save raw WAV                    │  │
│  │                                   │  │
│  │ pydub (post-processing)           │  │
│  │ - Resample frame rate for pitch   │  │
│  │ - Write final WAV to output/      │  │
│  │                                   │  │
│  │ gTTS (optional, online backend)   │  │
│  │ - Better voice quality            │  │
│  │ - Requires internet               │  │
│  └───────────────────────────────────┘  │
└──────────────────┬──────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────┐
│             Audio Output                │
│   empathy_a3f9bc12.wav                  │
│   + emotion + voice metadata (JSON)     │
└─────────────────────────────────────────┘
```

## How it works

**Emotion Detection**

Uses VADER to get a compound sentiment score between -1 and 1. That score gets mapped to one of 6 emotion classes. On top of that, there is a keyword check for surprise words like "wow", "no way", "unbelievable" — because VADER's numeric score alone doesn't always catch astonishment. The intensity is a normalized 0-1 value derived from the compound score and the dominant sentiment component.

**Voice Modulation**

Each emotion has a target voice profile with values for rate, volume, and pitch. But instead of jumping straight to the full target, the system interpolates between the neutral baseline and the target based on intensity. So a mildly positive sentence sounds slightly different from an extremely positive one — same emotion, different strength.

**Speech Synthesis**

pyttsx3 handles rate and volume natively before generating the audio. Pitch is applied afterward using pydub: it resamples the WAV at a different frame rate and then resamples back to the original rate. This shifts the pitch without needing any complex DSP. It's not perfect, but it works well enough for the purpose.

## Design Choices

**Why VADER:**
VADER is fast, works offline, and does not require a model download. It is genuinely good at short conversational text, which is exactly what this app handles. A transformer model would be more accurate in edge cases, but the added weight and latency are not worth it here.

**How emotion mapping works:**
The app gets a VADER compound score and runs it through threshold checks to assign one of 6 classes. Surprise is handled separately with keyword detection because VADER's score does not reliably distinguish "this is bad" from "I can't believe this happened." Intensity then scales the voice params between the neutral baseline and the target profile.

**How voice parameters are mapped:**

| Emotion | Rate | Volume | Pitch | Why |
|---|---|---|---|---|
| Joyful | 195 wpm | 1.00 | 1.18x | Fast, loud, high — sounds genuinely excited |
| Positive | 170 wpm | 0.90 | 1.09x | Slightly warmer than baseline |
| Neutral | 150 wpm | 0.80 | 1.00x | Normal conversational pace |
| Sad | 115 wpm | 0.65 | 0.91x | Slow, soft, low energy |
| Frustrated | 180 wpm | 0.98 | 0.87x | Fast and forceful but pitch drops, sounds tense |
| Surprised | 185 wpm | 0.95 | 1.13x | Quick and high, like a genuine reaction |

**Why pyttsx3 as the default:**
No API key, no internet, and rate and volume are directly settable as properties. If you want a more natural voice, switch to `--backend gtts` which uses Google's TTS. The tradeoff is it requires internet and you lose the ability to set voice parameters directly, so all modulation goes through pydub post-processing.

## Supported Emotions

- Joyful 😄
- Positive 🙂
- Neutral 😐
- Sad 😢
- Frustrated 😤
- Surprised 😲

## Tech Stack

- **Backend**: Flask
- **Emotion Detection**: VADER sentiment analysis
- **TTS Engine**: pyttsx3 (offline) / gTTS (online)
- **Audio Processing**: pydub + ffmpeg
- **Frontend**: HTML, CSS, JavaScript (no framework)

## Files

- `empathy_engine/emotion_detector.py` - VADER scoring and emotion classification
- `empathy_engine/voice_modulator.py` - maps emotion and intensity to voice params
- `empathy_engine/tts_engine.py` - handles synthesis and pydub pitch processing
- `app.py` - Flask server and API routes
- `main.py` - CLI entry point
- `templates/index.html` - web UI
- `requirements.txt` - dependencies

## Notes

Built this to explore whether simple sentiment analysis is actually enough to make TTS sound more human. Turns out, even basic emotion rules make a noticeable difference. The speech is not perfect, but "I am so excited!" genuinely sounds different from "I am so tired" — which was the whole point.

Future ideas:
- Better emotion detection with a fine-tuned model
- More precise pitch control using something like Praat or a proper prosody engine
- Support for multiple languages
- A way to blend emotions for mixed-sentiment sentences

## License

MIT
