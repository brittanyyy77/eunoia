import asyncio
import io
import logging
import numpy as np

logger = logging.getLogger(__name__)


class EmotionAnalyzer:
    """Voice emotion analysis from audio features.
    
    v3 upgrade: expanded acoustic features for better emotion detection.
    
    Features extracted:
    - Mean pitch & pitch variation (F0 from piptrack)
    - Pitch contour direction (rising = question/excitement, falling = statement/sadness)
    - RMS energy & energy variation
    - Zero crossing rate (correlates with speech rate)
    - Speech rate change (acceleration/deceleration within utterance)
    - Spectral centroid (brightness of voice)
    - Breathiness estimate (spectral rolloff ratio — higher = more breathy/tired)
    - Pause ratio (silence proportion — more pauses = hesitant/anxious)
    
    Classification uses weighted scoring across all features.
    """

    EMOTIONS = ["neutral", "happy", "sad", "angry", "anxious", "tender", "tired"]

    def __init__(self):
        self.sample_rate = 16000

    async def analyze(self, audio_bytes: bytes) -> dict:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._analyze_sync, audio_bytes)

    def _analyze_sync(self, audio_bytes: bytes) -> dict:
        try:
            import librosa
            audio_data = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
            audio_data /= 32768.0

            if len(audio_data) < self.sample_rate * 0.5:
                return {"emotion": "neutral", "confidence": 0.5, "features": {}}

            # --- Core features ---
            pitches, magnitudes = librosa.piptrack(y=audio_data, sr=self.sample_rate)
            pitch_values = pitches[magnitudes > np.median(magnitudes)]
            mean_pitch = float(np.mean(pitch_values)) if len(pitch_values) > 0 else 200.0
            pitch_std = float(np.std(pitch_values)) if len(pitch_values) > 0 else 0.0

            rms = librosa.feature.rms(y=audio_data)[0]
            mean_energy = float(np.mean(rms))
            energy_std = float(np.std(rms))

            zcr = librosa.feature.zero_crossing_rate(audio_data)[0]
            mean_zcr = float(np.mean(zcr))

            spectral_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=self.sample_rate)[0]
            mean_centroid = float(np.mean(spectral_centroid))

            # --- New v3 features ---

            # Pitch contour direction: compare first half vs second half pitch
            # Rising = excitement/question, falling = sadness/statement
            pitch_contour = 0.0
            if len(pitch_values) > 10:
                half = len(pitch_values) // 2
                first_half = np.mean(pitch_values[:half])
                second_half = np.mean(pitch_values[half:])
                if first_half > 0:
                    pitch_contour = float((second_half - first_half) / first_half)

            # Speech rate change: compare ZCR in first vs second half
            # Accelerating = anxious/excited, decelerating = tired/calming
            rate_change = 0.0
            if len(zcr) > 4:
                half = len(zcr) // 2
                first_rate = np.mean(zcr[:half])
                second_rate = np.mean(zcr[half:])
                if first_rate > 0:
                    rate_change = float((second_rate - first_rate) / first_rate)

            # Breathiness: spectral rolloff ratio
            # Higher rolloff percentage = more energy in high freqs = breathier voice
            rolloff = librosa.feature.spectral_rolloff(y=audio_data, sr=self.sample_rate, roll_percent=0.85)[0]
            mean_rolloff = float(np.mean(rolloff))
            breathiness = mean_rolloff / (self.sample_rate / 2) if self.sample_rate > 0 else 0.0

            # Pause ratio: proportion of near-silent frames
            silence_threshold = 0.01
            silent_frames = np.sum(rms < silence_threshold)
            pause_ratio = float(silent_frames / len(rms)) if len(rms) > 0 else 0.0

            features = {
                "mean_pitch": round(mean_pitch, 1),
                "pitch_variation": round(pitch_std, 1),
                "pitch_contour": round(pitch_contour, 3),
                "mean_energy": round(mean_energy, 4),
                "energy_variation": round(energy_std, 4),
                "speech_rate": round(mean_zcr, 4),
                "rate_change": round(rate_change, 3),
                "spectral_centroid": round(mean_centroid, 1),
                "breathiness": round(breathiness, 3),
                "pause_ratio": round(pause_ratio, 3),
            }

            emotion = self._classify(features)
            return emotion

        except Exception as e:
            logger.error(f"Emotion analysis error: {e}")
            return {"emotion": "neutral", "confidence": 0.5, "features": {}}

    def _classify(self, features: dict) -> dict:
        """Weighted scoring classification with v3 acoustic features."""
        pitch = features["mean_pitch"]
        pitch_var = features["pitch_variation"]
        pitch_contour = features["pitch_contour"]
        energy = features["mean_energy"]
        energy_var = features["energy_variation"]
        rate = features["speech_rate"]
        rate_change = features["rate_change"]
        breathiness = features["breathiness"]
        pause_ratio = features["pause_ratio"]

        scores = {e: 0.0 for e in self.EMOTIONS}
        scores["neutral"] = 0.25  # baseline

        # Happy: high pitch, high energy, high variation, rising contour, fast
        if pitch > 250 and energy > 0.05 and pitch_var > 50:
            scores["happy"] += 0.5
        if pitch_contour > 0.05:  # rising pitch
            scores["happy"] += 0.15
        if rate_change > 0.1:  # accelerating
            scores["happy"] += 0.1

        # Tender: high pitch, LOW energy, moderate variation, breathy
        if pitch > 250 and energy < 0.04 and pitch_var > 40:
            scores["tender"] += 0.5
        if breathiness > 0.4:  # breathy voice
            scores["tender"] += 0.2
        if pause_ratio > 0.3:  # lots of pauses = gentle/careful
            scores["tender"] += 0.1

        # Sad: low pitch, low energy, low variation, falling contour, slow, breathy
        if pitch < 180 and energy < 0.03 and pitch_var < 30:
            scores["sad"] += 0.5
        if pitch_contour < -0.05:  # falling pitch
            scores["sad"] += 0.15
        if rate_change < -0.1:  # decelerating
            scores["sad"] += 0.1
        if breathiness > 0.45:
            scores["sad"] += 0.1

        # Angry: high energy, high energy variation, fast rate
        if energy > 0.06 and rate > 0.1 and energy_var > 0.02:
            scores["angry"] += 0.5
        if pitch_var > 60:  # wild pitch swings
            scores["angry"] += 0.15
        if rate_change > 0.15:  # getting faster = escalating
            scores["angry"] += 0.1

        # Anxious: fast rate, moderate pitch variation, many pauses, accelerating
        if rate > 0.08 and pitch_var > 30 and energy < 0.05:
            scores["anxious"] += 0.4
        if pause_ratio > 0.25:  # frequent pauses = hesitant
            scores["anxious"] += 0.2
        if rate_change > 0.1:  # speeding up = nervous
            scores["anxious"] += 0.15

        # Tired: very low energy, slow rate, breathy, decelerating
        if energy < 0.02 and rate < 0.05:
            scores["tired"] += 0.5
        if breathiness > 0.5:  # very breathy
            scores["tired"] += 0.2
        if rate_change < -0.15:  # slowing down
            scores["tired"] += 0.15
        if pause_ratio > 0.35:  # long pauses
            scores["tired"] += 0.1

        top_emotion = max(scores, key=scores.get)
        confidence = min(scores[top_emotion] + 0.2, 1.0)

        return {
            "emotion": top_emotion,
            "confidence": round(confidence, 2),
            "features": features,
        }