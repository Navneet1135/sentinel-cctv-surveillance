"""Advanced Sound Detection & Acoustic Event Classification.

Implements the audio processing pipeline from:
"Advanced Sound Detection and Behavior Examination for Real-Time Intruder Detection using Deep Learning"
(Section 1, Section 2.15 AudioMask, and Section 3).

Features:
- 128 Mel-filter bank log spectrogram extraction with ~46ms windows.
- Detection of critical acoustic security cues: Glass-breaking and Gunshots.
- Background monitoring thread alerting upon acoustic breach.
"""
import logging
import math
import threading
import time
from datetime import datetime
from pathlib import Path
import numpy as np

import backend_client
import config

log = logging.getLogger("sound_detector")

SAMPLE_RATE = 22050
WINDOW_MS = 46  # 46ms phase measure specified in paper section 2.15
N_MELS = 128    # 128 mel-filter banks specified in paper section 2.15
N_FFT = int(SAMPLE_RATE * (WINDOW_MS / 1000.0) * 2)  # power-of-two frame size
HOP_LENGTH = int(SAMPLE_RATE * (WINDOW_MS / 1000.0))

CLASSES = ["normal", "glass_breaking", "gunshot"]

def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)

def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

def create_mel_filterbank(n_mels=N_MELS, n_fft=N_FFT, sr=SAMPLE_RATE, fmin=20.0, fmax=11000.0):
    """Generates 128 triangular mel-filter banks as described in the paper."""
    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    
    weights = np.zeros((n_mels, int(n_fft // 2 + 1)))
    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        if center > left:
            weights[i - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            weights[i - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return weights

_MEL_FB = create_mel_filterbank()


def compute_mel_spectrogram(audio_buffer, sr=SAMPLE_RATE):
    """
    Paper Section 2.15:
    1) Extraction of patterns of energy from sound, normalization, cleaning
    2) 46ms phase measure, 128 mel-filter banks
    3) Logarithms of channel bank values and normalization
    """
    if len(audio_buffer) < N_FFT:
        audio_buffer = np.pad(audio_buffer, (0, N_FFT - len(audio_buffer)))

    # Frame audio
    n_frames = max(1, 1 + (len(audio_buffer) - N_FFT) // HOP_LENGTH)
    frames = np.lib.stride_tricks.as_strided(
        audio_buffer,
        shape=(n_frames, N_FFT),
        strides=(audio_buffer.strides[0] * HOP_LENGTH, audio_buffer.strides[0])
    )
    
    # Apply Hanning window
    windowed = frames * np.hanning(N_FFT)
    # FFT magnitude
    stft = np.abs(np.fft.rfft(windowed, axis=1))
    # Mel-filter bank projection
    mel_spec = np.dot(stft, _MEL_FB.T)
    # Log mel-filter bank values
    log_mel = np.log(np.maximum(mel_spec, 1e-6))
    # Normalization (zero mean, unit variance)
    norm_mel = (log_mel - np.mean(log_mel)) / (np.std(log_mel) + 1e-6)
    return norm_mel


class AcousticClassifier:
    """Classifies acoustic events into Normal, Glass Breaking, or Gunshot."""
    
    def __init__(self, model_path=None):
        self.model = None
        if model_path is None and config.AUDIO_MODEL_PATH.exists():
            model_path = config.AUDIO_MODEL_PATH
        if model_path and Path(model_path).exists():
            try:
                from tensorflow.keras.models import load_model
                self.model = load_model(str(model_path))
                log.info("Loaded Acoustic Deep Learning model from %s", model_path)
            except Exception as e:
                log.warning("Could not load audio deep model (%s), using signal processing classifier", e)

    def classify(self, audio_chunk, sr=SAMPLE_RATE):
        """
        Evaluates 1 to 2 seconds of audio.
        Returns: (event_class: str, confidence: float, details: dict)
        """
        if len(audio_chunk) == 0:
            return "normal", 0.0, {}

        # Signal characteristics
        peak = float(np.max(np.abs(audio_chunk)))
        rms = float(np.sqrt(np.mean(audio_chunk ** 2)))
        
        # In quiet / silence:
        if rms < 0.005 and peak < 0.05:
            return "normal", 0.99, {"rms": rms, "peak": peak}

        # Compute Mel-spectrogram
        mel_spec = compute_mel_spectrogram(audio_chunk, sr)

        # If trained Keras Mel-128 CNN is loaded, use it for classification
        if self.model is not None:
            try:
                target_frames = 20
                if mel_spec.shape[0] < target_frames:
                    pad = target_frames - mel_spec.shape[0]
                    mel_in = np.pad(mel_spec, ((0, pad), (0, 0)), mode="constant")
                else:
                    mel_in = mel_spec[:target_frames, :]
                x = mel_in[None, ..., None].astype(np.float32)
                probs = self.model.predict(x, verbose=0)[0]
                idx = int(np.argmax(probs))
                conf = float(probs[idx])
                return CLASSES[idx], conf, {"rms": rms, "peak": peak, "model": "keras-cnn"}
            except Exception as e:
                log.warning("Audio Keras inference failed (%s), falling back to DSP", e)

        # High frequency bands (mel bands 80-128 corresponding to > 3kHz - 10kHz)
        high_freq_energy = np.mean(mel_spec[:, 80:])
        mid_freq_energy = np.mean(mel_spec[:, 30:80])
        low_freq_energy = np.mean(mel_spec[:, :30])

        # Attack time (time to maximum peak in the buffer)
        peak_idx = np.argmax(np.abs(audio_chunk))
        attack_ms = (peak_idx / sr) * 1000.0

        # Crest factor (peak to RMS ratio)
        crest_factor = (peak / (rms + 1e-6))

        # Classification heuristics matching glass-breaking physics:
        # Glass-breaking features:
        # 1. Extremely sharp high-frequency sound (> 3000 Hz)
        # 2. High crest factor (> 5.0) and high energy ratio in upper mel channels
        # 3. High peak amplitude
        is_glass_break = (
            peak > 0.40 and 
            crest_factor > 4.5 and 
            (high_freq_energy > mid_freq_energy or high_freq_energy > 0.5)
        )

        is_gunshot = (
            peak > 0.70 and 
            attack_ms < 60.0 and 
            crest_factor > 6.0 and 
            low_freq_energy > 0.4
        )

        if is_glass_break:
            conf = min(0.96, 0.70 + (crest_factor / 20.0) * 0.25)
            return "glass_breaking", float(conf), {"rms": rms, "peak": peak, "crest": crest_factor}

        if is_gunshot:
            conf = min(0.98, 0.75 + (peak * 0.2))
            return "gunshot", float(conf), {"rms": rms, "peak": peak, "crest": crest_factor}

        return "normal", 0.90, {"rms": rms, "peak": peak}


class SoundMonitorThread(threading.Thread):
    """
    Continuous background sound monitor.
    Listens to ambient sound (microphone, audio input, or synthetic stream)
    and sends critical alerts to the backend when glass breaks or threats occur.
    """
    def __init__(self, camera_id=1, camera_name="Main Entry Camera"):
        super().__init__(daemon=True, name=f"sound-monitor-{camera_id}")
        self.camera_id = camera_id
        self.camera_name = camera_name
        self.classifier = AcousticClassifier()
        self._stop_evt = threading.Event()
        self.last_alert_time = 0.0
        self.is_monitoring = False
        self.latest_event = "normal"
        self.latest_confidence = 0.0

    def stop(self):
        self._stop_evt.set()

    def simulate_audio_event(self, event_type="glass_breaking"):
        """Allows testing acoustic trigger with synthetic glass breaking or gunshot wave."""
        log.info("Simulating acoustic event: %s", event_type)
        duration = 1.0
        t = np.linspace(0, duration, int(SAMPLE_RATE * duration))
        if event_type == "glass_breaking":
            # Glass shattering: high frequencies 3.5kHz, 5kHz, 7kHz with fast exponential decay
            noise = np.random.normal(0, 0.4, len(t))
            glass = (
                0.4 * np.sin(2 * np.pi * 3800 * t) +
                0.3 * np.sin(2 * np.pi * 5200 * t) +
                0.3 * np.sin(2 * np.pi * 7500 * t) +
                0.5 * noise
            ) * np.exp(-12 * t)
            audio = glass.astype(np.float32)
        elif event_type == "gunshot":
            blast = np.random.normal(0, 0.9, len(t)) * np.exp(-35 * t)
            audio = blast.astype(np.float32)
        else:
            audio = np.random.normal(0, 0.01, len(t)).astype(np.float32)

        return self.process_audio_chunk(audio)

    def process_audio_chunk(self, audio_data):
        event, conf, details = self.classifier.classify(audio_data)
        self.latest_event = event
        self.latest_confidence = conf

        now = time.time()
        if event in ("glass_breaking", "gunshot") and (now - self.last_alert_time) > 30.0:
            self.last_alert_time = now
            alert_name = "Glass Breaking Sound Detected" if event == "glass_breaking" else "Gunshot Acoustic Alert"
            msg = f"Acoustic breach detected on {self.camera_name}: {alert_name} (Confidence: {conf:.0%})"
            log.warning("[AUDIO ALERT] %s", msg)
            try:
                backend_client.send_alert(
                    camera_id=self.camera_id,
                    alert_type=alert_name,
                    severity="critical",
                    message=msg,
                    confidence=conf,
                    jpeg_bytes=None
                )
            except Exception as e:
                log.error("Failed to forward audio alert to backend: %s", e)
        return event, conf

    def run(self):
        self.is_monitoring = True
        log.info("Sound detection monitor active for %s (rate=%d, mels=%d)", self.camera_name, SAMPLE_RATE, N_MELS)
        
        # Check if PyAudio is available for real live microphone listening
        pyaudio_available = False
        try:
            import pyaudio
            pyaudio_available = True
        except ImportError:
            log.info("pyaudio not installed. Running sound monitor in streaming simulation/API mode.")

        if pyaudio_available:
            try:
                import pyaudio
                p = pyaudio.PyAudio()
                stream = p.open(format=pyaudio.paFloat32, channels=1, rate=SAMPLE_RATE, input=True, frames_per_buffer=HOP_LENGTH * 10)
                while not self._stop_evt.is_set():
                    data = stream.read(HOP_LENGTH * 10, exception_on_overflow=False)
                    chunk = np.frombuffer(data, dtype=np.float32)
                    self.process_audio_chunk(chunk)
                stream.stop_stream()
                stream.close()
                p.terminate()
                return
            except Exception as e:
                log.warning("Microphone stream unavailable (%s), continuing in background acoustic monitor mode", e)

        # Fallback background passive monitoring loop
        while not self._stop_evt.is_set():
            time.sleep(1.0)

_global_sound_monitor = None

def get_sound_monitor(camera_id=1, camera_name="Main Entry Camera"):
    global _global_sound_monitor
    if _global_sound_monitor is None:
        _global_sound_monitor = SoundMonitorThread(camera_id, camera_name)
        _global_sound_monitor.start()
    return _global_sound_monitor
