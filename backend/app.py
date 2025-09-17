# backend/app.py
import base64
import io
import os
import sys
import logging
import numpy as np
import soundfile as sf
from flask import Flask, send_from_directory
from flask_socketio import SocketIO, emit
import librosa
import yaml

# logging
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format='[%(levelname)s] %(message)s')
logger = logging.getLogger("beatfit-backend")

# load config
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

HOST = cfg.get("host", "0.0.0.0")
PORT = cfg.get("port", 5050)
SR = cfg.get("sample_rate", 44100)
MIDI_THRESHOLD = cfg.get("midi_intensity_threshold", 0.02)

# import model wrapper (after config)
from model import ModelWrapper

app = Flask(__name__, static_folder='../frontend')
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')

model = ModelWrapper()

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@socketio.on('connect')
def handle_connect():
    logger.info('Client connected')

@socketio.on('disconnect')
def handle_disconnect():
    logger.info('Client disconnected')

@socketio.on('audio_chunk')
def handle_audio_chunk(payload):
    try:
        b64 = payload.get('data')
        if not b64:
            emit('error', {'msg': 'No data'})
            return

        audio_bytes = base64.b64decode(b64)
        # Attempt to decode with soundfile first
        try:
            data, sr = sf.read(io.BytesIO(audio_bytes), dtype='float32')
        except Exception:
            # fallback to librosa (works with webm/opus)
            data, sr = librosa.load(io.BytesIO(audio_bytes), sr=SR, mono=True)

        if data is None or len(data) == 0:
            emit('error', {'msg': 'Empty audio'})
            return

        # ensure mono
        if getattr(data, "ndim", 0) > 1:
            data = np.mean(data, axis=1)

        # normalize
        maxv = np.max(np.abs(data)) if np.max(np.abs(data)) > 0 else 1.0
        data = data / maxv

        # compute features
        bpm, beats = librosa.beat.beat_track(y=data, sr=sr)
        rms = float(librosa.feature.rms(y=data).mean())
        tempo_confidence = float(len(beats) / (len(data) / sr) * 60) if len(beats) > 0 else 0.0

        # mel spectrogram
        mel_spec = librosa.feature.melspectrogram(y=data, sr=sr, n_mels=cfg.get("n_mels", 64))
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)
        # pad/truncate frames to cfg.max_frames
        mf = cfg.get("max_frames", 128)
        if log_mel.shape[1] < mf:
            pad = mf - log_mel.shape[1]
            log_mel = np.pad(log_mel, ((0,0),(0,pad)), mode='constant', constant_values=(log_mel.min(),))
        else:
            log_mel = log_mel[:, :mf]

        # ML inference
        try:
            preds = model.predict(log_mel)  # expects (n_mels, frames) or (1,...)
        except Exception as e:
            logger.exception("Model prediction failed")
            preds = {'bpm_pred': None, 'intensity_pred': None, 'pattern_pred': None}

        bpm_final = preds.get('bpm_pred') if preds.get('bpm_pred') is not None else float(bpm)
        intensity_final = preds.get('intensity_pred') if preds.get('intensity_pred') is not None else float(rms)
        pattern_final = preds.get('pattern_pred') if preds.get('pattern_pred') is not None else ('regular' if tempo_confidence > 0.5 else 'irregular')

        # emit analysis
        emit('analysis', {
            'bpm': float(bpm_final),
            'rms': float(intensity_final),
            'pattern': str(pattern_final),
            'librosa_bpm': float(bpm),
            'tempo_confidence': float(tempo_confidence)
        })

        # optionally generate midi if intense enough
        if float(intensity_final) >= MIDI_THRESHOLD:
            try:
                midi_b64 = model.generate_midi(bpm=float(bpm_final), intensity=float(intensity_final), pattern=pattern_final)
                emit('midi_generated', {'midi_b64': midi_b64})
            except Exception as e:
                logger.exception("MIDI generation failed")
    except Exception as e:
        logger.exception("audio_chunk handler failed")
        emit('error', {'msg': str(e)})

if __name__ == '__main__':
    logger.info(f"Starting BeatFit backend on {HOST}:{PORT}")
    socketio.run(app, host=HOST, port=PORT)
