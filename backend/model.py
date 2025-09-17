# backend/model.py
import os
import io
import base64
import numpy as np
import pretty_midi
import yaml
import tensorflow as tf

# load config
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

MODEL_PATH = cfg.get("model_path", "models/bpm_intensity_pattern.h5")
N_MELS = cfg.get("n_mels", 64)
FRAMES = cfg.get("max_frames", 128)

class ModelWrapper:
    def __init__(self):
        self.model = None
        if os.path.exists(MODEL_PATH):
            try:
                self.model = tf.keras.models.load_model(MODEL_PATH)
                print("Loaded ML model:", MODEL_PATH)
            except Exception as e:
                print("Failed to load model:", e)
                self.model = None
        else:
            print("No ML model found at", MODEL_PATH, "- using heuristic fallback.")

    def predict(self, log_mel):
        """
        Accepts log_mel array shape (1, n_mels, frames) or (n_mels, frames)
        Returns dict with bpm_pred (float or None), intensity_pred, pattern_pred (string)
        """
        arr = np.array(log_mel)
        if arr.ndim == 2:
            arr = arr[np.newaxis, ..., np.newaxis]
        elif arr.ndim == 3:
            arr = arr[..., np.newaxis]  # ensure channel dim
        # ensure shape (1, n_mels, frames, 1)
        if self.model is not None:
            try:
                out = self.model.predict(arr, verbose=0)
                bpm_pred = float(out[0].flatten()[0])
                intensity_pred = float(out[1].flatten()[0])
                pattern_idx = int(np.argmax(out[2], axis=1)[0])
                pattern_map = {0: 'regular', 1: 'short', 2: 'irregular'}
                return {'bpm_pred': bpm_pred, 'intensity_pred': intensity_pred, 'pattern_pred': pattern_map.get(pattern_idx, 'regular')}
            except Exception as e:
                print("Model inference failed:", e)
        # fallback heuristics:
        mean_energy = float(np.mean(arr))
        n_frames = arr.shape[2]
        intensity_pred = float(np.exp(mean_energy/10.0)) * 0.01
        pattern_pred = 'regular' if n_frames > 20 else 'short'
        return {'bpm_pred': None, 'intensity_pred': intensity_pred, 'pattern_pred': pattern_pred}

    def generate_midi(self, bpm=120.0, intensity=0.05, pattern='regular', bars=2):
        """
        Generate a MIDI sequence (base64) depending on bpm/intensity/pattern.
        Uses pretty_midi to create melodic + drums.
        """
        pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        beat_duration = 60.0 / bpm

        # Drums instrument
        drum = pretty_midi.Instrument(program=0, is_drum=True)
        # Kick/snare/hihat mapping (General MIDI)
        KICK = 36; SNARE = 38; HAT = 42

        for bar in range(bars):
            for i in range(4):  # quarter notes
                t = (bar*4 + i) * beat_duration
                # Kick always on the beat
                drum.notes.append(pretty_midi.Note(velocity=int(80 + intensity*100), pitch=KICK, start=t, end=t+0.06))
                # Snare on 2 and 4 for regular
                if pattern == 'regular':
                    if i % 2 == 1:
                        drum.notes.append(pretty_midi.Note(velocity=int(60 + intensity*80), pitch=SNARE, start=t+0.01, end=t+0.14))
                    # hats 8th
                    for j in range(2):
                        tt = t + j*(beat_duration/2)
                        drum.notes.append(pretty_midi.Note(velocity=int(40 + intensity*70), pitch=HAT, start=tt, end=tt+0.04))
                elif pattern == 'short':
                    # sparser snare
                    if i % 4 == 2:
                        drum.notes.append(pretty_midi.Note(velocity=int(60 + intensity*70), pitch=SNARE, start=t+0.01, end=t+0.12))
                    if np.random.rand() < 0.4:
                        drum.notes.append(pretty_midi.Note(velocity=int(40 + intensity*60), pitch=HAT, start=t, end=t+0.03))
                else:  # irregular
                    if np.random.rand() < 0.6:
                        drum.notes.append(pretty_midi.Note(velocity=int(60 + intensity*70), pitch=SNARE, start=t + np.random.rand()*0.2, end=t+0.18))
                    if np.random.rand() < 0.7:
                        drum.notes.append(pretty_midi.Note(velocity=int(30 + intensity*60), pitch=HAT, start=t + np.random.rand()*0.4, end=t+0.05))

        pm.instruments.append(drum)

        # Add a simple bass / melody depending on intensity:
        piano = pretty_midi.Instrument(program=0)  # acoustic grand
        base_pitch = 48  # C3
        for bar in range(bars):
            for i in range(4):
                t = (bar*4 + i) * beat_duration
                # note length: quarter or longer depending on intensity
                dur = 0.9*beat_duration if intensity > 0.05 else 0.5*beat_duration
                pitch = base_pitch + (i % 4) + (0 if pattern=='regular' else (1 if np.random.rand()>0.5 else 0))
                vel = int(50 + intensity*100)
                note = pretty_midi.Note(velocity=vel, pitch=pitch, start=t, end=t+dur)
                piano.notes.append(note)

        pm.instruments.append(piano)

        # write to buffer and return base64
        buf = io.BytesIO()
        pm.write(buf)
        buf.seek(0)
        midi_b = buf.read()
        return base64.b64encode(midi_b).decode('ascii')
