# backend/train.py
import os
import math
import random
import numpy as np
import librosa
import soundfile as sf
import tensorflow as tf
from tensorflow.keras import layers, models
import yaml

# Load config
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

SR = cfg.get("sample_rate", 44100)
N_MELS = cfg.get("n_mels", 64)
FRAMES = cfg.get("max_frames", 128)
MODEL_PATH = cfg.get("model_path", "models/bpm_intensity_pattern.h5")

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

def build_model(n_mels=N_MELS, frames=FRAMES, n_patterns=3):
    inp = layers.Input(shape=(n_mels, frames, 1))
    x = layers.Conv2D(32, (3,3), activation='relu', padding='same')(inp)
    x = layers.MaxPool2D((2,2))(x)
    x = layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
    x = layers.GlobalAveragePooling2D()(x)
    dense = layers.Dense(128, activation='relu')(x)
    bpm_out = layers.Dense(1, name='bpm')(dense)
    intensity_out = layers.Dense(1, name='intensity')(dense)
    pattern_out = layers.Dense(n_patterns, activation='softmax', name='pattern')(dense)  # CORRIGIDO
    model = models.Model(inputs=inp, outputs=[bpm_out, intensity_out, pattern_out])
    model.compile(
        optimizer='adam',
        loss={'bpm': 'mse', 'intensity': 'mse', 'pattern': 'categorical_crossentropy'}
    )
    return model

# Safe audio addition to avoid broadcasting errors
def safe_add(audio, start_idx, sig):
    end_idx = min(start_idx + len(sig), len(audio))
    if start_idx < len(audio) and end_idx > start_idx:
        audio[start_idx:end_idx] += sig[:end_idx - start_idx]

# Synthetic dataset generator
def synth_clip(bpm, intensity, pattern, duration=4.0, sr=SR):
    t = np.linspace(0, duration, int(sr*duration), endpoint=False)
    audio = np.zeros_like(t)
    beat_interval = 60.0 / bpm

    def add_kick(start, amp):
        idx = int(start*sr)
        length = int(0.08*sr)
        freqs = 60 * np.exp(-np.linspace(0,1,length)*3)
        env = np.linspace(1.0, 0.01, length)
        sig = np.sin(2*np.pi*freqs*np.arange(length)/sr) * env * amp
        safe_add(audio, idx, sig)

    def add_hat(start, amp):
        idx = int(start*sr)
        length = int(0.02*sr)
        noise = np.random.randn(length) * amp
        env = np.linspace(1.0, 0.01, length)
        safe_add(audio, idx, noise * env)

    def add_snare(start, amp):
        idx = int(start*sr)
        length = int(0.06*sr)
        noise = np.random.randn(length) * amp
        env = np.linspace(1.0, 0.01, length)
        safe_add(audio, idx, noise * env)

    n_beats = int(math.ceil(duration / beat_interval))
    for i in range(n_beats):
        start = i * beat_interval
        add_kick(start, intensity*0.8)
        if pattern == "regular":
            if i % 2 == 1:
                add_snare(start, intensity*0.6)
            for j in range(2):
                add_hat(start + j*(beat_interval/2), intensity*0.3)
        elif pattern == "short":
            if i % 4 == 2:
                add_snare(start, intensity*0.4)
            if random.random() < 0.5:
                add_hat(start, intensity*0.25)
        else:
            if random.random() < 0.6:
                add_snare(start + random.uniform(0, beat_interval/2), intensity*0.5)
            if random.random() < 0.7:
                add_hat(start + random.uniform(0, beat_interval), intensity*0.2)

    if np.max(np.abs(audio)) > 0:
        audio = audio / (np.max(np.abs(audio)) + 1e-9)
    audio = audio + 0.02*np.convolve(audio, np.ones(200)/200, mode='same')
    audio = np.clip(audio, -1.0, 1.0)
    return audio

def extract_log_mel(y, sr=SR, n_mels=N_MELS, frames=FRAMES):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    logS = librosa.power_to_db(S, ref=np.max)
    if logS.shape[1] < frames:
        pad_width = frames - logS.shape[1]
        logS = np.pad(logS, ((0,0),(0,pad_width)), mode='constant', constant_values=logS.min())
    else:
        logS = logS[:, :frames]
    return logS

def make_dataset(n_samples=2000):
    xs, bpm_labels, int_labels, pattern_labels = [], [], [], []
    patterns = ["regular", "short", "irregular"]
    for _ in range(n_samples):
        bpm = random.choice([70, 80, 90, 100, 110, 120, 130, 140])
        intensity = random.uniform(0.01, 0.12)
        pattern = random.choice(patterns)
        y = synth_clip(bpm=bpm, intensity=intensity, pattern=pattern)
        log_mel = extract_log_mel(y)
        xs.append(log_mel)
        bpm_labels.append(bpm)
        int_labels.append(intensity)
        pattern_labels.append(patterns.index(pattern))
    xs = np.array(xs)[..., np.newaxis].astype('float32')
    bpm_labels = np.array(bpm_labels).astype('float32')
    int_labels = np.array(int_labels).astype('float32')
    pattern_onehot = tf.keras.utils.to_categorical(pattern_labels, num_classes=3)
    return xs, {'bpm': bpm_labels, 'intensity': int_labels, 'pattern': pattern_onehot}

if __name__ == "__main__":
    print("Generating synthetic dataset...")
    X, Y = make_dataset(n_samples=1200)

    idx = np.arange(X.shape[0])
    np.random.shuffle(idx)
    X, Y = X[idx], {k: v[idx] for k, v in Y.items()}

    split = int(0.85 * X.shape[0])
    X_tr, X_val = X[:split], X[split:]
    Y_tr = {k: v[:split] for k, v in Y.items()}
    Y_val = {k: v[split:] for k, v in Y.items()}

    model = build_model()
    print(model.summary())

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=3)
    ]

    history = model.fit(
        X_tr, [Y_tr['bpm'], Y_tr['intensity'], Y_tr['pattern']],
        validation_data=(X_val, [Y_val['bpm'], Y_val['intensity'], Y_val['pattern']]),
        epochs=50, batch_size=32, callbacks=callbacks
    )

    print("Saving model to", MODEL_PATH)
    model.save(MODEL_PATH)
    print("Done.")
