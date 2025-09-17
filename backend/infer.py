from keras.models import load_model
import numpy as np
import soundfile as sf
import librosa

# ===== Carregar modelo =====
model = load_model("models/bpm_intensity_pattern.h5", compile=False)

# ===== Carregar áudio =====
audio_path = "test_clip.wav"
audio, sr = sf.read(audio_path)

# Normalizar áudio para -1 a 1
if audio.dtype != np.float32 and audio.dtype != np.float64:
    audio = audio / np.max(np.abs(audio))

# Garantir duração fixa (ex: 1s a 16kHz)
target_length = 16000
if len(audio) > target_length:
    audio = audio[:target_length]
elif len(audio) < target_length:
    audio = np.pad(audio, (0, target_length - len(audio)))

# ===== Gerar Mel-spectrograma =====
n_mels = 64
n_fft = 512
hop_length = 160

S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
S_db = librosa.power_to_db(S, ref=np.max)

# Ajustar para 128 frames (cortar ou completar)
if S_db.shape[1] > 128:
    S_db = S_db[:, :128]
elif S_db.shape[1] < 128:
    S_db = np.pad(S_db, ((0, 0), (0, 128 - S_db.shape[1])))

# Adicionar dimensão de batch e canal
x_test = np.expand_dims(S_db, axis=(0, -1))  # shape: (1, 64, 128, 1)

# ===== Previsão =====
preds = model.predict(x_test)

# Separar saídas do modelo
if isinstance(preds, list) or isinstance(preds, tuple):
    bpm_pred, intensity_pred, pattern_pred = preds
else:
    bpm_pred = preds
    intensity_pred = intensity_pred = pattern_pred = None

# ===== Resultados =====
print("BPM:", bpm_pred[0])
if intensity_pred is not None:
    print("Intensity:", intensity_pred[0])
if pattern_pred is not None:
    print("Pattern:", pattern_pred[0])
