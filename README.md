# BeatFitAI

A project for musical audio analysis, capable of predicting **BPM**, **intensity**, and **rhythmic patterns** from `.wav` files using a Keras-trained Deep Learning model.

---

## Project Structure

beatfitAI/
├── backend/
│ ├── app.py              # Backend API
│ ├── infer.py            # Model inference script
│ ├── model.py            # Model definition (training)
│ ├── models/
│ │ └── bpm_intensity_pattern.h5 # Trained model
│ ├── requirements.txt    # Python dependencies
│ ├── train.py            # Model training script
│ └── test_clip.wav       # Audio example
├── frontend/
│ ├── app.js              # Frontend logic
│ └── index.html          # Web interface
├── samples/              # Audio or data examples
├── README.md
└── run.sh                # Execution script

---

## Requirements

- Python 3.11+
- Python libraries (install with pip):

```bash
pip install -r backend/requirements.txt
Example of main dependencies:

numpy

keras

tensorflow

soundfile

librosa

flask (if the API is used)

Usage
Inference with an Audio File
Place a .wav file in the backend/ folder.

Run the inference script:

Bash

cd backend
python infer.py
Expected output:

Makefile

BPM: 73.58
Intensity: 0.08
Pattern: [0.09, 0.52, 0.37]
Model Training
If you want to train or update the model:

Bash

cd backend
python train.py
Note: This requires audio datasets and may need parameter adjustments in config.yaml.

Model Structure
Input: A .wav audio file, normalized and adjusted to 16,000 samples.

Outputs:

BPM (beats per minute)

Intensity (0 to 1)

Pattern (a vector representing rhythmic patterns)

Frontend
The basic web interface is in the frontend/ folder:

index.html for the page structure

app.js for interactivity logic and communication with the backend

Full Execution
Run the project with the run.sh script:

Bash

./run.sh
This starts the backend and, if configured, the frontend.


## Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you would like to change.

## License

[MIT](LICENSE)

---

Made with ❤️ by [henrique99sl](https://github.com/henrique99sl)