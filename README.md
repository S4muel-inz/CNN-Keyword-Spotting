# CNN Keyword Spotting — "Hey Perry"

## Overview

This project implements a Convolutional Neural Network (CNN) for keyword spotting (KWS) designed to detect the wake word:

**"Hey Perry"**

The goal is achieving **high accuracy** while using **minimal hardware resources**, enabling real-time execution on low-power devices.

The project uses **TensorFlow / Keras**.
Feel free to reuse the model, dataset pipeline, or training strategy.

---

## Project Goals

* Lightweight wake-word detection
* High accuracy under hardware constraints
* Robust performance across speakers
* Edge AI deployment readiness

---

## Dataset

The model was trained using three classes:

| Class | Description             | Samples |
| ----- | ----------------------- | ------- |
| 0     | Background noise        | 16,278  |
| 1     | Wake word ("Hey Perry") | 7,974   |
| 2     | Hard negatives          | 954     |

**Total samples:** 25,206

---

## Input Representation

Audio preprocessing:

* Sample rate: **16 kHz**
* Duration: **3 seconds**
* Features: **MFCC**
* Input tensor:

```
[13, 94, 3]
```

Channels:

* MFCC
* Delta
* Delta-Delta

---

## Data Augmentation

### Audio Augmentation

* Time stretching
* Pitch shifting

### Spectrogram Augmentation

* Frequency masking
* Time masking

### Dataset Strategy

* Wake word augmentation
* Hard negative augmentation
* Background diversity

---

## Model Architecture

Below is the CNN architecture used in this project:

![Model Architecture](CNN_keyword_spotting\CNN_Keyword-Spotting\docs\model_architecture.png)


Total parameters: **46,627**

The architecture is optimized using:

* Depthwise convolutions
* Batch normalization
* Global average pooling
* Minimal dense layers

---

## Training

Training pipeline used:

```python
import tensorflow as tf
from sklearn.model_selection import train_test_split

# Split dataset
X_train, X_validation, y_train, y_validation = train_test_split(
    X, Y,
    test_size=0.2,
    random_state=42
)

# Class imbalance handling
custom_weights = {
    0: 1.0,   # background
    1: 3.0,   # wake word
    2: 12.0   # hard negatives
}

# Train model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_validation, y_validation),
    epochs=30,
    batch_size=32,
    class_weight=custom_weights,
    verbose=1
)

model.save("cnn_Hey_Perry_v0.keras")
print("The Model is trained!!!")
```

---

## Results

Evaluation performed using both seen and unseen speakers:

| Scenario                                | Accuracy |
| --------------------------------------- | -------- |
| Author voice (~2000 samples in dataset) | **~96%**  |
| Unseen voices                           | **~90%** |

### Observations

* Higher performance on trained speaker is expected.
* Model generalizes well despite small parameter count.
* Performance gap suggests improvement potential via multi-speaker expansion.

---

## Installation

```bash
pip install tensorflow librosa numpy scikit-learn tqdm
```

---

## Usage

### Train

```bash
python train.py
```

### Load Model

```python
import tensorflow as tf

model = tf.keras.models.load_model("cnn_Hey_Perry_v0.keras")
```

---

## Applications

* Offline voice assistants
* Smart home control
* Robotics wake-word activation
* Embedded AI systems
* Edge speech interfaces

---

## Future Improvements

* TensorFlow Lite quantization
* Streaming inference
* Microcontroller deployment
* Larger speaker diversity
* False trigger reduction

---

## License

Free for research, experimentation, and deployment.

