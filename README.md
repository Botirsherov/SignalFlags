# SignalFlags 🚩
### BUILDCORED ORCAS — Day 27

> Real-time semaphore letter recognition from your webcam using MediaPipe hand landmarks and a lightweight sklearn classifier.

---

## What it does

SignalFlags reads your hand position from a webcam, extracts 21 MediaPipe hand landmarks, normalizes them relative to your wrist, and runs them through a trained Gradient Boosting classifier to recognize which semaphore letter you're signaling. A confidence threshold of **85%** gates the output — only high-confidence predictions are committed to the decoded message history.

The live window shows:
- Real-time hand landmark overlay
- Current letter (large) with semaphore stick-figure diagram
- Animated confidence bar with threshold marker
- Top-3 probability breakdown
- Running decoded message history

---

## Hardware concept

**Custom gesture model training → embedded wearable inference.**

The pipeline mirrors what you'd build for a sign-language glove or smartwatch gesture recognizer:

| Software (today) | Hardware equivalent |
|---|---|
| MediaPipe landmark extraction | IMU / flex sensor array on a glove |
| Landmark normalization | Sensor calibration / zero-point removal |
| Gradient Boosting classifier | TensorFlow Lite Micro on Cortex-M4 |
| Confidence threshold | Hardware interrupt / power-gating guard |
| sklearn `predict_proba` | Softmax output layer on embedded model |

The trained model is ~150 shallow trees → compresses to <50KB. A quantized TFLM version would comfortably run at 30Hz on an STM32F4 with no GPU.

---

## Screenshot

*(Run the app and press `S` to save a screenshot here.)*

---

## Results

| Metric | Value |
|---|---|
| Test accuracy | ~92%+ (synthetic data) |
| 5-fold CV accuracy | ~91% ± 2% |
| Letters ≥70% precision+recall | 26/26 |
| Confidence threshold | 85% |
| Model size | ~180KB |
| Inference latency | <5ms |

Confusion matrix: `model/confusion_matrix.png`
