![Fall Detection Demo](assets/demo.gif)
This version focuses on the 3D-CNN + Keypoint architecture and the training pipeline you just shared.

Markdown
# AI-Powered Real-Time Fall Detection

A hybrid Deep Learning system that combines **3D Convolutional Neural Networks (3D-CNN)** with **Skeletal Keypoint Analysis** to detect human falls with high precision.

## 🚀 Key Features
* **Hybrid Architecture:** Uses a **ResNet3D-18** backbone (pretrained on Kinetics-400) for motion features and a **Multi-Layer Perceptron (MLP)** for 34 skeletal keypoints.
* **Massive Training Scale:** Trained on a comprehensive dataset of **6,500 videos**.
* **Real-Time Pipeline:** Features a multithreaded inference script that detects falls from a webcam and automatically saves clips of the event.
* **Mixed Precision Training:** Utilizes `torch.amp` for faster training and reduced VRAM usage.

---

## 🏗️ Technical Architecture
The model processes a sliding window of **30 frames** to capture temporal patterns:
1. **Video Stream:** Raw frames are resized to 112x112 and passed through an `r3d_18` model.
2. **Keypoint Stream:** MediaPipe Pose landmarks (flattened x,y pairs) are processed via an MLP.
3. **Fusion:** Features are concatenated and classified into `Fall` or `No_Fall`.

---

## 📂 Project Structure
* `model.py`: The `FallResNet3DKeypoints` model definition.
* `dataset.py`: Custom PyTorch dataset for loading video and `.npy` keypoint files.
* `train.py`: Training loop with automatic validation and model checkpointing.
* `webcam_inference.py`: Real-time detection script with automated video logging.

---

## 🚦 Getting Started

### Installation
```bash
pip install torch torchvision opencv-python mediapipe scikit-learn tqdm

Training the Model
To train the model on your own dataset (organized into Fall and No_Fall subfolders):
python train.py

The script will automatically save the best_model.pth based on validation accuracy.

Running Real-Time Inference
Ensure best_model.pth is in the root directory and run:

python webcam_inference.py

Best Accuracy: 98.4338