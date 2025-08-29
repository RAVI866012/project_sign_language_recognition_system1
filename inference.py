# inference.py
import torch
import torch.nn as nn
import mediapipe as mp
import cv2
import numpy as np
import os

# -------------------------------
# Model (must match train.py)
# -------------------------------
import torch.nn as nn

class SignLanguageModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super(SignLanguageModel, self).__init__()
        # must match training setup
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)  
        self.fc = nn.Linear(hidden_size * 2, num_classes)  # *2 for bidirectional

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

# -------------------------------
# Landmark extraction from video
# -------------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def extract_landmarks_from_video(video_path):
    cap = cv2.VideoCapture(video_path)
    sequence = []

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as hands:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(image)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    landmarks = []
                    for lm in hand_landmarks.landmark:
                        landmarks.extend([lm.x, lm.y, lm.z])
                    sequence.append(landmarks)

    cap.release()
    return np.array(sequence)  # shape: (frames, 63) per hand

# -------------------------------
# Main Inference
# -------------------------------
if __name__ == "__main__":
    # Load classes
    class_names = np.load("class_names.npy")  # saved during training

    # Load model
    model = SignLanguageModel(input_size=126, hidden_size=256, num_classes=num_classes)
    model.load_state_dict(torch.load("sign_language_model.pth", map_location="cpu"))
    model.eval()

    # Input video# inference.py
import torch
from model import SignLanguageModel
from dataset import extract_landmarks_from_video
import numpy as np

# Load model
INPUT_DIM = 126   # 21 landmarks * 2 hands * (x,y,z)
HIDDEN_DIM = 256
NUM_CLASSES = 5   # change to your number of classes

class_names = ["nice", "good", "thanks", "hello", "yes"]  # folder names

model = SignLanguageModel(input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM, num_classes=len(class_names))
model.load_state_dict(torch.load("sign_language_model.pth", map_location="cpu"))
model.eval()

def predict(video_path):
    # Extract landmarks
    sequence = extract_landmarks_from_video(video_path)  # [[126], [126], ...]
    X = torch.tensor(np.array(sequence), dtype=torch.float32).unsqueeze(0)  # (1, seq_len, 126)
    lengths = torch.tensor([X.shape[1]])

    with torch.no_grad():
        outputs = model(X, lengths)
        predicted = torch.argmax(outputs, dim=1).item()
    
    return class_names[predicted]

    video_path = "Dataset/Adjectives_2of8/Adjectives/12. poor/MVI_9737.MOV"  # change this to your test video path
    sequence = extract_landmarks_from_video(video_path)

    if sequence.shape[0] == 0:
        print("❌ No hand landmarks detected in the video.")
        exit()

    # Convert to tensor
    X = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0)  # (1, frames, 126)

    # Prediction
    with torch.no_grad():
        outputs = model(X)
        pred = torch.argmax(outputs, dim=1).item()

    print(f"✅ Predicted Sign: {class_names[pred]}")
