import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
import joblib

# Paths
DATASET_PATH = 'Indian'
SAVE_DIR = 'image_features'
os.makedirs(SAVE_DIR, exist_ok=True)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.7)
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.7)

# Initialize
X, y = [], []

# Loop through all folders (A to Z)
for label in sorted(os.listdir(DATASET_PATH)):
    folder_path = os.path.join(DATASET_PATH, label)
    if not os.path.isdir(folder_path):
        continue

    print(f"[INFO] Processing label: {label}")
    
    for img_name in tqdm(os.listdir(folder_path)):
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # MediaPipe detection
        hand_result = hands.process(img_rgb)
        pose_result = pose.process(img_rgb)

        features = []

        # Extract hand landmarks
        if hand_result.multi_hand_landmarks:
            for hand_landmarks in hand_result.multi_hand_landmarks:
                for lm in hand_landmarks.landmark:
                    features.extend([lm.x, lm.y, lm.z])
        # Pad to 2 hands (21*2 landmarks * 3 coords = 126)
        while len(features) < 126:
            features.extend([0.0] * 3)

        # Extract pose landmarks (33 * 3 = 99)
        if pose_result.pose_landmarks:
            for lm in pose_result.pose_landmarks.landmark:
                features.extend([lm.x, lm.y, lm.z])
        else:
            features.extend([0.0] * 99)

        # Final vector = 126 (hands) + 99 (pose) = 225
        X.append(features)
        y.append(label)

# Convert to arrays and save
X = np.array(X)
y = np.array(y)

np.save(os.path.join(SAVE_DIR, 'X.npy'), X)
np.save(os.path.join(SAVE_DIR, 'y.npy'), y)

# Label encoding
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
np.save(os.path.join(SAVE_DIR, 'y_encoded.npy'), y_encoded)
joblib.dump(label_encoder, os.path.join(SAVE_DIR, 'label_encoder.pkl'))

print(f"[DONE] Extracted features from {len(X)} images")
