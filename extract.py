import os
import cv2
import numpy as np
from tqdm import tqdm
import mediapipe as mp

DATASET_PATH = r"D:\archive\Dataset"  # change to your dataset path
OUTPUT_FEATURES = "pose_features.npy"
OUTPUT_LABELS = "pose_labels.npy"

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

def extract_pose_landmarks(frame):
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb_frame)
    if results.pose_landmarks:
        return np.array([[lm.x, lm.y, lm.z] for lm in results.pose_landmarks.landmark])
    return None

all_features = []
all_labels = []
label_map = {}
label_counter = 0

# Recursively find all videos
for root, dirs, files in os.walk(DATASET_PATH):
    for file_name in files:
        if file_name.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
            class_name = os.path.basename(root)  # use folder name as label
            if class_name not in label_map:
                label_map[class_name] = label_counter
                label_counter += 1

            video_path = os.path.join(root, file_name)
            print(f"Processing: {video_path}")

            cap = cv2.VideoCapture(video_path)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                landmarks = extract_pose_landmarks(frame)
                if landmarks is not None:
                    all_features.append(landmarks)
                    all_labels.append(label_map[class_name])
            cap.release()

pose.close()

# Save arrays
all_features = np.array(all_features)
all_labels = np.array(all_labels)
np.save(OUTPUT_FEATURES, all_features)
np.save(OUTPUT_LABELS, all_labels)

print(f"✅ Features saved to {OUTPUT_FEATURES}")
print(f"✅ Labels saved to {OUTPUT_LABELS}")
print(f"📊 Total samples: {len(all_labels)}")
print(f"📂 Classes: {label_map}")
