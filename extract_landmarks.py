import cv2
import os
import numpy as np
import mediapipe as mp

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,       # detect 2 hands
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Input dataset folder (videos grouped by sign class)
DATASET_DIR = "Dataset/Adjectives_2of8/Adjectives"   # e.g. Videos/nice/*.mp4, Videos/good/*.mp4
OUTPUT_DIR = "landmarks" # where to save sequences

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Extract landmarks from a single frame
def extract_hand_landmarks(image):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    landmarks = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks[:2]:  # take only 2 hands max
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

    # Pad if fewer than 2 hands detected
    while len(landmarks) < (21 * 3 * 2):  
        landmarks.extend([0.0] * (21 * 3))

    return landmarks[:21 * 3 * 2]  # always force to 126



# Loop through dataset
for class_name in os.listdir(DATASET_DIR):
    class_path = os.path.join(DATASET_DIR, class_name)
    if not os.path.isdir(class_path):
        continue

    save_class_path = os.path.join(OUTPUT_DIR, class_name)
    os.makedirs(save_class_path, exist_ok=True)

    for video_file in os.listdir(class_path):
        if not video_file.endswith((".mp4", ".avi", ".MOV")):
            continue

        video_path = os.path.join(class_path, video_file)
        cap = cv2.VideoCapture(video_path)

        sequence = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            landmarks = extract_hand_landmarks(frame)
            sequence.append(landmarks)

            frame_idx += 1

        cap.release()

        # Save sequence as .npy (NumPy array)
        npy_path = os.path.join(save_class_path, video_file.replace(".MOV", ".npy"))
        np.save(npy_path, np.array(sequence))

        print(f"✅ Saved {npy_path}, frames: {len(sequence)}")

hands.close()
