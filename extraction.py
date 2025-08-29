import cv2
import mediapipe as mp
import pandas as pd
import os

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Function to extract hand landmarks (126 features: x,y,z for 21 points)
def extract_hand_features(image, hands):
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = hands.process(image_rgb)

    if result.multi_hand_landmarks:
        landmarks = result.multi_hand_landmarks[0]  # Take first detected hand
        features = []
        for lm in landmarks.landmark:
            features.extend([lm.x, lm.y, lm.z])
        return features
    return None

# Process all videos in a folder
def process_videos(input_folder, label, output_csv):
    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.5)
    data = []

    video_id = 0
    for filename in os.listdir(input_folder):
        if filename.endswith(".MOV") or filename.endswith(".mov"):
            video_id += 1
            cap = cv2.VideoCapture(os.path.join(input_folder, filename))
            frame_num = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                features = extract_hand_features(frame, hands)
                if features:  # Only save frames where hand is detected
                    row = [video_id, frame_num] + features + [label]
                    data.append(row)

                frame_num += 1
            cap.release()

    hands.close()

    # Create DataFrame
    cols = ["video_id", "frame"] + [f"f{i}" for i in range(66)] + ["class"]
    df = pd.DataFrame(data, columns=cols)

    # Save
    df.to_csv(output_csv, index=False)
    print(f"✅ Saved extracted features to {output_csv}")

# Example usage:
process_videos("dataset/Adjectives_2of8/Adjectives/12. poor", "Poor", "project1/poor_features.csv")
# process_videos("dataset/Rich", "Rich", "rich_features.csv")

# Later, merge:
# pd.concat([pd.read_csv("poor_features.csv"), pd.read_csv("rich_features.csv")]).to_csv("hand_features_seq.csv", index=False)
