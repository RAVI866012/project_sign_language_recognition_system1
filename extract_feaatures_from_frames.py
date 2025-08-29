import cv2
import mediapipe as mp
import pandas as pd
import os
from glob import glob

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands

def extract_hand_features_from_videos(video_folder, output_csv):
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,  # Detect up to 2 hands
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    data = []
    video_files = glob(os.path.join(video_folder, "*.MOV"))  # Change to *.avi or *.mov if needed

    for video_path in video_files:
        cap = cv2.VideoCapture(video_path)
        frame_no = 0
        video_id = os.path.basename(video_path)

        print(f"Processing: {video_id}")

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            frame_no += 1
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(frame_rgb)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    row = [video_id, frame_no]

                    # Extract all 21 landmarks (x, y, z)
                    for lm in hand_landmarks.landmark:
                        row.extend([lm.x, lm.y, lm.z])

                    data.append(row)
            else:
                # If no hand detected, still save empty values
                row = [video_id, frame_no] + [None] * (21 * 3)
                data.append(row)

        cap.release()

    hands.close()

    # Create column names
    columns = ["video_id", "frame_no"]
    for i in range(21):
        columns.extend([f"landmark_{i}_x", f"landmark_{i}_y", f"landmark_{i}_z"])

    # Save to CSV
    df = pd.DataFrame(data, columns=columns)
    df.to_csv(output_csv, index=False)
    print(f"\n✅ All features saved to {output_csv}")


# Example usage
video_folder = r"D:\archive\Dataset\Adjectives_2of8\Adjectives\13. thick"   # folder containing all your videos
output_csv = r"D:\archive\Output_features\Adjectives_2of8\Adjectives\all_hand_features.csv"
extract_hand_features_from_videos(video_folder, output_csv)
