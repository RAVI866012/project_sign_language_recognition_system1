import cv2
import os

def extract_frames_from_video(video_path, output_dir, video_id, frame_skip=5):
    """
    Extract frames from a video and save them as images.
    
    Args:
        video_path (str): Path to input video.
        output_dir (str): Directory to save extracted frames.
        video_id (str): Name/id to use for saving.
        frame_skip (int): Extract every Nth frame (default=5).
    """
    # Create directory for video frames
    video_frame_dir = os.path.join(output_dir, str(video_id))
    os.makedirs(video_frame_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Save every Nth frame
        if frame_count % frame_skip == 0:
            frame_filename = os.path.join(video_frame_dir, f"{saved_count:05d}.jpg")
            cv2.imwrite(frame_filename, frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"[INFO] Extracted {saved_count} frames from {video_path} into {video_frame_dir}")


def process_all_videos(input_folder, output_folder, frame_skip=5):
    """
    Process all videos in a folder and extract frames.
    
    Args:
        input_folder (str): Folder containing class-wise videos.
                            (e.g., input_folder/class_name/*.mp4)
        output_folder (str): Where to save extracted frames.
        frame_skip (int): Extract every Nth frame.
    """
    for class_name in os.listdir(input_folder):
        class_folder = os.path.join(input_folder, class_name)
        if not os.path.isdir(class_folder):
            continue

        for video_file in os.listdir(class_folder):
            if not video_file.endswith((".mp4", ".avi", ".MOV", ".mkv")):
                continue

            video_path = os.path.join(class_folder, video_file)
            video_id = os.path.splitext(video_file)[0]
            
            # Save inside output/class_name/video_id/
            out_dir = os.path.join(output_folder, class_name)
            extract_frames_from_video(video_path, out_dir, video_id, frame_skip)


# Example usage
if __name__ == "__main__":
    input_videos = "dataset/Adjectives_2of8/Adjectives/12. poor"        # e.g., dataset/videos/class_name/*.mp4
    output_frames = "project1/frames"       # frames/class_name/video_id/frame.jpg
    process_all_videos(input_videos, output_frames, frame_skip=2)
