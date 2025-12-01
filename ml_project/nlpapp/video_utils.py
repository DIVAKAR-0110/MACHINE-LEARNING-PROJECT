import cv2
import os

def extract_frames(video_path, output_folder):
    """Extract frames from a video and return list of frame paths + FPS"""
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    count = 0

    while True:
        success, frame = cap.read()
        if not success:
            break
        frame_path = os.path.join(output_folder, f"frame_{count:05d}.jpg")
        cv2.imwrite(frame_path, frame)
        frames.append(frame_path)
        count += 1

    cap.release()
    return frames, int(fps)


def recreate_video(frames, fps, style, output_folder):
    """Rebuilds a video from styled frames (simple placeholder)."""
    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, f"styled_{style}.mp4")

    # Take first frame to get dimensions
    frame_example = cv2.imread(frames[0])
    height, width, _ = frame_example.shape

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    for frame_path in frames:
        frame = cv2.imread(frame_path)
        out.write(frame)
    out.release()

    return output_path
