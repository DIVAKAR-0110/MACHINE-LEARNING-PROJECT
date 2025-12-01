from diffusers import DiffusionPipeline
import torch

# Load a CPU-compatible video diffusion pipeline
pipe = DiffusionPipeline.from_pretrained("cerspense/zeroscope_v2_576w", torch_dtype=torch.float32)
pipe = pipe.to("cpu")  # Force CPU mode


prompt = "A cute puppy playing with a ball in the park"
video_frames = pipe(prompt, num_frames=24).frames  # generate 24 frames
#video_frames = pipe(prompt, num_frames=12).frames  # faster than 24–48 frames


# Save as video
import cv2
out = cv2.VideoWriter("generated_video.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 8, (video_frames[0].shape[1], video_frames[0].shape[0]))

for frame in video_frames:
    out.write(frame[:, :, ::-1])  # Convert RGB → BGR

out.release()
print("✅ Video generated on CPU and saved as generated_video.mp4")
