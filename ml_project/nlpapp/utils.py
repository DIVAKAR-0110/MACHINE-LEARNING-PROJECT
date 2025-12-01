# nlpapp/utils.py
import torch

def predict_intent(text, tokenizer, model):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    model.to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_idx = torch.argmax(logits, dim=1).item()
    return predicted_idx




import os
import cv2
import torch
from diffusers import StableDiffusionImg2ImgPipeline
from moviepy import ImageSequenceClip

# Setup device
device = "cuda" if torch.cuda.is_available() else "cpu"

print("🔄 Loading Stable Diffusion model (this may take a minute)...")
model_id = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)
print("✅ Model loaded successfully!")


def extract_frames(video_path, frame_dir):
    """Extracts frames from video and saves them in frame_dir."""
    os.makedirs(frame_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = os.path.join(frame_dir, f"frame_{i:04d}.png")
        cv2.imwrite(frame_path, frame)
        frames.append(frame_path)
        i += 1
    cap.release()
    return frames, fps


def recreate_video(frames, fps, style_prompt, output_folder):
    """Applies AI stylization and recreates the video."""
    style_prompts = {
        "cinematic": "a cinematic, ultra realistic, dramatic lighting, vivid tone, movie scene",
        "cartoon": "cartoon style, colorful, 2D illustration, smooth outlines",
        "anime": "anime style, vibrant, Japanese animation, Studio Ghibli inspired",
        "artistic": "oil painting, artistic brush strokes, impressionist art style",
    }

    prompt = style_prompts.get(style_prompt.lower(), "beautiful cinematic video scene")

    enhanced_frames = []
    output_frames_dir = os.path.join(output_folder, style_prompt)
    os.makedirs(output_frames_dir, exist_ok=True)

    print(f"🎨 Applying style: {style_prompt}")
    for idx, path in enumerate(frames[:40]):  # limit for speed
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        result = pipe(prompt=prompt, image=img, strength=0.7, guidance_scale=7.5).images[0]
        output_path = os.path.join(output_frames_dir, f"enh_{idx:04d}.png")
        result.save(output_path)
        enhanced_frames.append(output_path)
        print(f"✅ Processed frame {idx+1}/{len(frames[:40])}")

    output_video = os.path.join(output_folder, f"styled_{style_prompt}.mp4")
    clip = ImageSequenceClip(enhanced_frames, fps=fps)
    clip.write_videofile(output_video, codec="libx264", audio=False)
    return output_video
