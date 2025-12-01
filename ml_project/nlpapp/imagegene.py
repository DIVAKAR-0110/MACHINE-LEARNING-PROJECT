from diffusers import StableDiffusionPipeline
import torch
from io import BytesIO

device = "cuda" if torch.cuda.is_available() else "cpu"

pipe = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
)
pipe = pipe.to(device)

generation_progress = {}

def generate_image_from_prompt(prompt: str, task_id: str):
    generation_progress[task_id] = 0

    def callback(step, timestep, latents):
        total_steps = 50
        generation_progress[task_id] = int((step + 1) / total_steps * 100)

    image = pipe(prompt, callback=callback, callback_steps=1).images[0]
    generation_progress[task_id] = 100

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer.read()
