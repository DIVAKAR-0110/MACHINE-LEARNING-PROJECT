from diffusers import StableDiffusionPipeline
import torch
import os

# Load the pipeline (Stable Diffusion v1-4)
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = StableDiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4", torch_dtype=torch.float16 if device=="cuda" else torch.float32)
pipe = pipe.to(device)

# Create outputs directory if it doesn't exist
os.makedirs("outputs", exist_ok=True)
generation_progress = {}
# Read prompts from prompts.txt
prompts_path = "prompts.txt"
if not os.path.exists(prompts_path):
    print(f"{prompts_path} not found. Please create the file with prompts.")
    exit(1)

with open(prompts_path, "r", encoding="utf-8") as f:
    prompts = [line.strip() for line in f if line.strip()]

if not prompts:
    print("No prompts found in prompts.txt.")
    exit(1)

for i, prompt in enumerate(prompts):
    print(f"Generating image {i+1}/{len(prompts)}: '{prompt}'")
    try:
        image = pipe(prompt).images[0]
        image.save(f"outputs/output_4{i+1}.png")
    except Exception as e:
        print(f"Error generating image for prompt '{prompt}': {e}")