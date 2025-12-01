from diffusers import StableDiffusionPipeline
import torch

# Load the pipeline (Stable Diffusion v1-4)
pipe = StableDiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4", torch_dtype=torch.float16)
pipe = pipe.to("cuda")  # Use "cpu" if you don't have a GPU

# Enter your custom prompt here
prompt = "A apple on the table"
image = pipe(prompt).images[0]

# Save the generated image
image.save("output.png")
