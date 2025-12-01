import torch
import torch.nn as nn

# Example dummy style models (you can later replace them with real ones)
class SimpleStyleModel(nn.Module):
    def __init__(self, style_name):
        super(SimpleStyleModel, self).__init__()
        self.style_name = style_name
        # Simple 3x3 convolution to simulate a real model
        self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1)

    def forward(self, x):
        # Dummy forward pass – real models would apply complex transformations
        return torch.sigmoid(self.conv(x))


def load_style_model(style):
    """
    Loads and returns a PyTorch model for the given style.
    Replace this with your actual style-transfer model loader.
    """
    print(f"🔹 Loading style model: {style}")
    model = SimpleStyleModel(style)
    return model
