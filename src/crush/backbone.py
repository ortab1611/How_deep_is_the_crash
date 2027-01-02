"""DINOv2-small, used exactly as downloaded. It turns a photo into 384 numbers."""

import numpy as np

from .pictures import open_photo, to_input

NAME = "facebook/dinov2-small"


class Backbone:
    def __init__(self, network=None, device=None):
        import torch

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if network is None:
            from transformers import AutoModel

            network = AutoModel.from_pretrained(NAME)
        self.device = device
        self.network = network.to(device).eval()

    def describe(self, files, batch=16):
        """The CLS token of every photo, as an array of shape (photos, 384)."""
        files, parts = list(files), []
        with self.torch.no_grad():
            for start in range(0, len(files), batch):
                pictures = np.stack([to_input(open_photo(file)) for file in files[start:start + batch]])
                answer = self.network(pixel_values=self.torch.from_numpy(pictures).to(self.device))
                parts.append(answer.last_hidden_state[:, 0].float().cpu().numpy())
        return np.concatenate(parts)
