"""
Adapter boundary for a selected upstream JT-VAE implementation.

JT-VAE repositories use implementation-specific vocabularies, tensor formats,
checkpoints and sampling methods. Connect a pinned upstream implementation here.
Do not treat this adapter as a trained generator until load() and generate()
are implemented and validated against that implementation.
"""
from pathlib import Path

class JTVAEAdapter:
    def __init__(self, checkpoint, upstream_module=None):
        self.checkpoint = Path(checkpoint)
        self.upstream_module = upstream_module
        self.model = None

    def load(self):
        if not self.checkpoint.exists():
            raise FileNotFoundError(
                f"JT-VAE checkpoint not found: {self.checkpoint}. "
                "Install/pin a JT-VAE implementation, train or obtain a compatible "
                "checkpoint and implement its vocabulary/model loading in this adapter."
            )
        raise NotImplementedError(
            "Checkpoint format is implementation-specific. Wire this method to the "
            "chosen JT-VAE repository and its matching vocabulary."
        )

    def generate(self, n=100):
        if self.model is None:
            raise RuntimeError("Call load() after configuring the upstream JT-VAE backend.")
        raise NotImplementedError("Map the upstream JT-VAE sampling API here.")
