"""Optional sparse-autoencoder (SAE) support: load published SAEs and score their features with any method."""
from interpsuite.sae.sae import SAE, SAEHandle, attach_sae, sae_quality

__all__ = ["SAE", "SAEHandle", "attach_sae", "sae_quality"]
