"""Stub so that TRM's models/layers.py imports without the einops package.
einops is used only by the attention layer, which the TRM-MLP checkpoint
does not have (mlp_t: true). Any call fails loudly."""


def rearrange(*a, **k):
    raise RuntimeError("einops stub: attention is not expected in the TRM-MLP model")
