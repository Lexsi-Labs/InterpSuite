"""
Looking inside the model (mechanistic tools). Optional: nothing changes unless you call these.
    activation_patching    copy one layer's activation (at one token) from a clean run into a corrupted run and
                           see how much of the clean answer comes back: the causal "swap it and see" test
    logit_lens             what each layer would answer if the model stopped there
Both take module names (e.g. "transformer.h.6") and default to every transformer block.
"""
from interpsuite.mechanistic.patching import PatchingResult, activation_patching, logit_difference, target_metric
from interpsuite.mechanistic.lens import LensResult, logit_lens

__all__ = ["activation_patching", "logit_difference", "target_metric", "PatchingResult", "logit_lens", "LensResult"]
