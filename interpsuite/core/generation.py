"""
Generation configuration for multi-token attribution.
"""

import warnings
from dataclasses import dataclass

_MAX_NEW_TOKENS_WARN = 50


@dataclass
class GenerationConfig:
    """Configuration for multi-token generation attribution."""
    max_new_tokens: int = 5

    def validate(self):
        """Validate configuration parameters."""
        if not isinstance(self.max_new_tokens, int):
            raise TypeError("max_new_tokens must be an integer")

        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")

        if self.max_new_tokens > _MAX_NEW_TOKENS_WARN:
            warnings.warn(
                f"max_new_tokens={self.max_new_tokens} is large (>{_MAX_NEW_TOKENS_WARN}). "
                "Sequential attribution stores per-step tensors and may use significant memory. "
                "Consider using a smaller value for initial testing.",
                UserWarning,
                stacklevel=2,
            )

    def __post_init__(self):
        """Validate on creation."""
        self.validate()
