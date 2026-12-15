"""
I-JEPA from Scratch in PyTorch: Predicting Target-Block Representations from One Context Block

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - PatchEmbed
import torch
import torch.nn as nn

def patchify(images, patch):
    """
    Split a batch of images into non-overlapping square patches.

    Args:
        images (torch.Tensor): Input tensor of shape (B, C, H, W).
        patch (int): Height and width of each square patch.

    Returns:
        torch.Tensor: Flattened patches of shape
                      (B, N, C * patch * patch), where
                      N = (H // patch) * (W // patch).

    Patches are ordered row by row. Each patch is flattened in
    channel-first, pixel-row, then pixel-column order.

    Raises:
        ValueError: If patch is not a positive integer, or if
                    H or W is not divisible by patch.
    """

    if not isinstance(patch, int) or isinstance(patch, bool) or patch <= 0:
        raise ValueError("patch must be a positive integer.")

    if images.ndim != 4:
        raise ValueError("images must have shape (B, C, H, W).")

    B, C, H, W = images.shape

    # Both image dimensions must be divisible by the patch size.
    if H % patch != 0 or W % patch != 0:
        raise ValueError("Image height and width must be multiples of patch.")

    # Divide the image into a grid of non-overlapping patches.
    # Shape: (B, C, H // patch, patch, W // patch, patch)
    patches = images.reshape(
        B,
        C,
        H // patch,
        patch,
        W // patch,
        patch
    )

    # Reorder dimensions to arrange patches row by row.
    # Shape: (B, H // patch, W // patch, C, patch, patch)
    patches = patches.permute(0, 2, 4, 1, 3, 5)

    # Flatten each patch while preserving channel-first ordering.
    # Shape: (B, N, C * patch * patch)
    patches = patches.reshape(
        B,
        (H // patch) * (W // patch),
        C * patch * patch
    )

    return patches


class PatchEmbed(nn.Module):
    """
    Convert an image into a sequence of patch embeddings.

    Each flattened image patch is mapped to a vector of dimension
    `dim` using a shared linear projection.

    Input:
        images: (B, C, H, W)

    Output:
        embeddings: (B, N, dim)
    """

    def __init__(self, patch, in_chans, dim):
        super().__init__()

        # Store the patch size.
        self.patch = patch

        # Project each flattened patch into the embedding dimension.
        self.proj = nn.Linear(
            in_chans * patch * patch,
            dim
        )

    def forward(self, images):
        """
        Convert images into patch embeddings.

        Args:
            images (torch.Tensor): Input images of shape (B, C, H, W).

        Returns:
            torch.Tensor: Patch embeddings of shape (B, N, dim).
        """

        # Divide images into flattened patches.
        patches = patchify(images, self.patch)

        # Apply the same linear projection to every patch.
        embeddings = self.proj(patches)

        return embeddings

