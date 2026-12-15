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

# Step 2 - pos_embed_2d
def pos_embed_1d(positions, dim):
    """
    Generate fixed sinusoidal positional embeddings for 1D positions.

    Args:
        positions (torch.Tensor): 1D tensor containing n positions.
        dim (int): Embedding dimension. Must be a positive even integer.

    Returns:
        torch.Tensor: Positional embeddings of shape (n, dim).

    Each embedding is structured as:
        [sin(p*w_0), ..., sin(p*w_{K-1}),
         cos(p*w_0), ..., cos(p*w_{K-1})]

    where:
        K = dim // 2
        w_k = 1 / 10000 ** (k / K)
    """

    if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 or dim % 2 != 0:
        raise ValueError("dim must be a positive even integer.")

    if positions.ndim != 1:
        raise ValueError("positions must be a 1D tensor.")

    # Number of frequency components.
    K = dim // 2

    # Convert positions to floating-point values.
    positions = positions.to(dtype=torch.float32)

    # Generate frequency indices.
    k = torch.arange(
        K,
        device=positions.device,
        dtype=torch.float32
    )

    # Calculate frequencies:
    # w_k = 1 / 10000 ** (k / K)
    frequencies = 1.0 / (10000.0 ** (k / K))

    # Calculate the position-frequency products.
    # Shape: (n, K)
    angles = positions.unsqueeze(1) * frequencies.unsqueeze(0)

    # Calculate sine and cosine embeddings.
    sin_embeddings = torch.sin(angles)
    cos_embeddings = torch.cos(angles)

    # Concatenate sine and cosine embeddings.
    # Shape: (n, dim)
    embeddings = torch.cat(
        [sin_embeddings, cos_embeddings],
        dim=1
    )

    return embeddings


def pos_embed_2d(grid, dim):
    """
    Generate fixed 2D sinusoidal positional embeddings for a square grid.

    Args:
        grid (int): Number of patches along each grid dimension.
        dim (int): Total embedding dimension. Must be a positive
                   multiple of 4.

    Returns:
        torch.Tensor: Positional embeddings of shape
                      (grid * grid, dim).

    For patch k = r * grid + c:
        - The first dim // 2 features encode the row position.
        - The last dim // 2 features encode the column position.

    Both row and column embeddings are generated using pos_embed_1d.
    Patches are ordered row by row.
    """

    if not isinstance(grid, int) or isinstance(grid, bool) or grid <= 0:
        raise ValueError("grid must be a positive integer.")

    if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0 or dim % 4 != 0:
        raise ValueError("dim must be a positive multiple of 4.")

    # Generate coordinates for the grid.
    coordinates = torch.arange(grid, dtype=torch.float32)

    # Generate row positions:
    # Each row coordinate is repeated grid times.
    # Example for grid=2: [0, 0, 1, 1]
    row_positions = coordinates.repeat_interleave(grid)

    # Generate column positions:
    # The column coordinates repeat for every row.
    # Example for grid=2: [0, 1, 0, 1]
    col_positions = coordinates.repeat(grid)

    # Half of the embedding dimension is assigned to each axis.
    axis_dim = dim // 2

    # Generate positional embeddings for row coordinates.
    row_embeddings = pos_embed_1d(
        row_positions,
        axis_dim
    )

    # Generate positional embeddings for column coordinates.
    col_embeddings = pos_embed_1d(
        col_positions,
        axis_dim
    )

    # Concatenate row and column embeddings.
    # Shape: (grid * grid, dim)
    embeddings = torch.cat(
        [row_embeddings, col_embeddings],
        dim=1
    )

    return embeddings

