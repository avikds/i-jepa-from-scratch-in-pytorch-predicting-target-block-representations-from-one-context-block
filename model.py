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

# Step 3 - Block
import math
import torch.nn.functional as F


class Block(nn.Module):
    """
    Pre-normalization Transformer block with multi-head self-attention
    and a two-layer MLP.

    Input:
        x: Tensor of shape (B, T, dim)

    Output:
        Tensor of shape (B, T, dim)

    The block follows the equations:

        u = x + attend(norm1(x))

        out = u + fc2(gelu(fc1(norm2(u))))
    """

    def __init__(self, dim, n_heads, mlp_ratio=2.0):
        super().__init__()

        # Ensure that the embedding dimension can be divided
        # equally among all attention heads.
        if n_heads <= 0 or dim % n_heads != 0:
            raise ValueError("dim must be divisible by a positive n_heads.")

        # Store the number of attention heads.
        self.n_heads = n_heads

        # Layer normalization before multi-head self-attention.
        self.norm1 = nn.LayerNorm(dim)

        # A single linear projection generates queries, keys,
        # and values simultaneously.
        self.qkv = nn.Linear(dim, 3 * dim)

        # Linear projection applied after concatenating attention heads.
        self.proj = nn.Linear(dim, dim)

        # Layer normalization before the MLP.
        self.norm2 = nn.LayerNorm(dim)

        # Hidden dimension of the MLP.
        hidden_dim = int(dim * mlp_ratio)

        # First fully connected layer.
        self.fc1 = nn.Linear(dim, hidden_dim)

        # Second fully connected layer.
        self.fc2 = nn.Linear(hidden_dim, dim)

    def attend(self, x):
        """
        Perform multi-head self-attention without an attention mask.

        Args:
            x (torch.Tensor): Input tensor of shape (B, T, dim).

        Returns:
            torch.Tensor: Attention output of shape (B, T, dim).
        """

        B, T, dim = x.shape

        # Calculate the feature dimension of each attention head.
        head_dim = dim // self.n_heads

        # Generate query, key, and value projections.
        # Shape: (B, T, 3 * dim)
        qkv = self.qkv(x)

        # Split the projected features into three components
        # and separate them into individual attention heads.
        # Shape: (B, T, 3, n_heads, head_dim)
        qkv = qkv.reshape(
            B,
            T,
            3,
            self.n_heads,
            head_dim
        )

        # Reorder dimensions to separate Q, K, and V.
        # Each tensor has shape: (B, n_heads, T, head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # Calculate scaled dot-product attention scores.
        # Shape: (B, n_heads, T, T)
        attention = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)

        # Normalize attention scores across all key positions.
        attention = F.softmax(attention, dim=-1)

        # Apply attention weights to the value vectors.
        # Shape: (B, n_heads, T, head_dim)
        out = attention @ v

        # Concatenate all attention heads.
        # Shape: (B, T, dim)
        out = out.transpose(1, 2).reshape(B, T, dim)

        # Apply the final linear projection.
        out = self.proj(out)

        return out

    def forward(self, x):
        """
        Apply pre-norm multi-head self-attention and the MLP,
        with residual connections after both sublayers.

        Args:
            x (torch.Tensor): Input tensor of shape (B, T, dim).

        Returns:
            torch.Tensor: Output tensor of shape (B, T, dim).
        """

        # First sublayer: Pre-norm self-attention with residual connection.
        u = x + self.attend(self.norm1(x))

        # Second sublayer: Pre-norm MLP with GELU activation
        # and residual connection.
        out = u + self.fc2(
            F.gelu(
                self.fc1(self.norm2(u))
            )
        )

        return out

# Step 4 - Encoder
def take_patches(tokens, idx):
    """
    Select patches independently for each image in a batch.

    Args:
        tokens (torch.Tensor): Input tokens of shape (B, N, d).
        idx (torch.Tensor): Long tensor of patch indices with shape
                            (B, ...). Each image has its own indices.

    Returns:
        torch.Tensor: Selected tokens of shape (B, ..., d).

    The output satisfies:
        out[b, ...] = tokens[b, idx[b, ...]]
    """

    if tokens.ndim != 3:
        raise ValueError("tokens must have shape (B, N, d).")

    if idx.ndim < 1:
        raise ValueError("idx must have a batch dimension.")

    if idx.shape[0] != tokens.shape[0]:
        raise ValueError("Batch dimensions of tokens and idx must match.")

    if idx.dtype != torch.long:
        raise TypeError("idx must be a torch.long tensor.")

    # Extract the batch size and embedding dimension.
    B, N, d = tokens.shape

    # Flatten all index dimensions after the batch dimension.
    # Shape: (B, number_of_selected_patches)
    flat_idx = idx.reshape(B, -1)

    # Expand the indices along the embedding dimension.
    # Shape: (B, number_of_selected_patches, d)
    gather_idx = flat_idx.unsqueeze(-1).expand(-1, -1, d)

    # Select the requested patches independently for each image.
    selected = torch.gather(tokens, dim=1, index=gather_idx)

    # Restore the original index dimensions.
    # Shape: (B, ..., d)
    out = selected.reshape(*idx.shape, d)

    return out


class Encoder(nn.Module):
    """
    Vision Transformer encoder without a CLS token.

    The encoder converts images into patch embeddings, adds 2D
    positional embeddings, optionally selects a subset of patches,
    and processes the resulting tokens through transformer blocks.

    Input:
        images: (B, C, H, W)

        keep (optional): Long tensor of shape (B, K) containing
                         the indices of visible patches.

    Output:
        Without keep: (B, N, dim)
        With keep:    (B, K, dim)

    Only the selected patches enter the transformer blocks when
    keep is provided.
    """

    def __init__(
        self,
        dim=64,
        depth=4,
        n_heads=4,
        patch=4,
        grid=8,
        in_chans=1,
        mlp_ratio=2.0
    ):
        super().__init__()

        # Store the embedding dimension and patch grid size.
        self.dim = dim
        self.grid = grid

        # 1. Convert image patches into token embeddings.
        self.patch_embed = PatchEmbed(
            patch,
            in_chans,
            dim
        )

        # 2. Generate and register fixed 2D positional embeddings.
        # Shape: (grid * grid, dim)
        # Registered as a buffer because positional embeddings
        # are not trainable parameters.
        self.register_buffer(
            "pos",
            pos_embed_2d(grid, dim)
        )

        # 3. Create a sequence of transformer blocks.
        self.blocks = nn.ModuleList(
            [
                Block(dim, n_heads, mlp_ratio)
                for _ in range(depth)
            ]
        )

        # 4. Final layer normalization.
        self.norm = nn.LayerNorm(dim)

    def forward(self, images, keep=None):
        """
        Encode images into contextualized patch representations.

        Args:
            images (torch.Tensor): Input tensor of shape (B, C, H, W).
            keep (torch.Tensor, optional): Patch indices of shape
                                           (B, K). If provided, only
                                           these patches are processed.

        Returns:
            torch.Tensor: Encoded patch representations.

                (B, N, dim) if keep is None.
                (B, K, dim) otherwise.
        """

        # Step 1: Convert every image patch into a token embedding.
        # Shape: (B, N, dim)
        x = self.patch_embed(images)

        # Step 2: Add positional information to every patch.
        # Positional embeddings are added before patch selection.
        x = x + self.pos

        # Step 3: Optionally retain only the requested patches.
        # The discarded patches will not participate in attention.
        if keep is not None:
            x = take_patches(x, keep)

        # Step 4: Process tokens through transformer blocks.
        for block in self.blocks:
            x = block(x)

        # Step 5: Apply final layer normalization.
        x = self.norm(x)

        return x

# Step 5 - block_indices
def block_shape(scale, aspect, grid):
    """
    Calculate the height and width of a rectangular block in patches.

    Args:
        scale (float): Fraction of the image area covered by the block.
        aspect (float): Aspect ratio defined as height / width.
        grid (int): Number of patches along each side of the square grid.

    Returns:
        tuple: (h, w), the height and width of the block in patches.

    The block area is:
        A = scale * grid ** 2

    The ideal dimensions are:
        h = sqrt(A * aspect)
        w = sqrt(A / aspect)

    Each dimension is rounded to the nearest integer, with halves
    rounded up, and clamped to the range [1, grid].
    """

    if grid <= 0:
        raise ValueError("grid must be a positive integer.")

    if scale <= 0 or aspect <= 0:
        raise ValueError("scale and aspect must be positive.")

    # Calculate the desired block area in number of patches.
    area = scale * (grid ** 2)

    # Calculate the ideal height and width.
    ideal_h = math.sqrt(area * aspect)
    ideal_w = math.sqrt(area / aspect)

    # Round to the nearest integer, with halves rounded up.
    h = math.floor(ideal_h + 0.5)
    w = math.floor(ideal_w + 0.5)

    # Ensure that both dimensions remain within the grid.
    h = max(1, min(grid, h))
    w = max(1, min(grid, w))

    return h, w


def block_indices(top, left, h, w, grid):
    """
    Generate flattened patch indices for a rectangular block.

    Args:
        top (int or torch.Tensor): Top row of the block.
        left (int or torch.Tensor): Left column of the block.
        h (int): Height of the block in patches.
        w (int): Width of the block in patches.
        grid (int): Number of patches along each grid dimension.

        top and left must have the same shape when supplied as tensors.

    Returns:
        torch.Tensor: Long tensor of shape S + (h * w,),
                      where S is the shape of top and left.

    Patch indices are calculated using:
        index = row * grid + column

    Indices are listed row by row in increasing order.
    The function supports multiple blocks simultaneously through
    tensor-valued top and left coordinates.
    """

    if h <= 0 or w <= 0 or grid <= 0:
        raise ValueError("h, w, and grid must be positive integers.")

    # Determine the device from the tensor inputs, if available.
    if isinstance(top, torch.Tensor) and isinstance(left, torch.Tensor):
        if top.device != left.device:
            raise ValueError("top and left must be on the same device.")

    if isinstance(top, torch.Tensor):
        device = top.device
    elif isinstance(left, torch.Tensor):
        device = left.device
    else:
        device = None

    # Convert the top-left coordinates into long tensors.
    top = torch.as_tensor(top, dtype=torch.long, device=device)
    left = torch.as_tensor(left, dtype=torch.long, device=device)

    # Both coordinate tensors must have identical shapes.
    if top.shape != left.shape:
        raise ValueError("top and left must have the same shape.")

    # Create row and column offsets for the rectangular block.
    # These offsets are shared across all blocks in the batch.
    row_offsets = torch.arange(
        h,
        device=top.device,
        dtype=torch.long
    ).view(*([1] * top.ndim), h, 1)

    col_offsets = torch.arange(
        w,
        device=top.device,
        dtype=torch.long
    ).view(*([1] * left.ndim), 1, w)

    # Calculate the absolute row and column coordinates.
    # Broadcasting supports arbitrary coordinate tensor shapes S.
    rows = top[..., None, None] + row_offsets
    cols = left[..., None, None] + col_offsets

    # Convert 2D patch coordinates into flattened row-major indices.
    # index = row * grid + column
    indices = rows * grid + cols

    # Flatten the final two dimensions into a single patch dimension.
    # Output shape: S + (h * w,)
    indices = indices.reshape(*top.shape, h * w)

    return indices

