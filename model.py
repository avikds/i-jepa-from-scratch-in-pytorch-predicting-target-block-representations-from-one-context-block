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

# Step 6 - multiblock_masks
def multiblock_masks(
    batch_size,
    grid=8,
    generator=None,
    n_targets=4,
    target_scale=(0.15, 0.2),
    target_aspect=(0.75, 1.5),
    context_scale=(0.85, 1.0)
):
    """
    Generate multi-block context and target masks for a batch of images.

    Args:
        batch_size (int): Number of images in the batch.
        grid (int): Number of patches along each grid dimension.
        generator (torch.Generator, optional): Random number generator
                                               used for all random draws.
        n_targets (int): Number of target blocks per image.
        target_scale (tuple): Minimum and maximum target block area
                              fractions.
        target_aspect (tuple): Minimum and maximum target aspect ratios,
                               defined as height / width.
        context_scale (tuple): Minimum and maximum context block area
                               fractions.

    Returns:
        tuple:
            context (torch.Tensor):
                Long tensor of shape (B, K), containing visible context
                patch indices in increasing order.

            targets (torch.Tensor):
                Long tensor of shape (B, n_targets, T), containing
                target patch indices in row-major order.

    Sampling rules:
        1. One target block shape and one context block shape are
           sampled for the entire batch.
        2. Block positions are independently sampled for each image.
        3. All target patches are removed from their corresponding
           context block.
        4. If any image has an empty context set, all block positions
           are sampled again for the entire batch.
        5. Every image retains the same number of context patches,
           selected uniformly at random without replacement.
    """

    # Validate basic dimensions.
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    if not isinstance(grid, int) or isinstance(grid, bool) or grid <= 0:
        raise ValueError("grid must be a positive integer.")

    if not isinstance(n_targets, int) or isinstance(n_targets, bool) or n_targets <= 0:
        raise ValueError("n_targets must be a positive integer.")

    # Validate sampling intervals.
    def validate_range(bounds, name):
        if len(bounds) != 2:
            raise ValueError(f"{name} must contain exactly two values.")

        low, high = bounds

        if low <= 0 or high < low:
            raise ValueError(
                f"{name} must contain positive values with low <= high."
            )

    validate_range(target_scale, "target_scale")
    validate_range(target_aspect, "target_aspect")
    validate_range(context_scale, "context_scale")

    # Use the generator's device for every random draw.
    # This also supports generators created for non-CPU devices.
    random_device = (
        generator.device
        if generator is not None
        else torch.device("cpu")
    )

    def sample_uniform(bounds):
        """
        Sample a floating-point value uniformly from an interval.
        """

        low, high = bounds

        random_value = torch.rand(
            (),
            generator=generator,
            device=random_device
        ).item()

        return low + (high - low) * random_value

    def sample_integer(high):
        """
        Sample an integer uniformly from [0, high).
        """

        return torch.randint(
            0,
            high,
            (),
            generator=generator,
            device=random_device
        ).item()

    def sample_position(block_h, block_w):
        """
        Sample a valid top-left position for a rectangular block.

        The block must fit entirely inside the patch grid.
        """

        top = sample_integer(grid - block_h + 1)
        left = sample_integer(grid - block_w + 1)

        return top, left

    # ---------------------------------------------------------
    # 1. Sample one target shape for the entire batch.
    # ---------------------------------------------------------

    sampled_target_scale = sample_uniform(target_scale)
    sampled_target_aspect = sample_uniform(target_aspect)

    target_h, target_w = block_shape(
        sampled_target_scale,
        sampled_target_aspect,
        grid
    )

    # Number of patches in each target block.
    T = target_h * target_w

    # ---------------------------------------------------------
    # 2. Sample one context shape for the entire batch.
    #    The context aspect ratio is fixed at 1.0.
    # ---------------------------------------------------------

    sampled_context_scale = sample_uniform(context_scale)

    context_h, context_w = block_shape(
        sampled_context_scale,
        1.0,
        grid
    )

    # Store the context patch candidates for each image.
    context_candidates = None

    # Store target block indices for each image.
    target_indices = None

    # ---------------------------------------------------------
    # 3. Sample block positions for the entire batch.
    #
    #    If even one image has an empty context set, redraw
    #    the positions of every target and context block.
    # ---------------------------------------------------------

    while True:

        batch_context_candidates = []
        batch_target_indices = []

        for b in range(batch_size):

            # Track all patches covered by target blocks.
            # A True value indicates that the patch belongs
            # to at least one target block.
            target_occupied = torch.zeros(
                grid * grid,
                dtype=torch.bool
            )

            image_targets = []

            # -------------------------------------------------
            # Sample the target blocks independently.
            # Target blocks are allowed to overlap each other.
            # -------------------------------------------------

            for _ in range(n_targets):

                top, left = sample_position(
                    target_h,
                    target_w
                )

                indices = block_indices(
                    top,
                    left,
                    target_h,
                    target_w,
                    grid
                )

                # Store this target block's patch indices.
                image_targets.append(indices)

                # Mark every patch in this target block.
                target_occupied[indices] = True

            # -------------------------------------------------
            # Sample one context block independently.
            # -------------------------------------------------

            context_top, context_left = sample_position(
                context_h,
                context_w
            )

            context_block = block_indices(
                context_top,
                context_left,
                context_h,
                context_w,
                grid
            )

            # -------------------------------------------------
            # 4. Remove all target patches from the context.
            # -------------------------------------------------

            # Keep only context patches that are not covered
            # by any of the image's target blocks.
            visible_context = context_block[
                ~target_occupied[context_block]
            ]

            batch_context_candidates.append(visible_context)

            # Stack all target blocks for this image.
            # Shape: (n_targets, T)
            batch_target_indices.append(
                torch.stack(image_targets, dim=0)
            )

        # -----------------------------------------------------
        # 5. Check whether every image has a non-empty context.
        # -----------------------------------------------------

        smallest_context = min(
            indices.numel()
            for indices in batch_context_candidates
        )

        # If K = 0, redraw all positions for the entire batch.
        if smallest_context == 0:
            continue

        # The positions are valid for every image.
        context_candidates = batch_context_candidates
        target_indices = batch_target_indices

        # All images will retain exactly K context patches.
        K = smallest_context

        break

    # ---------------------------------------------------------
    # 6. Equalize context sizes.
    #
    #    Select K patches from each image's visible context
    #    candidates uniformly at random without replacement.
    # ---------------------------------------------------------

    batch_context = []

    for indices in context_candidates:

        # Generate a random permutation of the available
        # context patch positions.
        permutation = torch.randperm(
            indices.numel(),
            generator=generator,
            device=random_device
        )

        # Select exactly K distinct context patches.
        selected = indices[
            permutation[:K].cpu()
        ]

        # Return context indices in increasing order.
        selected = torch.sort(selected).values

        batch_context.append(selected)

    # ---------------------------------------------------------
    # 7. Stack the results into batch tensors.
    # ---------------------------------------------------------

    # Shape: (batch_size, K)
    context = torch.stack(batch_context, dim=0)

    # Shape: (batch_size, n_targets, T)
    targets = torch.stack(target_indices, dim=0)

    return context, targets

# Step 7 - Predictor
class Predictor(nn.Module):
    """
    Narrow Transformer predictor for I-JEPA.

    The predictor receives context representations and predicts
    target representations for multiple target blocks.

    Each target block is processed as a separate sequence consisting
    of the context tokens followed by the target mask tokens.

    Input:
        context_tokens: (B, K, enc_dim)
        context_idx:    (B, K)
        target_idx:     (B, M, T)

    Output:
        Predictions:   (B, M, T, out_dim)

    Each target mask token is constructed as:

        mask_token + positional_embedding(target_patch)

    The same learnable mask token is shared across all target patches.
    """

    def __init__(
        self,
        enc_dim=64,
        dim=32,
        depth=2,
        n_heads=4,
        grid=8,
        out_dim=None,
        mlp_ratio=2.0
    ):
        super().__init__()

        # 1. Project context encoder representations
        # from enc_dim to the narrower predictor dimension.
        self.proj_in = nn.Linear(enc_dim, dim)

        # 2. Create one learnable mask token shared by
        # every target patch and target block.
        self.mask_token = nn.Parameter(torch.zeros(dim))

        # 3. Generate and register fixed 2D positional embeddings.
        # Shape: (grid * grid, dim)
        self.register_buffer(
            "pos",
            pos_embed_2d(grid, dim)
        )

        # 4. Create the predictor Transformer blocks.
        self.blocks = nn.ModuleList(
            [
                Block(dim, n_heads, mlp_ratio)
                for _ in range(depth)
            ]
        )

        # 5. Apply final layer normalization.
        self.norm = nn.LayerNorm(dim)

        # 6. Project predictions back to the target encoder width,
        # or to out_dim when an alternative output dimension is given.
        self.proj_out = nn.Linear(
            dim,
            enc_dim if out_dim is None else out_dim
        )

    def forward(self, context_tokens, context_idx, target_idx):
        """
        Predict representations for every target patch.

        Args:
            context_tokens (torch.Tensor):
                Context encoder output of shape (B, K, enc_dim).

            context_idx (torch.Tensor):
                Patch indices of context tokens, shape (B, K).

            target_idx (torch.Tensor):
                Patch indices of target blocks, shape (B, M, T).

        Returns:
            torch.Tensor:
                Predicted target representations of shape
                (B, M, T, out_dim).

        Each target block is processed independently using a
        sequence containing the context tokens and that block's
        target mask tokens.
        """

        # Extract batch size, number of context tokens,
        # number of target blocks, and target block size.
        B, K, _ = context_tokens.shape
        _, M, T = target_idx.shape

        # -----------------------------------------------------
        # 1. Project context representations into predictor width.
        # -----------------------------------------------------

        # Project encoder representations from enc_dim to dim.
        # Shape: (B, K, dim)
        x = self.proj_in(context_tokens)

        # Add positional embeddings corresponding to the
        # original locations of the context patches.
        # Shape: (B, K, dim)
        x = x + self.pos[context_idx]

        # -----------------------------------------------------
        # 2. Construct target mask tokens.
        # -----------------------------------------------------

        # Add the positional embedding of each target patch
        # to the shared learnable mask token.
        #
        # self.mask_token: (dim,)
        # self.pos[target_idx]: (B, M, T, dim)
        #
        # Result: (B, M, T, dim)
        mask_tokens = (
            self.mask_token
            + self.pos[target_idx]
        )

        # -----------------------------------------------------
        # 3. Create one sequence for every target block.
        # -----------------------------------------------------

        # Repeat the context sequence once for each target block.
        #
        # The resulting batch ordering is:
        # image 0, block 0
        # image 0, block 1
        # ...
        # image 1, block 0
        # image 1, block 1
        # ...
        #
        # Shape: (B * M, K, dim)
        context_sequences = x.repeat_interleave(M, dim=0)

        # Flatten the batch and target-block dimensions.
        # Shape: (B * M, T, dim)
        mask_sequences = mask_tokens.reshape(
            B * M,
            T,
            self.pos.shape[-1]
        )

        # Concatenate context tokens and target mask tokens.
        # Each sequence contains K + T tokens.
        # Shape: (B * M, K + T, dim)
        sequences = torch.cat(
            [context_sequences, mask_sequences],
            dim=1
        )

        # -----------------------------------------------------
        # 4. Process the sequences through predictor blocks.
        # -----------------------------------------------------

        for block in self.blocks:
            sequences = block(sequences)

        # Apply final layer normalization.
        sequences = self.norm(sequences)

        # -----------------------------------------------------
        # 5. Extract the target mask token representations.
        # -----------------------------------------------------

        # The first K positions belong to context tokens.
        # The remaining T positions belong to target mask tokens.
        #
        # Shape: (B * M, T, dim)
        predictions = sequences[:, K:, :]

        # Project predictions back to the target representation
        # dimension.
        # Shape: (B * M, T, out_dim)
        predictions = self.proj_out(predictions)

        # Restore batch and target-block dimensions.
        # Shape: (B, M, T, out_dim)
        predictions = predictions.reshape(
            B,
            M,
            T,
            -1
        )

        return predictions

# Step 8 - target_blocks
def target_blocks(target_encoder, images, targets):
    """
    Extract target-patch representations from the target encoder.

    The target encoder processes the entire image first.
    Target representations are then selected using the provided
    target patch indices.

    No gradients are tracked during this operation.

    Args:
        target_encoder (nn.Module):
            Target Vision Transformer encoder.

        images (torch.Tensor):
            Input images of shape (B, C, H, W).

        targets (torch.Tensor):
            Target patch indices of shape (B, M, T), where:
                B = batch size
                M = number of target blocks
                T = number of patches per target block

    Returns:
        torch.Tensor:
            Target representations of shape (B, M, T, d),
            where d is the target encoder embedding dimension.
            The returned tensor has requires_grad=False.
    """

    # Disable gradient tracking for the target encoder.
    # The target encoder is updated through EMA, not backpropagation.
    with torch.no_grad():

        # Run the target encoder on the entire image.
        # Shape: (B, N, d)
        target_tokens = target_encoder(images)

        # Extract representations corresponding to the target patches.
        # Shape: (B, M, T, d)
        selected_targets = take_patches(
            target_tokens,
            targets
        )

    return selected_targets


def pixel_targets(images, targets, patch=4):
    """
    Extract raw pixel values corresponding to target patches.

    Images are first divided into flattened patches.
    The patches specified by targets are then selected.

    Args:
        images (torch.Tensor):
            Input images of shape (B, C, H, W).

        targets (torch.Tensor):
            Target patch indices of shape (B, M, T).

        patch (int):
            Patch size used to divide the images.

    Returns:
        torch.Tensor:
            Raw pixel targets of shape
            (B, M, T, C * patch * patch).
    """

    # Convert each image into a sequence of flattened patches.
    # Shape: (B, N, C * patch * patch)
    patches = patchify(images, patch)

    # Select the patches corresponding to the target indices.
    # Shape: (B, M, T, C * patch * patch)
    selected_pixels = take_patches(
        patches,
        targets
    )

    return selected_pixels

# Step 9 - ijepa_loss
def ijepa_loss(pred, target):
    """
    Compute the I-JEPA loss between predicted and target representations.

    Args:
        pred (torch.Tensor): Predicted representations of shape
                             (B, M, T, d).

        target (torch.Tensor): Target representations of shape
                               (B, M, T, d).

    Returns:
        torch.Tensor: Scalar loss averaged over the batch.

    For each image, the loss is:

        L_b = (1 / M) * sum_i sum_j ||pred[b, i, j]
                                           - target[b, i, j]||^2

    The final loss is the mean of L_b over all images.

    Squared L2 distances are summed over both the embedding
    dimensions and the patches within each target block.
    """

    # Ensure that predictions and targets have identical shapes.
    if pred.shape != target.shape:
        raise ValueError(
            "pred and target must have the same shape."
        )

    # Calculate the element-wise squared difference.
    # Shape: (B, M, T, d)
    squared_diff = (pred - target) ** 2

    # Sum squared differences across the embedding dimension.
    # Shape: (B, M, T)
    patch_loss = squared_diff.sum(dim=-1)

    # Sum the patch losses within each target block.
    # Shape: (B, M)
    block_loss = patch_loss.sum(dim=-1)

    # Average across all target blocks for each image.
    # Shape: (B,)
    image_loss = block_loss.mean(dim=1)

    # Average across the batch to obtain a scalar loss.
    loss = image_loss.mean()

    return loss

# Step 10 - ema_update
import copy


def init_target_encoder(encoder):
    """
    Create an independent target encoder initialized with the
    same parameters as the context encoder.

    Every target encoder parameter has requires_grad=False.
    The target encoder is updated using EMA rather than
    gradient-based optimization.

    Args:
        encoder (nn.Module): Context (online) encoder.

    Returns:
        nn.Module: An independent copy of the encoder with
                   gradients disabled.
    """

    # Create a completely independent copy of the context encoder.
    target = copy.deepcopy(encoder)

    # Disable gradient computation for every target parameter.
    for parameter in target.parameters():
        parameter.requires_grad_(False)

    return target


def momentum_at(step, total_steps, base=0.996, final=1.0):
    """
    Calculate the EMA momentum for a given training step.

    The momentum increases linearly from `base` to `final`
    throughout training.

    Args:
        step (int): Current training step, counted from zero.
        total_steps (int): Total number of training steps.
        base (float): Initial EMA momentum.
        final (float): Final EMA momentum.

    Returns:
        float: EMA momentum for the current training step.

    Formula:
        m(step) = base + (final - base) * step / total_steps
    """

    if total_steps <= 0:
        raise ValueError("total_steps must be a positive integer.")

    # Linearly interpolate between the initial and final momentum.
    momentum = base + (final - base) * (step / total_steps)

    return float(momentum)


def ema_update(target, online, momentum):
    """
    Update the target encoder using the exponential moving average
    of the online (context) encoder parameters.

    The update is performed in-place without tracking gradients.

    Args:
        target (nn.Module): Target encoder to update.
        online (nn.Module): Online/context encoder.
        momentum (float): EMA momentum value.

    Update rule:
        target_param = momentum * target_param
                       + (1 - momentum) * online_param

    Returns:
        None

    The online encoder remains unchanged.
    """

    # Update target parameters without tracking gradients.
    with torch.no_grad():

        # Corresponding parameters of both encoders are updated
        # using the same ordering.
        for target_param, online_param in zip(
            target.parameters(),
            online.parameters()
        ):

            # Apply the exponential moving average update in-place.
            target_param.mul_(momentum).add_(
                online_param,
                alpha=1.0 - momentum
            )

# Step 11 - train_ijepa
def lr_at(step, total_steps, warmup_steps, base_lr, start_lr, final_lr):
    """
    Calculate the learning rate using linear warmup followed
    by cosine decay.

    Args:
        step (int): Current training step, counted from zero.
        total_steps (int): Total number of training steps.
        warmup_steps (int): Number of warmup steps.
        base_lr (float): Peak learning rate.
        start_lr (float): Initial learning rate during warmup.
        final_lr (float): Final learning rate after cosine decay.

    Returns:
        float: Learning rate for the current training step.

    During warmup:
        lr = start_lr + (base_lr - start_lr) * step / warmup_steps

    After warmup:
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)

        lr = final_lr + (base_lr - final_lr)
             * 0.5 * (1 + cos(pi * p))
    """

    if total_steps <= 0:
        raise ValueError("total_steps must be positive.")

    if warmup_steps < 0:
        raise ValueError("warmup_steps cannot be negative.")

    # Linear learning-rate warmup.
    if step < warmup_steps:
        lr = start_lr + (
            (base_lr - start_lr) * step / warmup_steps
        )

    else:
        # Calculate progress through the cosine decay phase.
        p = (step - warmup_steps) / max(
            1,
            total_steps - warmup_steps
        )

        # Cosine decay from base_lr to final_lr.
        lr = final_lr + (
            (base_lr - final_lr)
            * 0.5
            * (1.0 + math.cos(math.pi * p))
        )

    return float(lr)


def train_ijepa(
    encoder,
    predictor,
    images,
    steps,
    batch_size=16,
    mask_fn=None,
    target_fn=None,
    base_lr=3e-3,
    warmup_steps=None,
    weight_decay=0.05,
    momentum=0.996,
    generator=None
):
    """
    Train the I-JEPA context encoder and predictor.

    The target encoder is initialized as a frozen copy of the
    context encoder and updated using an exponential moving average.

    Training procedure for each step:

        1. Calculate and set the learning rate.
        2. Sample a batch of images.
        3. Generate context and target masks.
        4. Obtain target representations.
        5. Encode the visible context patches.
        6. Predict representations for the target blocks.
        7. Calculate the I-JEPA loss.
        8. Backpropagate and update the online networks.
        9. Update the target encoder using EMA.

    Args:
        encoder (nn.Module): Online context encoder.
        predictor (nn.Module): Narrow I-JEPA predictor.
        images (torch.Tensor): Training images of shape (N, C, H, W).
        steps (int): Number of training iterations.
        batch_size (int): Number of images per training batch.
        mask_fn (callable, optional): Function that generates context
                                      and target masks. Defaults to
                                      multiblock_masks.
        target_fn (callable, optional): Optional function that generates
                                        alternative prediction targets.
                                        Defaults to target_blocks.
        base_lr (float): Peak learning rate for AdamW.
        warmup_steps (int, optional): Number of learning-rate warmup steps.
                                      Defaults to steps // 10.
        weight_decay (float): AdamW weight decay coefficient.
        momentum (float): Initial EMA momentum.
        generator (torch.Generator, optional): Random number generator
                                               for reproducible sampling.

    Returns:
        tuple:
            target_encoder (nn.Module): Trained EMA target encoder.
            losses (list): Python float loss values, one per step.
    """

    # ---------------------------------------------------------
    # 1. Configure default functions and training parameters.
    # ---------------------------------------------------------

    # Use the multi-block masking strategy by default.
    if mask_fn is None:
        mask_fn = multiblock_masks

    # Default to 10% of the total training steps for warmup.
    if warmup_steps is None:
        warmup_steps = steps // 10

    # Get the number of available training images.
    n = images.shape[0]

    if n <= 0:
        raise ValueError("images must contain at least one image.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if steps < 0:
        raise ValueError("steps cannot be negative.")

    # ---------------------------------------------------------
    # 2. Initialize the target encoder.
    # ---------------------------------------------------------

    # Create an independent copy of the online encoder.
    # All target encoder parameters have requires_grad=False.
    target_encoder = init_target_encoder(encoder)

    # The target encoder is used only to generate target features.
    target_encoder.eval()

    # ---------------------------------------------------------
    # 3. Configure the optimizer.
    # ---------------------------------------------------------

    # Train the context encoder and predictor.
    encoder.train()
    predictor.train()

    # AdamW optimizes both online networks.
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(predictor.parameters()),
        lr=base_lr,
        weight_decay=weight_decay
    )

    # Store one Python float loss per training step.
    losses = []

    # ---------------------------------------------------------
    # 4. Main training loop.
    # ---------------------------------------------------------

    for step in range(steps):

        # -----------------------------------------------------
        # A. Update the learning rate.
        # -----------------------------------------------------

        current_lr = lr_at(
            step,
            steps,
            warmup_steps,
            base_lr,
            base_lr / 10.0,
            base_lr / 1000.0
        )

        # Apply the learning rate to every optimizer group.
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        # -----------------------------------------------------
        # B. Sample a random batch of training images.
        # -----------------------------------------------------

        batch_indices = torch.randint(
            0,
            n,
            (batch_size,),
            generator=generator
        )

        x = images[batch_indices]

        # -----------------------------------------------------
        # C. Generate context and target masks.
        # -----------------------------------------------------

        context, target_idx = mask_fn(
            batch_size,
            encoder.grid,
            generator
        )

        # -----------------------------------------------------
        # D. Generate target representations.
        # -----------------------------------------------------

        if target_fn is None:

            # Standard I-JEPA:
            # Extract representations from the frozen EMA encoder.
            target_values = target_blocks(
                target_encoder,
                x,
                target_idx
            )

        else:

            # Alternative prediction targets, such as raw pixels.
            target_values = target_fn(
                x,
                target_idx
            )

        # -----------------------------------------------------
        # E. Encode only the visible context patches.
        # -----------------------------------------------------

        context_tokens = encoder(
            x,
            keep=context
        )

        # -----------------------------------------------------
        # F. Predict representations of all target blocks.
        # -----------------------------------------------------

        prediction = predictor(
            context_tokens,
            context,
            target_idx
        )

        # -----------------------------------------------------
        # G. Calculate the I-JEPA loss.
        # -----------------------------------------------------

        loss = ijepa_loss(
            prediction,
            target_values
        )

        # -----------------------------------------------------
        # H. Backpropagation and online network updates.
        # -----------------------------------------------------

        # Clear gradients from the previous training step.
        optimizer.zero_grad()

        # Backpropagate the loss through the online networks.
        loss.backward()

        # Update the context encoder and predictor.
        optimizer.step()

        # -----------------------------------------------------
        # I. Update the target encoder using EMA.
        # -----------------------------------------------------

        current_momentum = momentum_at(
            step,
            steps,
            momentum
        )

        ema_update(
            target_encoder,
            encoder,
            current_momentum
        )

        # -----------------------------------------------------
        # J. Record the training loss.
        # -----------------------------------------------------

        losses.append(float(loss.detach()))

    return target_encoder, losses

# Step 12 - linear_probe
def pooled_features(encoder, images, batch_size=500):
    """
    Extract frozen image representations using average pooling
    over all patch tokens.

    The encoder processes images in batches without tracking gradients.
    Its output patch representations are averaged to produce one
    feature vector per image.

    Args:
        encoder (nn.Module): Trained target encoder.
        images (torch.Tensor): Input images of shape (n, C, H, W).
        batch_size (int): Number of images processed per batch.

    Returns:
        torch.Tensor: Pooled image representations of shape (n, dim).

    The encoder is placed in evaluation mode and all computations
    are performed without gradient tracking.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    # Put the encoder in evaluation mode.
    encoder.eval()

    # Store the pooled representations from each batch.
    features = []

    # Disable gradient tracking during feature extraction.
    with torch.no_grad():

        # Process the images in batches.
        for i in range(0, images.shape[0], batch_size):

            batch = images[i:i + batch_size]

            # Encode all patches of the input images.
            # Shape: (batch_size, N, dim)
            tokens = encoder(batch)

            # Average-pool across the patch dimension.
            # Shape: (batch_size, dim)
            pooled = tokens.mean(dim=1)

            # Store the pooled representations.
            features.append(pooled)

    # Concatenate all batches in their original order.
    # Shape: (n, dim)
    return torch.cat(features, dim=0)


def linear_probe(
    train_x,
    train_y,
    test_x,
    test_y,
    n_classes,
    steps=300,
    lr=0.05
):
    """
    Evaluate frozen image representations using a linear classifier.

    The training features are standardized using their mean and
    standard deviation. The same statistics are applied to the
    test features.

    A zero-initialized linear classifier is trained using full-batch
    Adam optimization and cross-entropy loss.

    Args:
        train_x (torch.Tensor): Training features of shape (N, dim).
        train_y (torch.Tensor): Training labels of shape (N,).
        test_x (torch.Tensor): Test features of shape (N_test, dim).
        test_y (torch.Tensor): Test labels of shape (N_test,).
        n_classes (int): Number of classification classes.
        steps (int): Number of full-batch optimization steps.
        lr (float): Learning rate for Adam.

    Returns:
        float: Classification accuracy on the test set.

    The encoder features remain frozen. Only the linear classifier
    is trained.
    """

    # Ensure that the feature dimensions are compatible.
    if train_x.ndim != 2 or test_x.ndim != 2:
        raise ValueError("train_x and test_x must be 2D tensors.")

    if train_x.shape[1] != test_x.shape[1]:
        raise ValueError("Training and test feature dimensions must match.")

    if train_x.shape[0] != train_y.shape[0]:
        raise ValueError("Training features and labels must have matching lengths.")

    if test_x.shape[0] != test_y.shape[0]:
        raise ValueError("Test features and labels must have matching lengths.")

    if train_x.shape[0] == 0 or test_x.shape[0] == 0:
        raise ValueError("Training and test sets must not be empty.")

    # ---------------------------------------------------------
    # 1. Standardize the features using training statistics.
    # ---------------------------------------------------------

    # Calculate the mean and standard deviation of training features.
    mean = train_x.mean(dim=0)
    std = train_x.std(dim=0) + 1e-6

    # Apply the same normalization to training and test features.
    train_x = (train_x - mean) / std
    test_x = (test_x - mean) / std

    # Ensure labels are integer class indices.
    train_y = train_y.long()
    test_y = test_y.long()

    # ---------------------------------------------------------
    # 2. Initialize the linear classification head.
    # ---------------------------------------------------------

    dim = train_x.shape[1]

    head = nn.Linear(
        dim,
        n_classes
    ).to(device=train_x.device, dtype=train_x.dtype)

    # Initialize both weights and bias to zero.
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)

    # ---------------------------------------------------------
    # 3. Configure the Adam optimizer.
    # ---------------------------------------------------------

    optimizer = torch.optim.Adam(
        head.parameters(),
        lr=lr
    )

    # ---------------------------------------------------------
    # 4. Train the linear classifier.
    # ---------------------------------------------------------

    head.train()

    for _ in range(steps):

        # Calculate predictions using the standardized features.
        logits = head(train_x)

        # Calculate cross-entropy classification loss.
        loss = F.cross_entropy(logits, train_y)

        # Clear previous gradients.
        optimizer.zero_grad()

        # Backpropagate through the linear classifier.
        loss.backward()

        # Update the classifier parameters.
        optimizer.step()

    # ---------------------------------------------------------
    # 5. Evaluate classification accuracy on the test set.
    # ---------------------------------------------------------

    head.eval()

    with torch.no_grad():

        # Generate predictions for the test features.
        test_logits = head(test_x)

        # Select the class with the highest logit.
        predictions = test_logits.argmax(dim=1)

        # Calculate the fraction of correctly classified samples.
        accuracy = (predictions == test_y).float().mean()

    return float(accuracy.item())

# Step 13 - feature_spread
def feature_spread(feats):
    """
    Measure the spread and effective rank of image representations.

    Args:
        feats (torch.Tensor): Feature tensor of shape (n, d),
                              containing one representation per image.

    Returns:
        tuple:
            std (float): Mean standard deviation across features.
            rank (float): Effective rank of the centered feature matrix.

    The features are first centered by subtracting their mean
    across images.

    The standard deviation is calculated using the default
    unbiased estimator (torch.std(dim=0)).

    The effective rank is calculated using the singular values:

        p_k = sigma_k^2 / sum(sigma_i^2)

        rank = 1 / sum(p_k^2)

    If the total squared singular value energy is below 1e-12,
    the function returns (0.0, 0.0).
    """

    if feats.ndim != 2:
        raise ValueError("feats must have shape (n, d).")

    if feats.shape[0] == 0 or feats.shape[1] == 0:
        raise ValueError("feats must contain at least one image and one feature.")

    # ---------------------------------------------------------
    # 1. Center the feature representations.
    # ---------------------------------------------------------

    # Calculate the mean feature vector across all images.
    mean = feats.mean(dim=0, keepdim=True)

    # Subtract the mean from every feature vector.
    # Shape: (n, d)
    centered = feats - mean

    # ---------------------------------------------------------
    # 2. Calculate the mean feature standard deviation.
    # ---------------------------------------------------------

    # Calculate the unbiased standard deviation across images
    # independently for every feature dimension.
    # Then average across all feature dimensions.
    std = feats.std(dim=0).mean()

    # ---------------------------------------------------------
    # 3. Calculate the singular values of the centered matrix.
    # ---------------------------------------------------------

    singular_values = torch.linalg.svdvals(centered)

    # Square the singular values to obtain their energy.
    squared_singular_values = singular_values.square()

    # Calculate the total representation energy.
    total_energy = squared_singular_values.sum()

    # ---------------------------------------------------------
    # 4. Check for complete representation collapse.
    # ---------------------------------------------------------

    if total_energy.item() < 1e-12:
        return 0.0, 0.0

    # ---------------------------------------------------------
    # 5. Calculate the effective rank.
    # ---------------------------------------------------------

    # Normalize the squared singular values into probabilities.
    probabilities = squared_singular_values / total_energy

    # Effective rank = 1 / sum(p_k ** 2).
    effective_rank = 1.0 / probabilities.square().sum()

    # Return ordinary Python floats.
    return float(std.item()), float(effective_rank.item())

# Step 14 - baseline_masks
def baseline_masks(kind, batch_size, grid=8, generator=None, ratio=0.6):
    """
    Generate alternative context and target masks for I-JEPA.

    Supported strategies:

        1. rasterized:
           One quadrant is context; the other three are targets.

        2. block:
           One square target block is sampled, and all remaining
           patches form the context.

        3. random:
           Randomly selected patches form one target set, and all
           remaining patches form the context.

    Args:
        kind (str): "rasterized", "block", or "random".
        batch_size (int): Number of images in the batch.
        grid (int): Number of patches along each grid dimension.
        generator (torch.Generator, optional): Random number generator.
        ratio (float): Target fraction for block or random masking.

    Returns:
        tuple:
            context: Long tensor of shape (B, K), with increasing indices.
            targets: Long tensor of shape (B, M, T).

    Raises:
        ValueError: If the masking strategy is unsupported.
    """

    if kind not in ("rasterized", "block", "random"):
        raise ValueError(
            "kind must be 'rasterized', 'block', or 'random'."
        )

    if batch_size <= 0 or grid <= 0:
        raise ValueError("batch_size and grid must be positive.")

    N = grid * grid

    # ---------------------------------------------------------
    # 1. Rasterized masking
    # ---------------------------------------------------------
    if kind == "rasterized":

        if grid % 2 != 0:
            raise ValueError(
                "grid must be even for rasterized masking."
            )

        half = grid // 2

        # Generate four quadrants in top-left, top-right,
        # bottom-left, bottom-right order.
        quadrants = torch.stack([
            block_indices(0, 0, half, half, grid),
            block_indices(0, half, half, half, grid),
            block_indices(half, 0, half, half, grid),
            block_indices(half, half, half, half, grid)
        ])

        # Randomly select one context quadrant per image.
        q = torch.randint(
            0,
            4,
            (batch_size,),
            generator=generator
        )

        context = quadrants[q]

        # Select the remaining three quadrants as targets,
        # preserving their original quadrant ordering.
        all_quadrant_ids = torch.arange(4).expand(
            batch_size, -1
        )

        target_quadrant_ids = all_quadrant_ids[
            all_quadrant_ids != q.unsqueeze(1)
        ].reshape(batch_size, 3)

        targets = quadrants[target_quadrant_ids]

        return context, targets

    # ---------------------------------------------------------
    # 2. One large block masking
    # ---------------------------------------------------------
    elif kind == "block":

        # Calculate the square target block dimensions.
        h, w = block_shape(ratio, 1.0, grid)

        # Randomly sample valid top-left positions.
        top = torch.randint(
            0,
            grid - h + 1,
            (batch_size,),
            generator=generator
        )

        left = torch.randint(
            0,
            grid - w + 1,
            (batch_size,),
            generator=generator
        )

        # Generate target patch indices.
        target_block = block_indices(
            top, left, h, w, grid
        )

        targets = target_block.unsqueeze(1)

        # Mark the target patches.
        target_mask = torch.zeros(
            batch_size, N, dtype=torch.bool
        )

        target_mask.scatter_(
            1, target_block, True
        )

        # All remaining patches form the context.
        all_indices = torch.arange(N).expand(
            batch_size, -1
        )

        context = all_indices[
            ~target_mask
        ].reshape(batch_size, N - h * w)

        return context, targets

    # ---------------------------------------------------------
    # 3. Random patch masking
    # ---------------------------------------------------------
    else:

        # Calculate the number of target patches.
        # Round to the nearest integer, with halves rounded up.
        T = math.floor(ratio * N + 0.5)

        # Generate a random permutation of patch indices
        # independently for every image.
        order = torch.rand(
            batch_size,
            N,
            generator=generator
        ).argsort(dim=1)

        # Select the first T indices as the target patches.
        target_indices = order[:, :T]

        # Select all remaining indices as context patches.
        context = torch.sort(
            order[:, T:],
            dim=1
        ).values

        # IMPORTANT:
        # Sort target indices into increasing order.
        # This satisfies the Deep-ML requirement that the
        # target patch indices are also listed in increasing order.
        target_indices = torch.sort(
            target_indices,
            dim=1
        ).values

        # Add the target-block dimension.
        targets = target_indices.unsqueeze(1)

        return context, targets

