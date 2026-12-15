"""
I-JEPA from Scratch in PyTorch: Predicting Target-Block Representations from One Context Block scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""I-JEPA at small scale on CPU: predict the representations of target blocks from one context block.

Story: generate synthetic images of four shapes with random size, position, brightness, stripes and pixel noise;
probe raw pixels and a randomly initialised encoder as references; pretrain a small ViT with I-JEPA (multi-block
masks, targets cut from the output of an EMA target encoder, the paper's loss); pretrain the same model to predict
raw pixels, and the same model with one baseline masking strategy; then probe every target encoder with a frozen
linear classifier on a semantic label (which shape) and a low-level label (which quarter holds the shape) and
measure the spread of its features. This is a small version for learning: sizes, data and schedules are this
project's own, and the closing section says which of the paper's reported effects showed up in this run and which
did not.
"""
import math
import copy
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


IMG, PATCH = 32, 4                 # 32 x 32 grey images, cut into 4 x 4 pixel patches
GRID = IMG // PATCH                # an 8 x 8 grid of 64 patches
SHAPES = ("square", "diamond", "plus", "cross")
QUARTERS = ("top left", "top right", "bottom left", "bottom right")


def make_images(n, generator=None, noise=0.6, texture=0.6):
    """n synthetic grey images with a semantic and a low-level label.

    Every image shows one shape drawn with lines 2.5 pixels wide: the outline of a square, the outline of a diamond,
    a plus or a diagonal cross. Its size (radius 7 to 11 pixels), position and brightness are random. Pixel-level
    nuisance detail is added on top: a striped texture with a random direction, frequency and phase, of amplitude
    `texture`, and independent Gaussian noise of standard deviation `noise` on every pixel.

    Returns (images, shape, quarter):
      images   float (n, 1, 32, 32)
      shape    long (n,): which shape, 0 .. 3 (see SHAPES), the semantic label
      quarter  long (n,): which quarter of the image holds the shape's centre, 0 .. 3 (see QUARTERS), the low-level label
    """
    g = generator
    shape = torch.randint(0, len(SHAPES), (n,), generator=g)
    r = 7.0 + 4.0 * torch.rand(n, generator=g)
    cx = r + 1 + (IMG - 2 * r - 2) * torch.rand(n, generator=g)
    cy = r + 1 + (IMG - 2 * r - 2) * torch.rand(n, generator=g)
    level = 1.8 + 1.2 * torch.rand(n, generator=g)
    theta = math.pi * torch.rand(n, generator=g)
    freq = 0.05 + 0.10 * torch.rand(n, generator=g)
    phase = 2 * math.pi * torch.rand(n, generator=g)
    pixel_noise = torch.randn(n, IMG, IMG, generator=g)
    coords = torch.arange(IMG, dtype=torch.float32) + 0.5
    ys, xs = torch.meshgrid(coords, coords, indexing="ij")
    ax = (xs - cx[:, None, None]).abs()
    ay = (ys - cy[:, None, None]).abs()
    big = torch.maximum(ax, ay)
    rr = r[:, None, None]
    w = 2.5
    drawn = torch.stack([
        (big <= 0.75 * rr) & (big >= 0.75 * rr - w),                     # square outline
        (ax + ay <= rr) & (ax + ay >= rr - w * math.sqrt(2)),            # diamond outline
        ((ax <= w / 2) | (ay <= w / 2)) & (big <= rr),                   # plus
        ((ax - ay).abs() <= w / math.sqrt(2)) & (big <= 0.75 * rr),      # diagonal cross
    ], 1)
    obj = drawn.gather(1, shape[:, None, None, None].expand(n, 1, IMG, IMG)).squeeze(1).float()
    wave = xs * torch.cos(theta)[:, None, None] + ys * torch.sin(theta)[:, None, None]
    stripes = texture * torch.sin(2 * math.pi * freq[:, None, None] * wave + phase[:, None, None])
    images = obj * level[:, None, None] - 0.45 + stripes + noise * pixel_noise
    quarter = (cy >= IMG / 2).long() * 2 + (cx >= IMG / 2).long()
    return images[:, None], shape, quarter


POOL_SIZE = 4000        # unlabelled images for pretraining
PROBE_TRAIN, PROBE_TEST = 2000, 1000
STEPS = 2000            # training steps of every pretraining run
BATCH = 16
LR = 3e-3
BASELINE = "random"     # the baseline masking strategy run here: "block", "random" or "rasterized"

# Shape probe accuracy from saved runs of this script's recipe on the site's image with seeds 0, 1 and 2 (the seed
# sets the initial weights and the stream of batches and masks; seed 0 is the seed of this script). They are quoted,
# not recomputed: the script has time for one seed. None marks a seed-0 value this script measures itself.
SAVED_RUNS = [
    ("random encoder", None, 0.567, 0.574),
    ("I-JEPA, multi-block masks", None, 0.503, 0.546),
    ("pixel targets", None, 0.500, 0.547),
    ("block masking", 0.550, 0.477, 0.569),
    ("random masking", 0.666, 0.644, 0.617),
    ("rasterized masking", 0.594, 0.538, 0.624),
]
DATA_SEED = 999
MARGIN = 0.03           # about two standard errors of an accuracy measured on 1000 test images


def masks_picture(context, targets, grid=GRID):
    """One image's masks as rows of text: C context patch, 1-4 target block (the higher number wins), . neither."""
    cells = ["."] * (grid * grid)
    for i, block in enumerate(targets.tolist()):
        for j in block:
            cells[j] = str(i + 1)
    for j in context.tolist():
        cells[j] = "C"
    return ["".join(cells[r * grid:(r + 1) * grid]) for r in range(grid)]


def evaluate(encoder, probe_train, probe_test):
    """Frozen linear probes on the average-pooled output, and the spread of the test features."""
    train_x = pooled_features(encoder, probe_train[0])
    test_x = pooled_features(encoder, probe_test[0])
    shape = linear_probe(train_x, probe_train[1], test_x, probe_test[1], len(SHAPES))
    quarter = linear_probe(train_x, probe_train[2], test_x, probe_test[2], len(QUARTERS))
    std, rank = feature_spread(test_x)
    return {"shape": shape, "quarter": quarter, "std": std, "rank": rank}


def row(name, r):
    return f"      {name:34s} {r['shape']:6.3f} {r['quarter']:8.3f}   {r['std']:6.3f} {r['rank']:5.1f}"


def verdict(a, b, margin=MARGIN):
    """Compare two accuracies measured on the same test images; differences inside the margin are not read."""
    if a > b + margin:
        return "shown"
    if a < b - margin:
        return "NOT shown, the order is reversed"
    return "NOT shown, no clear difference"


def pretrain(pool, mask_fn=None, pixels=False):
    """One pretraining run from the same initial weights and the same stream of batches and masks."""
    torch.manual_seed(0)
    encoder = Encoder()
    predictor = Predictor(out_dim=PATCH * PATCH if pixels else None)
    t = time.time()
    target_encoder, losses = train_ijepa(encoder, predictor, pool, STEPS, BATCH, mask_fn=mask_fn,
                                         target_fn=pixel_targets if pixels else None, base_lr=LR,
                                         generator=torch.Generator().manual_seed(1))
    return target_encoder, losses, time.time() - t


def main():
    # One thread: these models are small, and the run time stays close from one machine to the next.
    torch.set_num_threads(1)
    t0 = time.time()
    g = torch.Generator().manual_seed(DATA_SEED)
    pool = make_images(POOL_SIZE, g)[0]
    probe_train = make_images(PROBE_TRAIN, g)
    probe_test = make_images(PROBE_TEST, g)

    # ---- 1. data, model and masks ----
    torch.manual_seed(0)
    init = Encoder()
    n_enc = sum(p.numel() for p in init.parameters())
    n_pred = sum(p.numel() for p in Predictor().parameters())
    counts = torch.bincount(probe_test[1], minlength=4).tolist()
    print(f"[1] Data: {POOL_SIZE} unlabelled {IMG} x {IMG} images for pretraining; {PROBE_TRAIN} labelled images to fit the probes and")
    print(f"    {PROBE_TEST} held-out images to score them. Semantic label: the shape ({', '.join(SHAPES)}; test counts {counts}).")
    print("    Low-level label: the quarter of the image that holds the shape's centre. Chance is 0.25 for both.")
    print(f"    Encoder: a ViT of width {init.dim}, {len(init.blocks)} blocks, {init.grid} x {init.grid} = {init.grid ** 2} patches of {PATCH} x {PATCH} pixels,"
          f" no [cls] token, {n_enc:,} parameters.")
    print(f"    Predictor: width {Predictor().proj_in.out_features}, {len(Predictor().blocks)} blocks, {n_pred:,} parameters. (Paper: ViT-B to ViT-G encoders, predictor width 384.)")
    context, targets = multiblock_masks(1, GRID, torch.Generator().manual_seed(3))
    print(f"    One multi-block mask: {targets.shape[1]} target blocks of {targets.shape[2]} patches, {context.shape[1]} context patches"
          " (C context, 1-4 targets, . neither):")
    for line in masks_picture(context[0], targets[0]):
        print("      " + line)

    # ---- 2. references ----
    flat_train = probe_train[0].reshape(PROBE_TRAIN, -1)
    flat_test = probe_test[0].reshape(PROBE_TEST, -1)
    raw = {"shape": linear_probe(flat_train, probe_train[1], flat_test, probe_test[1], 4),
           "quarter": linear_probe(flat_train, probe_train[2], flat_test, probe_test[2], 4)}
    ref_init = evaluate(init, probe_train, probe_test)
    print("\n[2] References. Linear probe accuracy on the held-out images, and the spread of the features:")
    print(f"      {'':34s} {'shape':>6s} {'quarter':>8s}   {'std':>6s} {'rank':>5s}")
    print(f"      {'raw pixels (1024 numbers)':34s} {raw['shape']:6.3f} {raw['quarter']:8.3f}")
    print(row("encoder at random initialisation", ref_init))
    print("    Every run below starts from this same random encoder, sees the same batches and is probed the same way.")

    # ---- 3. I-JEPA ----
    ijepa_enc, ijepa_losses, dt = pretrain(pool)
    ijepa = evaluate(ijepa_enc, probe_train, probe_test)
    print(f"\n[3] I-JEPA: multi-block masks, representation targets, {STEPS} steps of {BATCH} images ({dt:.0f}s).")
    print(f"    Loss (mean of 50 steps): {sum(ijepa_losses[:50]) / 50:.1f} at the start, {sum(ijepa_losses[-50:]) / 50:.1f} at the end."
          " The targets move with the EMA, so the loss is not a score.")
    print(row("I-JEPA target encoder", ijepa))

    # ---- 4. pixel targets ----
    pix_enc, pix_losses, dt = pretrain(pool, pixels=True)
    pix = evaluate(pix_enc, probe_train, probe_test)
    print(f"\n[4] The same model trained to predict the raw pixels of the target patches ({dt:.0f}s); loss "
          f"{sum(pix_losses[:50]) / 50:.1f} -> {sum(pix_losses[-50:]) / 50:.1f}.")
    print(row("pixel-target model, target encoder", pix))

    # ---- 5. baseline masking ----
    base_enc, base_losses, dt = pretrain(pool, mask_fn=lambda b, grid, gen: baseline_masks(BASELINE, b, grid, gen))
    base = evaluate(base_enc, probe_train, probe_test)
    c, t = baseline_masks(BASELINE, 1, GRID, torch.Generator().manual_seed(3))
    print(f"\n[5] The same I-JEPA with '{BASELINE}' masking: {t.shape[1]} target of {t.shape[2]} patches, {c.shape[1]} context patches ({dt:.0f}s).")
    print(row(f"{BASELINE} masking, target encoder", base))

    # ---- 6. what carried over ----
    print("\n[6] What this small run does and does not show (one seed; differences under "
          f"{MARGIN:.2f} are not read):")
    print(f"    - Representation targets beat pixel targets on the semantic probe: {ijepa['shape']:.3f} against {pix['shape']:.3f}:"
          f" {verdict(ijepa['shape'], pix['shape'])}.")
    print(f"      On the low-level probe: {ijepa['quarter']:.3f} against {pix['quarter']:.3f}: {verdict(ijepa['quarter'], pix['quarter'])}.")
    print("      (Paper, ViT-L/16, linear probe on 1% of ImageNet labels: 66.9% with representation targets, 40.7% with pixels.)")
    print(f"    - Multi-block masking beats '{BASELINE}' masking on the semantic probe: {ijepa['shape']:.3f} against {base['shape']:.3f}:"
          f" {verdict(ijepa['shape'], base['shape'])}.")
    print("      (Paper, ViT-B/16: multi-block 54.2%, rasterized 15.5%, block 20.2%, random 17.6%.)")
    print(f"    - I-JEPA learned something about shape beyond a random encoder: {ijepa['shape']:.3f} against {ref_init['shape']:.3f}:"
          f" {verdict(ijepa['shape'], ref_init['shape'])}.")
    print(f"    - I-JEPA keeps the low-level information: quarter probe {ijepa['quarter']:.3f}, random encoder {ref_init['quarter']:.3f}:"
          f" {'shown' if ijepa['quarter'] >= ref_init['quarter'] - MARGIN else 'NOT shown, it lost some'}.")
    complete = ijepa["std"] > 0.1 * ref_init["std"]
    print(f"    - No complete collapse (the same vector for every image): feature std {ijepa['std']:.3f}, {ref_init['std']:.3f} at"
          f" initialisation: {'shown' if complete else 'NOT shown, the features collapsed'}.")
    print(f"      Effective rank {ijepa['rank']:.1f} of {init.dim} directions ({ref_init['rank']:.1f} at initialisation):"
          f" {'the features use fewer directions than a random encoder, a partial (dimensional) collapse' if ijepa['rank'] < ref_init['rank'] else 'no sign of dimensional collapse'}.")
    live = {"random encoder": ref_init["shape"], "I-JEPA, multi-block masks": ijepa["shape"],
            "pixel targets": pix["shape"], f"{BASELINE} masking": base["shape"]}
    runs = {name: (live.get(name, s0), s1, s2) for name, s0, s1, s2 in SAVED_RUNS}
    print("    Shape probe over three seeds: seed 0 is this run (the strategies it did not train are quoted from a saved")
    print("    run of the same seed), seeds 1 and 2 are quoted from saved runs of the same recipe:")
    for name, accs in runs.items():
        print(f"      {name:28s} " + "  ".join(f"{a:.3f}" for a in accs))
    multi = runs["I-JEPA, multi-block masks"]
    for name in ("random encoder", "pixel targets", "block masking", "random masking", "rasterized masking"):
        other = runs[name]
        wins = sum(verdict(a, b) == "shown" for a, b in zip(multi, other))
        losses = sum(verdict(a, b) == "NOT shown, the order is reversed" for a, b in zip(multi, other))
        print(f"      multi-block I-JEPA ahead of {name}: {wins} of 3 seeds, behind: {losses} of 3.")
    print("    At this scale the effects are fragile: the paper's direction appears in some seeds and not in others, and")
    print("    random masking was the most reliable strategy here. One seed is an observation, not a law. Another CPU or")
    print("    thread count also changes the order of floating-point sums and with it the training path, so your numbers")
    print("    will differ from the ones in the project description.")
    print(f"\n[done in {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()

