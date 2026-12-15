# I-JEPA from Scratch in PyTorch: Predicting Target-Block Representations from One Context Block

I-JEPA (Assran et al., 2023) learns image representations without labels and without hand-made image augmentations: from one context block of an image it predicts the representations of several target blocks of the same image, and the targets come from a target encoder that is a moving average of the context encoder. This project builds it from scratch in PyTorch at CPU size. The paper states the method in words, prints one equation (the loss) and lists its settings. What it leaves open (block placement, the network insides, the data, the sizes) is this project's own small version.

You build a Vision Transformer without a [cls] token that can run on any subset of patches; the multi-block mask sampler (four target blocks of scale 0.15 to 0.2 and aspect ratio 0.75 to 1.5, one context block of scale 0.85 to 1.0, every target patch removed from the context); a narrow predictor whose mask tokens are a shared vector plus a positional embedding, run once per target block; targets cut from the output of the target encoder; the loss in the paper's printed form; the moving-average target encoder with momentum rising from 0.996 to 1.0; and the training loop with AdamW, warmup and a cosine schedule.

Then you evaluate with a frozen linear probe on the average-pooled target encoder output, a measure of collapse, and the paper's alternative masking strategies. The data are synthetic 32 x 32 images of four shapes with random size, position, brightness, stripes and pixel noise. The semantic label is the shape, the low-level label is the quarter that holds it.

In one run of the final script on the site's CPU image (3 minutes, one seed), the shape probe reached 0.659 for I-JEPA, against 0.519 for the same model trained to predict pixels, 0.572 for the random encoder it started from and 0.377 for raw pixels. The quarter probe reached 0.822, against 0.771 and 0.801. Random masking gave 0.666 on shape, no clear difference from multi-block. The features did not collapse to one vector (standard deviation 0.293, 0.094 at the start), but they use few directions: effective rank 2.7 against 9.5.

Two more seeds of the same recipe tell a weaker story. I-JEPA reached 0.503 and 0.546 on shape, below the random encoder (0.567, 0.574) and level with pixel targets (0.500, 0.547). Over three seeds, multi-block masking clearly beat one large block once and random masking never. At this scale the paper's effects are fragile. Its reported results are far larger: 66.9% against 40.7% for representation against pixel targets, and 54.2% for multi-block masking against 15.5% to 20.2% for the other strategies (linear probes on 1% of ImageNet labels). On another CPU your numbers will differ.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** PatchEmbed
- [x] **2.** pos_embed_2d
- [x] **3.** Block
- [x] **4.** Encoder
- [x] **5.** block_indices
- [x] **6.** multiblock_masks
- [x] **7.** Predictor
- [x] **8.** target_blocks
- [x] **9.** ijepa_loss
- [x] **10.** ema_update
- [x] **11.** train_ijepa
- [x] **12.** linear_probe
- [x] **13.** feature_spread
- [x] **14.** baseline_masks

## Results

```
[1] Data: 4000 unlabelled 32 x 32 images for pretraining; 2000 labelled images to fit the probes and
    1000 held-out images to score them. Semantic label: the shape (square, diamond, plus, cross; test counts [265, 229, 251, 255]).
    Low-level label: the quarter of the image that holds the shape's centre. Chance is 0.25 for both.
    Encoder: a ViT of width 64, 4 blocks, 8 x 8 = 64 patches of 4 x 4 pixels, no [cls] token, 135,104 parameters.
    Predictor: width 32, 2 blocks, 21,376 parameters. (Paper: ViT-B to ViT-G encoders, predictor width 384.)
    One multi-block mask: 4 target blocks of 9 patches, 31 context patches (C context, 1-4 targets, . neither):
      222CCCCC
      222C444C
      222C444C
      CCCC444C
      CCCC111C
      C333111C
      C333CCCC
      C333CCCC

[2] References. Linear probe accuracy on the held-out images, and the spread of the features:
                                          shape  quarter      std  rank
      raw pixels (1024 numbers)           0.377    0.898
      encoder at random initialisation    0.572    0.801    0.094   9.5
    Every run below starts from this same random encoder, sees the same batches and is probed the same way.

[3] I-JEPA: multi-block masks, representation targets, 2000 steps of 16 images (69s).
    Loss (mean of 50 steps): 503.2 at the start, 210.1 at the end. The targets move with the EMA, so the loss is not a score.
      I-JEPA target encoder               0.640    0.814    0.295   4.0

[4] The same model trained to predict the raw pixels of the target patches (54s); loss 246.3 -> 213.5.
      pixel-target model, target encoder  0.559    0.755    0.031   1.4

[5] The same I-JEPA with 'random' masking: 1 target of 38 patches, 26 context patches (60s).
      random masking, target encoder      0.666    0.747    0.520   5.2

[6] What this small run does and does not show (one seed; differences under 0.03 are not read):
    - Representation targets beat pixel targets on the semantic probe: 0.640 against 0.559: shown.
      On the low-level probe: 0.814 against 0.755: shown.
      (Paper, ViT-L/16, linear probe on 1% of ImageNet labels: 66.9% with representation targets, 40.7% with pixels.)
    - Multi-block masking beats 'random' masking on the semantic probe: 0.640 against 0.666: NOT shown, no clear difference.
      (Paper, ViT-B/16: multi-block 54.2%, rasterized 15.5%, block 20.2%, random 17.6%.)
    - I-JEPA learned something about shape beyond a random encoder: 0.640 against 0.572: shown.
    - I-JEPA keeps the low-level information: quarter probe 0.814, random encoder 0.801: shown.
    - No complete collapse (the same vector for every image): feature std 0.295, 0.094 at initialisation: shown.
      Effective rank 4.0 of 64 directions (9.5 at initialisation): the features use fewer directions than a random encoder, a partial (dimensional) collapse.
    Shape probe over three seeds: seed 0 is this run (the strategies it did not train are quoted from a saved
    run of the same seed), seeds 1 and 2 are quoted from saved runs of the same recipe:
      random encoder               0.572  0.567  0.574
      I-JEPA, multi-block masks    0.640  0.503  0.546
      pixel targets                0.559  0.500  0.547
      block masking                0.550  0.477  0.569
      random masking               0.666  0.644  0.617
      rasterized masking           0.594  0.538  0.624
      multi-block I-JEPA ahead of random encoder: 1 of 3 seeds, behind: 1 of 3.
      multi-block I-JEPA ahead of pixel targets: 1 of 3 seeds, behind: 0 of 3.
      multi-block I-JEPA ahead of block masking: 1 of 3 seeds, behind: 0 of 3.
      multi-block I-JEPA ahead of random masking: 0 of 3 seeds, behind: 2 of 3.
      multi-block I-JEPA ahead of rasterized masking: 1 of 3 seeds, behind: 2 of 3.
    At this scale the effects are fragile: the paper's direction appears in some seeds and not in others, and
    random masking was the most reliable strategy here. One seed is an observation, not a law. Another CPU or
    thread count also changes the order of floating-point sums and with it the training path, so your numbers
    will differ from the ones in the project description.

[done in 193s]
```
