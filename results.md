# Results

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
