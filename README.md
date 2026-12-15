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

---

Built on Deep-ML.
