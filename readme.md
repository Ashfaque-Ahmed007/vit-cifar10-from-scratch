# Vision Transformer from Scratch on CIFAR-10

A Vision Transformer (ViT) implemented from scratch in PyTorch and trained on CIFAR-10 without any pre-trained weights.

No built-in transformer modules are used (`nn.MultiheadAttention`, `nn.Transformer`, `nn.TransformerEncoder`). Patch embedding, scaled dot-product attention, multi-head self-attention, the transformer block, stochastic depth and weight initialization are all written by hand.

**Best result: 87.92% test accuracy** with a 2.69M parameter ViT trained for 200 epochs (Exp 6b).

---

## Contents

- [Repository structure](#repository-structure)
- [How to run](#how-to-run)
- [Model](#model)
- [Data](#data)
- [Training setup](#training-setup)
- [Experiments](#experiments)
- [Results](#results)
- [Findings](#findings)
- [Why train accuracy is lower than validation accuracy](#why-train-accuracy-is-lower-than-validation-accuracy)
- [Limitations and future work](#limitations-and-future-work)

---

## Repository structure

```
.
├── checkpoints/
│   ├── exp1_baseline/best.pth
│   ├── ...
│   └── exp6_mixup_200ep/best.pth   # best model
├── figures/
│   ├── overfit_test.png
│   ├── comparison.png
│   └── test_accuracy.png
├── README.md
│
└── vit-from-scratch-kaggle.ipynb   # full notebook with all outputs (final run)
```

`best.pth` is the checkpoint with the highest validation accuracy for each experiment. The `last.pth` files (full training state including optimizer, used for resuming) are not included because of their size.

## How to run

The notebook runs top to bottom with "Run All".

- **Colab:** [link to Colab notebook](https://colab.research.google.com/drive/1eYZfACOdtq4o6P1IRmS9Uvh5xGrGNEDa?usp=sharing)
- **Kaggle:** set Accelerator to GPU and turn Internet on (CIFAR-10 is downloaded by torchvision).

The final run was done on Kaggle (2x Tesla T4) because Colab's free GPU limits made the full set of experiments impractical there. The code is the same; with one GPU it simply runs without `DataParallel`. Paths are set in the data cell (`data_dir`, `checkpoint_dir`) and need to be changed when running outside Kaggle.

Every epoch the full training state is saved, so if a session stops, re-running the same experiment cell continues from the last epoch (`resume_from` in the data cell can point to checkpoints from a previous Kaggle version).

To evaluate the best model only:

```python
model = build_model(experiments["exp6_mixup_200ep"]).to(device)
checkpoint = torch.load("checkpoints/exp6_mixup_200ep/best.pth", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
test_loss, test_acc = evaluate(model, test_loader, nn.CrossEntropyLoss())
```

## Model

Default configuration (used in all experiments except 7 and 8):

| | |
|---|---|
| Image size | 32 x 32 |
| Patch size | 4 → 64 patches + 1 cls token = 65 tokens |
| Embedding dim | 192 |
| Depth | 6 transformer blocks |
| Heads | 3 (head dim 64) |
| MLP ratio | 4 (hidden dim 768) |
| Parameters | 2,693,578 |

Forward pass:

1. **Patchify**: `reshape` + `permute` turns `(B, 3, 32, 32)` into `(B, 64, 48)`, one row per 4x4x3 patch.
2. **Patch embedding**: a linear layer projects each patch to 192 dimensions.
3. **cls token and positional embedding**: a learnable cls token is prepended and a learnable positional embedding is added → `(B, 65, 192)`.
4. **6 transformer blocks** (Pre-LN):
   - `x = x + DropPath(MHSA(LayerNorm(x)))`
   - `x = x + DropPath(FFN(LayerNorm(x)))`
5. **Final LayerNorm**, take the cls token, **linear head** → 10 logits.

Implementation notes:

- **Attention** computes Q, K, V with one combined linear layer, splits them into heads, then `softmax(QKᵀ / √d_k) V`. Scaling by √d_k keeps the dot products from growing with the head dimension, which would otherwise push softmax into very peaked outputs with tiny gradients.
- **Pre-LN** (LayerNorm before attention/FFN instead of after the residual) is more stable to train from scratch and does not need a long warmup to work at all.
- **DropPath (stochastic depth)** drops the whole residual branch for a random subset of samples. The output is divided by `keep_prob` so the expected value is the same in training and evaluation. The drop rate increases linearly from 0 in the first block to the maximum in the last one.
- **Initialization**: linear weights from a truncated normal with std 0.02, biases at 0, LayerNorm at weight 1 / bias 0, cls token and positional embedding from a truncated normal with std 0.02.

Before the real experiments the model was checked by overfitting 100 training images (10 per class). It reaches 100% accuracy, which confirms that the model and training loop can learn.

![Overfit test](figures/overfit_test.png)

## Data

- CIFAR-10 training set (50,000 images) split into **45,000 train / 5,000 validation**, stratified by class, `random_state=42`.
- The official **10,000 image test set** is only used for the final evaluation. All decisions (which checkpoint to keep, which setup is best) are based on validation accuracy.
- Normalization with the CIFAR-10 channel mean and std.

Augmentations:

| Name | Transforms |
|---|---|
| Basic | RandomCrop(32, padding=4), RandomHorizontalFlip |
| Strong | Basic + RandAugment(num_ops=2, magnitude=9) + RandomErasing(p=0.25) |
| MixUp / CutMix | applied per batch on the GPU, one of the two chosen at random for each batch |

## Training setup

Same for every experiment unless the experiment changes it:

| | |
|---|---|
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.999) |
| Schedule | cosine decay to 1e-5 (with optional linear warmup from 1% of lr) |
| Batch size | 128 |
| Epochs | 100 (200 for Exp 6b) |
| Gradient clipping | max norm 1.0 |
| Precision | mixed precision (fp16 autocast + GradScaler) |
| Seed | 42 for every experiment |
| Hardware | Kaggle, 2x Tesla T4, `nn.DataParallel` |

Weight decay is not applied to biases, LayerNorm parameters, the cls token or the positional embedding. These are not "weights" in the usual sense and pulling them towards zero only hurts.

Label smoothing (when used) is applied to the training loss only. The validation loss is always plain cross-entropy so it can be compared across experiments.

## Experiments

Every experiment adds **one** change on top of the previous one, so the effect of each change can be seen on its own. Exp 7 and 8 are separate architecture checks built on Exp 6.

| Exp | Change | Group |
|---|---|---|
| 1 | Baseline: AdamW (lr 1e-3), cosine decay, no weight decay, basic augmentation | Optimization |
| 2 | + weight decay 0.05 | Regularization |
| 3 | + 10 epochs linear warmup | Optimization |
| 4 | + dropout 0.1, stochastic depth 0.1, label smoothing 0.1 | Regularization |
| 5 | + RandAugment + RandomErasing | Regularization |
| 6 | + MixUp / CutMix | Regularization |
| 6b | Exp 6 trained for 200 epochs instead of 100 | Optimization |
| 7 | Exp 6 with patch size 2 (256 tokens instead of 64) | Architecture |
| 8 | Exp 6 with a bigger model: dim 256, depth 8, 4 heads | Architecture |

## Results

Test accuracy is measured with each experiment's best checkpoint (highest validation accuracy).

| Exp | Params | Best Val Acc (epoch) | Test Acc | Change vs previous | Training time |
|---|---|---|---|---|---|
| 1 Baseline | 2.69M | 72.76% (48) | 71.67% | | 29 min |
| 2 + Weight decay | 2.69M | 75.74% (89) | 75.01% | +3.34 | 30 min |
| 3 + Warmup | 2.69M | 80.64% (85) | 80.55% | +5.54 | 29 min |
| 4 + Dropout / DropPath / LS | 2.69M | 82.62% (91) | 82.29% | +1.74 | 32 min |
| 5 + Strong augmentation | 2.69M | 84.56% (93) | 85.34% | +3.05 | 39 min |
| 6 + MixUp / CutMix | 2.69M | 81.64% (96) | 81.84% | −3.50 | 40 min |
| **6b Exp 6, 200 epochs** | **2.69M** | **88.08% (198)** | **87.92%** | **+2.58 vs Exp 5** | **82 min** |
| 7 Patch size 2 | 2.72M | 74.16% (99) | 74.08% | | 62 min |
| 8 Bigger model | 6.35M | 74.48% (100) | 74.64% | | 47 min |

Total time for all experiments: about 6.6 hours.

![Comparison](figures/comparison.png)

![Test accuracy](figures/test_accuracy.png)

## Findings

**The baseline overfits heavily.** Exp 1 reaches 96.9% train accuracy but only 72% validation accuracy, and its best validation accuracy is already at epoch 48. A ViT has much weaker built-in assumptions about images than a CNN (no locality, no translation equivariance apart from the patch grid), so on 45k images it memorizes quickly.

**Weight decay (+3.3)** limits the size of the weights and slows the memorization down.

**Warmup gives the largest single gain (+5.5).** At the start of training the model is random and AdamW's moment estimates are based on very few steps, so full-size updates at lr 1e-3 are unstable. Starting from 1% of the learning rate and increasing it over 10 epochs lets training settle first. Without warmup the model still trains, but ends up in a clearly worse solution.

**Dropout, stochastic depth and label smoothing (+1.7)** narrow the gap between train and validation further. Train accuracy drops from 99.9% to about 94%.

**Strong augmentation (+3.1)** helps the most among the regularizers. With RandAugment and RandomErasing the model can no longer memorize the training images, and validation accuracy becomes higher than accuracy on the augmented training images.

**MixUp / CutMix hurt at 100 epochs (−3.5) but win at 200 epochs.** At 100 epochs the validation accuracy of Exp 6 was still rising when the learning rate reached its minimum, so the model was undertrained rather than worse. With 200 epochs the same setup reaches 87.92%, 2.6 points above Exp 5. The comparison is not perfectly fair since Exp 5 was not re-run for 200 epochs (see limitations).

**Validation and test accuracy agree within about 1 point** for every experiment, so selecting checkpoints on validation accuracy did not overfit the validation set.

**Exp 7 and 8 are not conclusive.** Both were built on Exp 6, the most heavily regularized setup, and trained for only 100 epochs, which was already too short for Exp 6 itself. A model with 4x more tokens or 2.4x more parameters needs even longer to train, so these runs mainly show "undertrained", not "patch size 2 / a bigger model is worse". Patch size 2 was only about 1.5x slower per epoch than patch size 4, most likely because data loading with RandAugment on 4 CPU cores was the bottleneck rather than the GPU.

**Reproducibility.** Every experiment uses seed 42 and the same split. Re-running the notebook on the same hardware reproduced Exp 6, 6b, 7 and 8 exactly epoch by epoch.

## Why train accuracy is lower than validation accuracy

From Exp 4 onwards the training metrics are lower than the validation metrics. This is expected and is caused by how they are measured:

- **Label smoothing** means the training loss can never reach 0. With 10 classes and smoothing 0.1 the lowest possible loss is about 0.50.
- **Dropout and stochastic depth** are only active in training mode.
- **Strong augmentation** makes the training images harder than the clean validation images.
- **MixUp / CutMix** (Exp 6–8, 6b) mixes two images in every batch, but accuracy is measured against the original label of the first image. A perfect model would predict whichever image covers more of the mix, which matches the original label only about half the time. The highest reachable train accuracy is therefore around 55%, and the lowest reachable train loss around 0.91. The measured ~50% train accuracy is close to that limit.

For the same reason the "Overfitting Gap" plot (train acc − val acc) is only meaningful for Exp 1–4.

## Limitations and future work

- **Single seed.** Each experiment was run once. Differences of 3+ points are clear, smaller ones could change with another seed.
- **Exp 5 at 200 epochs** was not run because of GPU limits, so it is not certain how much of Exp 6b's gain comes from MixUp/CutMix and how much from training longer.
- **Exp 7 and 8 on top of Exp 5, or with longer training**, would be the fair way to test patch size and model size.
- **Self-supervised pretraining** (for example a masked autoencoder on the training images, then fine-tuning) is a natural next step for ViTs on small datasets. It was not done because of the GPU hours it needs.
- **Small inductive biases** such as a convolutional stem instead of the linear patch embedding usually help ViTs on CIFAR-10 a lot, but were left out to keep the model a plain ViT.
