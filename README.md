# KL-Away Pipeline: Patient-level Machine Unlearning in Latent Diffusion Models

This repository contains the full pipeline corresponding to the paper:

> **Patient-level Machine Unlearning in Latent Diffusion Models: On the Limits of the Privacy-Utility Trade-off**
> Inês Cardoso, Tiago Filipe Sousa Gonçalves, Luís Filipe Teixeira, Wilson Silva
> *Medical Imaging with Deep Learning – Short Papers, 2026*
> [openreview.net/forum?id=x83b7ybcB1](https://openreview.net/forum?id=x83b7ybcB1)

---

## Overview

Generative models used to synthesize medical images for case-based explanations in Federated Learning settings can memorize and leak patient-identifiable information (PII). This pipeline addresses that risk by applying **machine unlearning** to a latent diffusion model, selectively removing the influence of memorized patients without full retraining — complying with GDPR's Right to Be Forgotten while preserving clinical utility.

The pipeline is illustrated below:

![Pipeline](pipeline.png)

### Pipeline Description

**Stage 1 — Synthetic Image Generation**

A Latent Diffusion Model (Medfusion) is trained on real chest X-ray data (D_t) from MIMIC-CXR-JPG. After training, the model is used to generate a synthetic dataset of chest X-rays conditioned on Cardiomegaly labels.

**Stage 2 — Patient Re-Identification Attack**

Each synthetic image X_s is passed through a two-stage re-identification attack to detect whether it leaks patient PII:

- The **Patient Retrieval Network** searches the real training set D_t and retrieves the top-1 most similar real image X_t using embedding-based nearest-neighbour search.
- The **Patient Verification Network** compares the pair (X_s, X_t) and outputs a similarity score. If the score exceeds **0.5**, the synthetic image is flagged as non-anonymous — i.e., it likely corresponds to the same patient as its top-1 real match.

**Stage 3 — Forget and Remain Set Construction**

Based on the verification results:

- **Remain set**: synthetic images with similarity score < 0.5 (anonymous) — the model should preserve its behaviour on these.
- **Forget set**: all *real training images* belonging to patients whose synthetic images scored > 0.5. This follows the dissertation's definition: if any synthetic image leaks a patient's PII, all of that patient's real training images are added to the Forget set.

**Stage 4 — Machine Unlearning**

The diffusion model is fine-tuned using the Forget and Remain sets with the combined objective:

```
L_total = α · L_forget + β · L_remain
```

The proposed **KL-Away** method drives the model's predictions on the Forget set away from a frozen copy of the original model (θ₀), erasing memorized patient information while the Remain loss preserves generative quality. An optional **saliency mask** (SalUn) restricts updates to only the parameters most responsible for memorization, improving the privacy–utility trade-off.

---

## Repositories

### 1.  [patient-retrieval-and-verification](https://github.com/inescardos/patient-retrieval-and-verification)

Trains and evaluates the two Siamese Networks used to detect memorized patients:

- **Patient Retrieval Network** — given a synthetic image, retrieves the most similar real training images using embedding-based nearest-neighbour search (KD-Tree).
- **Patient Verification Network** — given a (synthetic, real) image pair, predicts a similarity score indicating whether they belong to the same patient.

These models are applied to the full synthetic dataset to produce a verification results CSV (`score` per synthetic image), which feeds into the next stages.

---

### 2.  [forget-set-creation](https://github.com/inescardos/forget-set-creation)

Runs the re-identification attack pipeline on a synthetic dataset and builds the **Forget set** for unlearning.

| Step | Script | Description |
|------|--------|-------------|
| 1 | `compute_training_embeddings.py` | Computes retrieval embeddings for all real training images. |
| 2 | `search_nearest_image.py` | For each synthetic image, finds the closest real matches. |
| 3 | `verify_images.py` | Scores each synthetic–real pair using the verification model. |
| 4 | `filter_dataset.py` | Filters the synthetic dataset by anonymity threshold. |
| 5 | `create_forgetset.py` | Identifies synthetic images with score > 0.5, extracts the memorized patient IDs, and collects **all real training images** of those patients into `forget_set.csv`. |

Output: `forget_set.csv` — real training images of memorized patients, with Cardiomegaly labels.

---

### 3. [create-remain-set](https://github.com/inescardos/create-remain-set)

Builds the **Remain set** from the re-identification results.

Filters the verification output CSV to retain only synthetic images with similarity score **below 0.50** (i.e., anonymous images), outputting `filtered_images.csv` with `image_path` and `cardiomegaly_label` columns.

Output: `filtered_images.csv` — anonymous synthetic images used as the Remain set during unlearning.

---

### 4.  [medfusion-unlearn](https://github.com/inescardos/medfusion-unlearn)

Applies machine unlearning to the [Medfusion](https://github.com/mueller-franzes/medfusion) latent diffusion model using the Forget and Remain sets produced by the previous stages.

Implements the following unlearning methods:

- **KL-Away** *(proposed)*: maximizes KL divergence between the current model and a frozen copy of the original model on the Forget set. Under the Gaussian assumption of diffusion models this reduces to:
  ```
  L_forget = -½ · ‖ε̂_θ(x_f) − ε̂_θ₀(x_f)‖²
  ```
- **Gradient Ascent (GA)**: maximizes the standard diffusion loss on the Forget set.
- **Random Label (RL)**: conditions the model on the opposite class label for Forget samples.

A **saliency mask** (SalUn) can optionally be applied to restrict weight updates to only the parameters most responsible for memorization, offering a better privacy–utility trade-off.

The combined training objective is:
```
L_total = α · L_forget + β · L_remain
```

---

## Citation

```bibtex
@inproceedings{
    cardoso2026patientlevel,
    title={Patient-level Machine Unlearning in Latent Diffusion Models: On the Limits of the Privacy-Utility Trade-off},
    author={In{\^e}s Cardoso and Tiago Filipe Sousa Gon{\c{c}}alves and Luis Filipe Teixeira and Wilson Silva},
    booktitle={Medical Imaging with Deep Learning - Short Papers},
    year={2026},
    url={https://openreview.net/forum?id=x83b7ybcB1}
}
```
