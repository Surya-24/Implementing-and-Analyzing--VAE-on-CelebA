# Variational Autoencoder (VAE) for Computer Vision

A PyTorch implementation of Variational Autoencoders (VAE) and β-VAE for image generation and latent space exploration on the CelebA dataset.

## Team Members
- Thota Bhuvana Chandra (10001026)
- Rachitha Chandra Bhanu (10000726)
- Sai Surya Mada (10000982)

## Overview

This project implements a convolutional Variational Autoencoder with the following features:

- **Standard VAE**: Classic VAE implementation for image reconstruction and generation
- **β-VAE Variants**: Explores different β values (2.0, 6.0) for improved disentanglement
- **Latent Space Exploration**: Visualization and interpolation in the learned latent space
- **CelebA Dataset**: Trained on celebrity face images

## Features

### Core Implementation
- Convolutional encoder-decoder architecture
- Reparameterization trick for backpropagation through stochastic nodes
- ELBO (Evidence Lower Bound) loss with reconstruction and KL divergence terms
- GPU acceleration support

### Experiments
- Training with different β values for KL divergence weighting
- Latent space visualization and analysis
- Image reconstruction comparison
- Smooth latent space interpolation between images
- Model checkpointing and loading utilities

## Requirements

```
torch
torchvision
numpy
matplotlib
PIL
tqdm
```

## Dataset

The project uses the CelebA (Celebrity Faces) dataset with:
- Images resized to 64x64 pixels
- Standard normalization (mean=0.5, std=0.5)
- Custom dataset loader with configurable train/val/test splits

### Dataset Setup
Place the CelebA dataset in the following structure:
```
/path/to/celeba/
  ├── img_align_celeba/
  │   ├── 000001.jpg
  │   ├── 000002.jpg
  │   └── ...
```

## Model Architecture

### Encoder
- Convolutional layers with increasing channels (3 → 32 → 64 → 128 → 256)
- Batch normalization and LeakyReLU activations
- Outputs mean (μ) and log-variance (log σ²) for latent distribution

### Decoder
- Transposed convolutional layers with decreasing channels (256 → 128 → 64 → 32 → 3)
- Batch normalization and ReLU activations
- Tanh output activation for pixel values in [-1, 1]

### Latent Space
- Configurable dimensionality (default: 128)
- Gaussian prior distribution N(0, I)

## Usage

### Training

```python
# Train standard VAE (β=1)
vae_base, history_base = train_vae(
    model=vae,
    train_loader=train_loader,
    val_loader=val_loader,
    epochs=EPOCHS,
    lr=LEARNING_RATE,
    device=device,
    beta=1.0,
    checkpoint_path="vae_base.pth"
)

# Train β-VAE variants
for beta in [2.0, 6.0]:
    vae_beta, history_beta = train_vae(
        model=ConvVAE(z_dim=Z_DIM).to(device),
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=EPOCHS,
        lr=LEARNING_RATE,
        device=device,
        beta=beta,
        checkpoint_path=f"vae_beta{beta}.pth"
    )
```

### Inference

```python
# Load a trained model
model, history = load_vae_from_ckpt("vae_base.pth", z_dim=128)

# Reconstruct images
with torch.no_grad():
    x_reconstructed = model(x_input)

# Generate new samples
z_random = torch.randn(batch_size, latent_dim).to(device)
x_generated = model.decode(z_random)

# Interpolate between images
latent_interpolation(model, test_loader, idxA=0, idxB=1, steps=12)
```

## Hyperparameters

- **Latent Dimension**: 128
- **Batch Size**: 64
- **Learning Rate**: 1e-4
- **Optimizer**: Adam
- **Epochs**: 50
- **β values**: 1.0 (standard), 2.0, 6.0

## Loss Function

The total loss is computed as:

```
Loss = Reconstruction Loss + β × KL Divergence

Where:
- Reconstruction Loss: Binary Cross-Entropy (BCE)
- KL Divergence: D_KL(q(z|x) || p(z))
- β: Weight for KL term (controls disentanglement)
```

## Experiments & Results

### 1. Image Reconstruction
Compare original images with their reconstructions across different β values to assess reconstruction quality vs. disentanglement trade-off.

### 2. Latent Space Visualization
- Plot latent dimensions to observe learned representations
- Analyze the structure and organization of the latent space

### 3. Interpolation
Smooth transitions between different faces by interpolating in latent space, demonstrating the continuity and meaningfulness of learned representations.

### 4. β-VAE Analysis
Compare how different β values affect:
- Reconstruction quality
- Latent space disentanglement
- Feature independence

## File Structure

```
.
├── vaeBMOV.ipynb          # Main notebook with implementation
├── README.md              # This file
├── vae_base.pth           # Trained standard VAE checkpoint
├── vae_beta2.0.pth        # β-VAE (β=2) checkpoint
└── vae_beta6.0.pth        # β-VAE (β=6) checkpoint
```

## Key Functions

- `ConvVAE`: Main VAE model class with encoder/decoder
- `vae_loss()`: Computes ELBO loss with configurable β
- `train_vae()`: Training loop with validation and checkpointing
- `reconstruct_samples()`: Visualizes original vs. reconstructed images
- `latent_interpolation()`: Creates smooth transitions between images
- `load_vae_from_ckpt()`: Loads saved model checkpoints

## Notes

- GPU training is recommended (CUDA device automatically detected)
- Model checkpoints are saved after each epoch
- Training history includes both training and validation losses
- Random seed (42) is set for reproducibility

## References

- [Auto-Encoding Variational Bayes (Kingma & Welling, 2013)](https://arxiv.org/abs/1312.6114)
- [β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework (Higgins et al., 2017)](https://openreview.net/forum?id=Sy2fzU9gl)

## License

This project is part of a Computer Vision portfolio assignment.
