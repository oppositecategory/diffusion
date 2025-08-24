## Diffusion Models (WIP)

PyTorch implementation of **Denoising Diffusion Probabilistic Models**  
Ho, Jain, Abbeel (NeurIPS 2020).

Current architecture includes a U-Net backbone with skip connections and multi-scale processing. Sinusoidal timestep embeddings are injected throughout the network. 
Single-GPU and multi-GPU (DDP) support. 

Future ideas:
- Implement DDIM for faster sampling
- Add bf16 support
- Add latent diffusion implementation
