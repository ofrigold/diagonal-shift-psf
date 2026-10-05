# Diagonal-shift PSF for 3D lattice arrays

Learns a Fourier-plane phase mask that images a column of 7 emitters stacked in depth (Δz = 4.7 µm) as 7 compact spots, each shifted laterally along a diagonal in proportion to its depth, so all planes can be read from a single 2D image.

![convergence](results/demo/figures/convergence.gif)

Each plane's PSF is simulated with its emitter pre-shifted opposite to its target position, so a correct mask brings all 7 to the same spot. The loss is a soft minimum (log-sum-exp) over the pairwise cosine similarities in the Gram matrix of the 7 PSFs, which pushes up the least similar pair. Adam optimizes the pupil phase pixel-wise, starting from a flat mask.


```bash
python optimize.py --save_every_epoch
python make_figures.py --run results/<run>
```

Requires `torch`, `torchvision`, `numpy`, `matplotlib`, `pillow`.
