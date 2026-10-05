import argparse
import json
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from PIL import Image
from optics import bfp_grids, z_planes, psfs, crop
from loss import blur

parser = argparse.ArgumentParser()
parser.add_argument('--run', required=True)
parser.add_argument('--out', default=None)
parser.add_argument('--window', type=int, default=41)
parser.add_argument('--until', type=int, default=250)
parser.add_argument('--upsample', type=int, default=4)
args = parser.parse_args()

with open(os.path.join(args.run, 'params.json')) as f:
    p = json.load(f)
out = args.out or os.path.join(args.run, 'figures')
os.makedirs(out, exist_ok=True)
g = bfp_grids(p)
z = z_planes(p)
zero = torch.zeros(p['n_planes'])
circ = g['circ'].numpy() > 0
rows, cols = np.where(circ)
r0, r1, c0, c1 = rows.min() - 4, rows.max() + 5, cols.min() - 4, cols.max() + 5
center = ((cols.min() + cols.max()) / 2 - c0, (rows.min() + rows.max()) / 2 - r0)
radius = (cols.max() - cols.min() + 1) / 2
z_rel = np.round((z - p['NFP']).numpy(), 1) + 0.
loss = np.load(os.path.join(args.run, 'loss.npy'))[:args.until + 1]
n = p['n_planes']


def column(mask):
    with torch.no_grad():
        return crop(blur(psfs(mask, zero, zero, z, g, p['nphotons']), p), args.window, args.window).numpy()


def phase(mask):
    m = mask[r0:r1, c0:c1]
    cs = torch.nn.functional.interpolate(torch.stack([torch.cos(m), torch.sin(m)])[None], scale_factor=args.upsample,
                                         mode='bicubic', align_corners=False)[0]
    return torch.atan2(cs[1], cs[0]).numpy()


def scalebar(ax, um=2):
    ax.add_artist(AnchoredSizeBar(ax.transData, um / p['pixel_size_FOV'], '%d $\\mu m$' % um, 'lower right',
                                  pad=0.4, color='white', frameon=False, size_vertical=0.6))


def frame(mask, it):
    fig = plt.figure(figsize=(14, 6.4), dpi=80)
    top = fig.add_gridspec(1, 2, width_ratios=[1, 2.4], left=0.03, right=0.97, top=0.88, bottom=0.47, wspace=0.12)
    ax = fig.add_subplot(top[0], xticks=[], yticks=[])
    h, w = r1 - r0, c1 - c0
    im = ax.imshow(phase(mask), vmin=-np.pi, vmax=np.pi, cmap='twilight_shifted', extent=(-0.5, w - 0.5, h - 0.5, -0.5))
    im.set_clip_path(Circle(center, radius, transform=ax.transData))
    for s in ax.spines.values():
        s.set_visible(False)
    cb = plt.colorbar(im, ax=ax, shrink=0.85, ticks=[-np.pi, 0, np.pi])
    cb.ax.set_yticklabels(['$-\\pi$', '0', '$\\pi$'])
    ax.set_title('Phase mask')
    ax = fig.add_subplot(top[1])
    ax.plot(np.arange(len(loss)), loss, color='0.8', lw=1.5)
    ax.plot(np.arange(it + 1), loss[:it + 1], color='C0', lw=2)
    ax.plot(it, loss[it], 'o', color='C3', ms=7)
    ax.set_xlim(0, len(loss))
    pad = 0.05 * (loss.max() - loss.min())
    ax.set_ylim(loss.min() - pad, loss.max() + pad)
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Gram loss')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    bottom = fig.add_gridspec(1, n, left=0.02, right=0.98, top=0.33, bottom=0.02, wspace=0.08)
    col = column(mask)
    for j in range(n):
        ax = fig.add_subplot(bottom[j], xticks=[], yticks=[])
        ax.imshow(col[j])
        ax.set_title('z = %.1f $\\mu m$' % z_rel[j])
    scalebar(ax)
    fig.suptitle('Iteration %d' % it, fontsize=15)
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return img


last = len(loss) - 1
epochs = sorted(set(list(range(0, min(30, last))) + list(range(30, last, 4)) + [last]))
frames = [frame(torch.load(os.path.join(args.run, 'masks_per_epoch', 'mask_epoch_%d.pt' % e)), e) for e in epochs]
probe = Image.new('RGB', (frames[0].width, 3 * frames[0].height))
for i, f in enumerate([frames[0], frames[len(frames) // 4], frames[-1]]):
    probe.paste(f, (0, i * f.height))
pal = probe.quantize(colors=255, method=Image.MEDIANCUT)
frames = [f.quantize(palette=pal, dither=Image.NONE) for f in frames]
frames[0].save(os.path.join(out, 'convergence.gif'), save_all=True, append_images=frames[1:],
               duration=[120] * (len(frames) - 1) + [2500], loop=0, optimize=True)
