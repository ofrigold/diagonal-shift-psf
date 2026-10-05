import argparse
import json
import os
import time
from datetime import datetime
import numpy as np
import torch
from params import get_params
from optics import bfp_grids, z_planes, diagonal_shifts, psfs
from loss import gram_loss

parser = argparse.ArgumentParser()
parser.add_argument('--preset', default='slm_680')
parser.add_argument('--out', default=None)
parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
parser.add_argument('--max_epochs', type=int, default=None)
parser.add_argument('--save_every_epoch', action='store_true')
args = parser.parse_args()

p = get_params(args.preset)
if args.max_epochs is not None:
    p['max_epochs'] = args.max_epochs
out = args.out or os.path.join('results', '%s_%s' % (args.preset, datetime.now().strftime('%Y-%m-%d_%H-%M-%S')))
os.makedirs(os.path.join(out, 'masks_per_epoch') if args.save_every_epoch else out, exist_ok=True)
with open(os.path.join(out, 'params.json'), 'w') as f:
    json.dump({**p, 'preset': args.preset}, f, indent=2)

torch.manual_seed(p['seed'])
dev = torch.device(args.device)
g = bfp_grids(p, dev)
z = z_planes(p, dev)
x, y = diagonal_shifts(p, dev)
mask = torch.nn.Parameter(torch.zeros(p['Hmask'], p['Hmask'], device=dev))
torch.save(mask.data.cpu(), os.path.join(out, 'mask_init.pt'))
opt = torch.optim.Adam([mask], lr=p['lr'])
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=p['lr_factor'], patience=p['lr_patience'],
                                                   min_lr=p['min_lr'])

losses, best, stall, t0 = [], float('inf'), 0, time.time()
for epoch in range(p['max_epochs']):
    opt.zero_grad()
    loss = gram_loss(psfs(mask, x, y, z, g, p['nphotons']), p)
    loss.backward()
    losses.append(loss.item())
    if args.save_every_epoch:
        torch.save(mask.data.cpu(), os.path.join(out, 'masks_per_epoch', 'mask_epoch_%d.pt' % epoch))
    if losses[-1] < best - p['min_delta']:
        best, stall = losses[-1], 0
        torch.save(mask.data.cpu(), os.path.join(out, 'mask_best.pt'))
    else:
        stall += 1
    opt.step()
    sched.step(losses[-1])
    print('epoch %d | loss %.5f | best %.5f | lr %.1e | %.1fs' % (epoch, losses[-1], best, opt.param_groups[0]['lr'],
                                                                 time.time() - t0), flush=True)
    if stall >= p['patience']:
        break

np.save(os.path.join(out, 'loss.npy'), np.array(losses))
print('done:', out)
