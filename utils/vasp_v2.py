"""VASP v2: VASP with reliability checks on every propagated superpixel.

v1 (utils/vasp.py) labels a whole superpixel with the majority class of any scribble pixel inside
it (purity >= 0.5, one pixel is enough) and takes every pixel with confidence >= 0.5 as a label.
With ~120 coarse superpixels on a 256x256 slice and neighbour slices ~10 mm apart (ACDC) this
puts many wrong labels into a CE term that has the same weight as the scribble loss.

v2 keeps the three VASP steps but makes each propagation step conservative:
  * finer partition (more coarse/fine segments) so a superpixel rarely crosses an organ border;
  * a superpixel is labelled only if it holds >= min_px scribble pixels of one class with purity
    >= min_purity;
  * intensity gate: the superpixel's mean intensity on the centre slice must lie within z_max
    standard deviations of that class's scribble intensities on the centre slice;
  * neighbour slices only contribute when SSIM(centre, neighbour) >= min_ssim;
  * pseudo label only where the enriched confidence >= tau (default 0.9).
"""
import numpy as np
from scipy import ndimage

from utils.vasp import VASP, _minmax


class VASPv2(VASP):
    # defaults = best setting of tools/vasp_diag.py on 300 ACDC training slices
    # (added-label accuracy 85.8 -> 95.9 %, wrong pixels -91 % vs v1)
    def __init__(self, num_classes=4, ignore_index=4, n_segments=500, n_segments_fine=1500,
                 compactness=10.0, edge_weight=1.0, complex_quantile=0.6, var_size=7,
                 min_purity=1.0, min_px=3, z_max=2.0, min_ssim=0.6, use_neighbors=True,
                 smooth_sigma=1.0, tau=0.9):
        super().__init__(num_classes=num_classes, ignore_index=ignore_index, n_segments=n_segments,
                         n_segments_fine=n_segments_fine, compactness=compactness, edge_weight=edge_weight,
                         complex_quantile=complex_quantile, var_size=var_size, min_purity=min_purity,
                         smooth_sigma=smooth_sigma, tau=tau)
        self.min_px, self.z_max, self.min_ssim, self.use_neighbors = min_px, z_max, min_ssim, use_neighbors

    def propagate_gated(self, sp, scribble, center, stats):
        n = int(sp.max()) + 1
        valid = scribble < self.C
        out = np.zeros((self.C,) + sp.shape, dtype=np.float32)
        if not valid.any():
            return out
        counts = np.bincount(sp[valid].astype(np.int64) * self.C + scribble[valid].astype(np.int64),
                             minlength=n * self.C).reshape(n, self.C)
        total = counts.sum(1)
        cstar = counts.argmax(1)
        purity = counts.max(1) / np.maximum(total, 1)
        keep = (counts.max(1) >= self.min_px) & (purity >= self.min_purity)
        if self.z_max > 0:
            sp_mean = ndimage.mean(center, labels=sp, index=np.arange(n))
            mu = np.array([stats[c][0] for c in cstar])
            sd = np.array([stats[c][1] for c in cstar])
            known = np.isfinite(mu)
            keep &= ~known | (np.abs(sp_mean - mu) <= self.z_max * np.maximum(sd, 0.02))
        lab = np.where(keep, cstar, -1)[sp]
        for c in range(self.C):
            out[c] = lab == c
        return out

    def __call__(self, images, scribbles):
        thick = _minmax(np.asarray(images, dtype=np.float32))
        scribbles = np.asarray(scribbles)
        center, own = thick[1], scribbles[1]
        stats = {}
        for c in range(self.C):
            v = center[own == c]
            stats[c] = (float(v.mean()), float(v.std())) if v.size >= 5 else (np.nan, np.nan)
        sp = self.partition(thick)
        Ws = []
        for k in range(3):
            if k != 1:
                if not self.use_neighbors:
                    Ws.append(np.zeros((self.C,) + sp.shape, dtype=np.float32))
                    continue
                from skimage.metrics import structural_similarity
                if structural_similarity(center, thick[k], data_range=1.0) < self.min_ssim:
                    Ws.append(np.zeros((self.C,) + sp.shape, dtype=np.float32))
                    continue
            Ws.append(self.propagate_gated(sp, scribbles[k], center, stats))
        prob = self.refine(thick, Ws)
        own_valid = own < self.C
        for c in range(self.C):
            prob[c][own_valid] = (own[own_valid] == c)
        conf = prob.max(0)
        label = prob.argmax(0).astype(np.int64)
        label[conf < self.tau] = self.ignore
        label[own_valid] = own[own_valid]
        return prob, label
