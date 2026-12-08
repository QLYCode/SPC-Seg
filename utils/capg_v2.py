"""CAPG v2: consistency-aware SAM/MedSAM prompts with a reliability gate.

What changes against the v1 path in train_weakly_supervised_spc_seg.py (utils/capg.py + step 5-8):
  1. Unlabeled pixels stay unlabeled.  v1 clamped the ignore value 4 into class C-1, so on
     ACDC/MSCMR the "scribble" of the last class covered the whole image.
  2. Background and unlabeled channels are never prompted.
  3. Box = class scribble U prediction components that touch the (dilated) scribble; the
     slack shrinks with the 1-D projection consistency CS of v1 (high CS -> tight box).
  4. Point prompts are actually used: positives on the class scribble, negatives on the
     scribbles of other classes inside the box (v1 produced points but never passed them).
  5. All prompts of one image go through the mask decoder in one call and SAM returns
     probabilities, not {class_id, 4} codes.
  6. Reliability gate per (image, class): recall of the class scribble and leakage onto other
     classes' scribbles.  Rejected masks are ignored, so they never become pseudo labels.
  0. The SAM mask decoder is loaded (build_sam.py skipped it, so v1 masks came from a random decoder).
  7. Correct encoder input: MedSAM weights take a per-image min-max [0, 1] image; vanilla SAM
     takes pixel-mean/std normalised 0-255 input (v1 fed raw [0,1] to vanilla SAM).
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

SAM_MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
SAM_STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)

# fg classes, background class, value of unlabeled scribble pixels
DATASET_CFG = {
    'acdc': dict(fg=(1, 2, 3), bg=0, unlabeled=4),
    'mscmr': dict(fg=(1, 2, 3), bg=0, unlabeled=4),
    'chaos': dict(fg=(0, 1, 2, 3), bg=4, unlabeled=4),   # CHAOS: 4 = background, also used for unlabeled
}


def dataset_key(root_path):
    r = root_path.lower()
    return 'chaos' if 'chao' in r else ('mscmr' if 'mscmr' in r else 'acdc')


def sam_input(x, mode):
    """x: (B,1,H,W) image -> (B,3,1024,1024) encoder input."""
    x = x.float()
    lo = x.amin(dim=(1, 2, 3), keepdim=True)
    hi = x.amax(dim=(1, 2, 3), keepdim=True)
    x = (x - lo) / (hi - lo).clamp_min(1e-8)
    x = F.interpolate(x.repeat(1, 3, 1, 1), size=(1024, 1024), mode='bilinear', align_corners=False)
    if mode == 'sam':
        x = (x * 255.0 - SAM_MEAN.to(x.device)) / SAM_STD.to(x.device)
    return x


def _cs(s_proj, y_proj, ns_gt0=60, ns_eq0=10):
    """1-D projection consistency of v1 (Eq. 2-4)."""
    pos = s_proj > 0
    neg = ~pos
    npos = max(min(int(pos.sum()), ns_gt0), 1)
    nneg = max(min(int(neg.sum()), ns_eq0), 1)
    d_pos = float(((1.0 - y_proj[pos]) ** 2).sum()) / npos if pos.any() else 0.0
    d_neg = float((y_proj[neg] ** 2).sum()) / nneg if neg.any() else 0.0
    return min(1.0 / (1.0 + d_pos), 1.0 / (1.0 + d_neg))


class CAPGv2:
    def __init__(self, dataset='acdc', n_pos=4, n_neg=4, slack_min=3, slack_max=12,
                 min_recall=0.6, max_leak=0.1, max_area=0.5, min_area=20,
                 nopair_conf=0.7, nopair_iou=0.5, bg_thr=0.3, ignore=255, seed=0,
                 fuse='avg', tau=0.7, use_points=True, w_sam=0.5, sam_conf=0.0):
        """fuse: how the pseudo label is formed
             'sam'  : accepted SAM masks, background where no accepted mask claims the pixel
             'avg'  : 0.5 * network softmax + 0.5 * SAM class map (accepted classes only,
                      network probability for the others); ignore where max < tau
             'agree': pixels where 'sam' and the network argmax agree; ignore elsewhere"""
        cfg = DATASET_CFG[dataset]
        self.fg, self.bg, self.unl = cfg['fg'], cfg['bg'], cfg['unlabeled']
        self.bg_scribbled = self.bg != self.unl
        self.n_pos, self.n_neg = n_pos, n_neg
        self.slack_min, self.slack_max = slack_min, slack_max
        self.min_recall, self.max_leak, self.max_area = min_recall, max_leak, max_area
        self.min_area, self.nopair_conf, self.nopair_iou = min_area, nopair_conf, nopair_iou
        self.bg_thr, self.ignore = bg_thr, ignore
        self.fuse, self.tau, self.use_points = fuse, tau, use_points
        self.w_sam, self.sam_conf = w_sam, sam_conf
        self.rng = np.random.default_rng(seed)
        self.kernel = np.ones((7, 7), np.uint8)
        self.stats = dict(prompted=0, accepted=0)

    # ---------------- prompts ----------------
    def _prompt(self, S, P, prob_c, other, H, W):
        has_s = bool(S.any())
        n, cc, st, _ = cv2.connectedComponentsWithStats(P.astype(np.uint8), connectivity=8)
        keep = np.zeros_like(P, dtype=bool)
        if has_s:
            Sd = cv2.dilate(S.astype(np.uint8), self.kernel) > 0
            ids = np.unique(cc[Sd & P])
            ids = ids[ids > 0]
            if len(ids):
                keep = np.isin(cc, ids)
            R = keep | S
            cs = min(_cs(S.max(0).astype(np.float32), keep.max(0).astype(np.float32)),
                     _cs(S.max(1).astype(np.float32), keep.max(1).astype(np.float32))) if keep.any() else 0.0
        else:
            if n <= 1:
                return None
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            if st[k, cv2.CC_STAT_AREA] < self.min_area:
                return None
            keep = cc == k
            if float(prob_c[keep].mean()) < self.nopair_conf:
                return None
            R, cs = keep, 0.5
        slack = int(round(self.slack_min + (1.0 - cs) * (self.slack_max - self.slack_min)))
        ys, xs = np.where(R)
        box = [max(0, xs.min() - slack), max(0, ys.min() - slack),
               min(W - 1, xs.max() + slack), min(H - 1, ys.max() + slack)]
        if has_s:
            sy, sx = np.where(S)
            i = self.rng.choice(len(sy), min(self.n_pos, len(sy)), replace=False)
            pos = list(zip(sx[i], sy[i]))
        else:
            dt = cv2.distanceTransform(keep.astype(np.uint8), cv2.DIST_L2, 3)
            y, x = np.unravel_index(int(dt.argmax()), dt.shape)
            pos = [(x, y)]
        inb = np.zeros_like(S)
        inb[box[1]:box[3] + 1, box[0]:box[2] + 1] = True
        ny, nx = np.where(other & inb)
        neg = []
        if len(ny):
            i = self.rng.choice(len(ny), min(self.n_neg, len(ny)), replace=False)
            neg = list(zip(nx[i], ny[i]))
        if not self.use_points:
            pos, neg = [], []
        return dict(box=box, pts=pos + neg, lbl=[1] * len(pos) + [0] * len(neg), keep=keep, has_s=has_s)

    # ---------------- SAM ----------------
    @torch.no_grad()
    def _decode(self, sam, emb, prompts, H, W):
        dev = emb.device
        K = len(prompts)
        Pm = max(1, max(len(p['pts']) for p in prompts))
        coords = torch.zeros(K, Pm, 2, device=dev)
        labels = -torch.ones(K, Pm, dtype=torch.int, device=dev)
        boxes = torch.zeros(K, 4, device=dev)
        sx, sy = 1024.0 / W, 1024.0 / H
        for k, p in enumerate(prompts):
            if p['pts']:
                pts = torch.tensor(p['pts'], dtype=torch.float32, device=dev)
                coords[k, :len(pts)] = pts * torch.tensor([sx, sy], device=dev)
                labels[k, :len(pts)] = torch.tensor(p['lbl'], dtype=torch.int, device=dev)
            b = p['box']
            boxes[k] = torch.tensor([b[0] * sx, b[1] * sy, (b[2] + 1) * sx, (b[3] + 1) * sy], device=dev)
        pts = (coords, labels) if (labels >= 0).any() else None
        sparse, dense = sam.prompt_encoder(points=pts, boxes=boxes[:, None, :], masks=None)
        low, _ = sam.mask_decoder(image_embeddings=emb, image_pe=sam.prompt_encoder.get_dense_pe(),
                                  sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                  multimask_output=False)
        return torch.sigmoid(F.interpolate(low, size=(H, W), mode='bilinear', align_corners=False))[:, 0]

    # ---------------- main ----------------
    @torch.no_grad()
    def __call__(self, sam, emb, scribble, prob):
        """sam: SAM/MedSAM model; emb: (B,256,64,64) image embedding; scribble: (B,H,W) long;
        prob: (B,C,H,W) softmax of the segmentation network.
        Returns pseudo (B,H,W) long with `ignore` where unreliable, sam_prob (B,C,H,W) with SAM
        probabilities for accepted classes (0 elsewhere) and accept (B,C) gate weights."""
        B, C, H, W = prob.shape
        dev = prob.device
        scr = scribble.cpu().numpy()
        pnp = prob.cpu().numpy()
        pred = pnp.argmax(1)
        sam_prob = torch.zeros(B, C, H, W, device=dev)
        accept = torch.zeros(B, C, device=dev)
        pseudo = torch.full((B, H, W), self.ignore, dtype=torch.long, device=dev)
        for b in range(B):
            labelled = scr[b] != self.unl
            prompts, cls = [], []
            for c in self.fg:
                S = scr[b] == c
                other = labelled & ~S
                p = self._prompt(S, pred[b] == c, pnp[b, c], other, H, W)
                if p is not None:
                    p['S'], p['other'] = S, other
                    prompts.append(p)
                    cls.append(c)
            if prompts:
                pr = self._decode(sam, emb[b:b + 1], prompts, H, W)
                m = (pr > 0.5).cpu().numpy()
                for k, (p, c) in enumerate(zip(prompts, cls)):
                    self.stats['prompted'] += 1
                    if m[k].mean() > self.max_area:
                        continue
                    if p['has_s']:
                        rec = float(m[k][p['S']].mean())
                        leak = float(m[k][p['other']].mean()) if p['other'].any() else 0.0
                        ok, w = rec >= self.min_recall and leak <= self.max_leak, rec * (1.0 - leak)
                    else:
                        inter = (m[k] & p['keep']).sum()
                        iou = inter / max((m[k] | p['keep']).sum(), 1)
                        ok, w = iou >= self.nopair_iou, float(iou)
                    if ok:
                        self.stats['accepted'] += 1
                        sam_prob[b, c] = pr[k]
                        accept[b, c] = w
            pseudo[b] = self._pseudo(b, sam_prob[b], accept[b], prob[b], pred[b], scr[b], H, W)
        return pseudo, sam_prob, accept

    def _pseudo(self, b, sp, acc, prob, pred, scr, H, W):
        dev = sp.device
        fg_idx = list(self.fg)
        pred_t = torch.from_numpy(pred).to(dev)
        fmax, farg = sp[fg_idx].max(0)
        lab = torch.full((H, W), self.ignore, dtype=torch.long, device=dev)
        fg_t = torch.tensor(fg_idx, device=dev)
        lab[fmax > 0.5] = fg_t[farg[fmax > 0.5]]
        # background only where no accepted class claims the pixel and the network does not
        # predict an un-accepted foreground class there
        unsafe = torch.zeros(H, W, dtype=torch.bool, device=dev)
        for c in fg_idx:
            if acc[c] == 0:
                unsafe |= pred_t == c
        lab[(fmax < self.bg_thr) & ~unsafe] = self.bg
        if self.sam_conf > 0 and self.fuse == 'sam':
            # where SAM and the network disagree keep the SAM label only if SAM is confident
            fmx = fmax
            unsure = (lab != pred_t) & (fmx > 1 - self.sam_conf) & (fmx < self.sam_conf)
            lab[unsure] = self.ignore
        if self.fuse == 'agree':
            lab[lab != pred_t] = self.ignore
        elif self.fuse == 'avg':
            q = prob.clone()                                   # network softmax (C,H,W)
            s = prob.clone()
            for c in fg_idx:
                if acc[c] > 0:
                    s[c] = sp[c]
            claimed = torch.stack([sp[c] for c in fg_idx if acc[c] > 0]).max(0)[0] if (acc > 0).any()                 else torch.zeros(H, W, device=dev)
            # background of the SAM map: 1 - strongest accepted mask, capped by the network
            s[self.bg] = torch.minimum(1.0 - claimed, prob[self.bg] + (1.0 - claimed)) if (acc > 0).any() else prob[self.bg]
            s = s / s.sum(0, keepdim=True).clamp_min(1e-6)
            q = (1.0 - self.w_sam) * q + self.w_sam * s
            conf, lab = q.max(0)
            lab = lab.clone()
            lab[conf < self.tau] = self.ignore
        # own scribbles are ground truth
        s_t = torch.from_numpy(scr).to(dev).long()
        own = s_t != self.unl
        lab[own] = s_t[own]
        return lab


def soft_dice_loss(prob, target, num_classes, ignore=255, eps=1e-5):
    valid = (target != ignore).unsqueeze(1).float()
    oh = F.one_hot(target.clamp(max=num_classes - 1), num_classes).permute(0, 3, 1, 2).float() * valid
    p = prob * valid
    inter = (p * oh).sum((0, 2, 3))
    den = (p * p).sum((0, 2, 3)) + (oh * oh).sum((0, 2, 3))
    present = oh.sum((0, 2, 3)) > 0
    d = 1.0 - (2 * inter + eps) / (den + eps)
    return d[present].mean() if present.any() else prob.sum() * 0.0


def load_sam(ckpt, device):
    # networks/MedSAM/segment_anything has a modified mask decoder (extra UNet blocks that no
    # checkpoint contains) and build_sam.py loads only image/prompt encoder weights, so its masks
    # come from a random decoder (~0.5 everywhere).  Use the unmodified SAM code with all weights.
    from networks.sam_official.segment_anything import sam_model_registry
    m = sam_model_registry['vit_b']()
    m.load_state_dict(torch.load(ckpt, map_location='cpu'), strict=True)
    m = m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m
