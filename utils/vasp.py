"""
VASP: Volumetric Anatomical Scribble Propagation.

对应论文中的三步:
  1) 体积上下文聚合 + 超像素划分:  T_i = [S_{i-1}, S_i, S_{i+1}] (thick slice), 用 Sobel 边缘置信度
     增强 SLIC 距离, 并按局部方差自适应地在复杂区域切出更细的超像素, 得到最终划分 U_i.
  2) 超像素标签传播:  对每个 k in {i-1, i, i+1}, 超像素内涂鸦的多数类 c*_sp 赋给整个超像素,
     得到逐类二值图 W_{k->i} (C x H x W);  没有涂鸦的超像素保持未标注.
  3) 体积一致性精炼:  W_{k->i} 经类别归一化得到置信图 W^_{k->i};  结构相似度 a_k = SSIM(S_i, S_k)
     与类别可靠性 r_k(c) = GAP(W^_{k->i}(c)) 合成类别权重 w_k(c), 对三张切片的置信图加权聚合,
     得到增强涂鸦 (enriched scribbles) W^_i 以及对应的伪标签.

约定: 标签 0..C-1 为类别 (0 为背景), ignore_index (默认 4) 为未标注像素, 与仓库其他代码一致.
所有函数都是纯 numpy, 可以直接放进 DataLoader 的 worker 里并行执行.
"""
import numpy as np
from scipy import ndimage
from skimage.segmentation import slic
from skimage.metrics import structural_similarity


def _minmax(x, eps=1e-8):
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo + eps)


def sobel_edge(img):
    """归一化到 [0, 1] 的 Sobel 边缘强度."""
    gx = ndimage.sobel(img, axis=1, mode='reflect')
    gy = ndimage.sobel(img, axis=0, mode='reflect')
    mag = np.hypot(gx, gy)
    return mag / (mag.max() + 1e-8)


def local_variance(img, size=7):
    """局部方差 (uniform window), 用来衡量局部结构复杂度."""
    m1 = ndimage.uniform_filter(img, size=size, mode='reflect')
    m2 = ndimage.uniform_filter(img * img, size=size, mode='reflect')
    return np.clip(m2 - m1 * m1, 0, None)


class VASP:
    def __init__(self, num_classes=4, ignore_index=4,
                 n_segments=120, n_segments_fine=480, compactness=10.0,
                 edge_weight=1.0, complex_quantile=0.6, var_size=7,
                 min_purity=0.5, smooth_sigma=1.0, tau=0.5):
        """
        num_classes      : 类别数 C (含背景)
        n_segments       : 粗超像素个数 (平坦区域使用)
        n_segments_fine  : 细超像素个数 (复杂区域使用)
        compactness      : SLIC 紧凑度 (特征范围 0~255)
        edge_weight      : 边缘置信度并入 SLIC 距离的权重
        complex_quantile : 超像素平均局部方差高于该分位数时视为复杂区域并细分
        min_purity       : 超像素内多数类占涂鸦像素的最小比例, 低于则保持未标注
        smooth_sigma     : 类别置信图的高斯平滑 (表示传播的位置不确定性)
        tau              : 伪标签置信度阈值, 低于则忽略
        """
        self.C = num_classes
        self.ignore = ignore_index
        self.n_segments = n_segments
        self.n_segments_fine = n_segments_fine
        self.compactness = compactness
        self.edge_weight = edge_weight
        self.complex_quantile = complex_quantile
        self.var_size = var_size
        self.min_purity = min_purity
        self.smooth_sigma = smooth_sigma
        self.tau = tau

    # ---------- 1) 超像素划分 ----------
    def partition(self, thick):
        """thick: (3, H, W) float, 已归一化到 [0,1]. 返回 (H, W) int32 超像素编号 U_i."""
        center = thick[1]
        edge = np.mean([sobel_edge(t) for t in thick], axis=0)           # 三张切片的平均边缘置信度
        feat = np.concatenate([thick * 255.0, (edge * 255.0 * self.edge_weight)[None]], axis=0)
        feat = np.ascontiguousarray(np.moveaxis(feat, 0, -1))              # (H, W, 4)
        kw = dict(compactness=self.compactness, convert2lab=False, channel_axis=-1,
                  start_label=0, enforce_connectivity=True)
        coarse = slic(feat, n_segments=self.n_segments, **kw)
        fine = slic(feat, n_segments=self.n_segments_fine, **kw)

        # 自适应尺寸: 局部方差大的粗超像素用细划分切开
        var = np.mean([local_variance(t, self.var_size) for t in thick], axis=0)
        n_c = int(coarse.max()) + 1
        sp_var = ndimage.mean(var, labels=coarse, index=np.arange(n_c))
        thr = np.quantile(sp_var, self.complex_quantile)
        is_complex = (sp_var > thr)[coarse]
        pair = coarse.astype(np.int64) * (int(fine.max()) + 1) + fine
        merged = np.where(is_complex, pair + n_c, coarse)                 # 复杂区域用 (粗,细) 交集
        _, inv = np.unique(merged, return_inverse=True)
        return inv.reshape(center.shape).astype(np.int32)

    # ---------- 2) 超像素标签传播 ----------
    def propagate(self, sp, scribble):
        """sp: (H,W) 超像素编号; scribble: (H,W) 取值 0..C-1 或 ignore. 返回 W: (C,H,W) 二值图."""
        n = int(sp.max()) + 1
        valid = scribble < self.C
        out = np.zeros((self.C,) + sp.shape, dtype=np.float32)
        if not valid.any():
            return out
        counts = np.bincount(sp[valid].astype(np.int64) * self.C + scribble[valid].astype(np.int64),
                             minlength=n * self.C).reshape(n, self.C)       # sum I(scribble==c) over sp
        total = counts.sum(1)
        cstar = counts.argmax(1)
        purity = counts.max(1) / np.maximum(total, 1)
        keep = (total > 0) & (purity >= self.min_purity)
        lab = np.where(keep, cstar, -1)[sp]                                 # 每个像素的传播类别, -1 未标注
        for c in range(self.C):
            out[c] = (lab == c)
        return out

    # ---------- 3) 体积一致性精炼 ----------
    def confidence(self, W):
        """类别归一化: 每个类别图做高斯平滑后按其最大值归一化到 [0,1]."""
        out = np.zeros_like(W)
        for c in range(W.shape[0]):
            if W[c].any():
                g = ndimage.gaussian_filter(W[c], self.smooth_sigma)
                out[c] = g / (g.max() + 1e-8)
        return out

    def refine(self, thick, Ws):
        """thick: (3,H,W); Ws: 3 个 (C,H,W) (k = i-1, i, i+1). 返回增强涂鸦置信图 (C,H,W)."""
        center = thick[1]
        Wh = [self.confidence(W) for W in Ws]
        a = np.array([structural_similarity(center, t, data_range=1.0) if j != 1 else 1.0
                      for j, t in enumerate(thick)], dtype=np.float32)
        a = np.clip(a, 0.0, 1.0)                                            # 结构亲和度 a_k
        r = np.stack([w.reshape(self.C, -1).mean(1) for w in Wh], 0)        # (3, C) 类别可靠性 GAP
        score = a[:, None] * r                                              # a_k * r_k(c)
        weight = score / np.maximum(score.sum(0, keepdims=True), 1e-8)      # (3, C) 类别权重 w_k(c)
        enriched = sum(weight[k][:, None, None] * Wh[k] for k in range(3))
        return enriched.astype(np.float32)

    # ---------- 完整流程 ----------
    def __call__(self, images, scribbles):
        """
        images   : (3, H, W) 相邻三张切片 [i-1, i, i+1] (任意数值范围)
        scribbles: (3, H, W) 对应涂鸦标签
        返回: prob (C,H,W) float32 增强涂鸦置信图, label (H,W) int64 伪标签 (低置信度处为 ignore)
        """
        thick = _minmax(np.asarray(images, dtype=np.float32))
        scribbles = np.asarray(scribbles)
        sp = self.partition(thick)
        Ws = [self.propagate(sp, scribbles[k]) for k in range(3)]
        prob = self.refine(thick, Ws)

        own = scribbles[1]
        own_valid = own < self.C
        for c in range(self.C):                                             # 本切片真实涂鸦始终保持 one-hot
            prob[c][own_valid] = (own[own_valid] == c)

        conf = prob.max(0)
        label = prob.argmax(0).astype(np.int64)
        label[conf < self.tau] = self.ignore
        label[own_valid] = own[own_valid]
        return prob, label
