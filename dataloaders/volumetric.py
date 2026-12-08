"""
为 2D 切片数据集补充体积上下文: 取同一病例中相邻的两张切片 (i-1, i+1),
与当前切片使用完全相同的数据增强, 并在 worker 里调用 VASP 生成增强涂鸦.

支持 BaseDataSets (ACDC)、ChaosDataset、MSCMRDataset, 其他数据集可通过传入 groups 参数接入.
"""
import os
import random
import re
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset


def build_neighbor_table(ds):
    """返回 [(prev_idx, next_idx), ...]: 与每个样本同一病例、切片位置相邻的样本下标, 边界处复制自身."""
    n = len(ds)
    groups = defaultdict(list)          # 病例 -> [(切片顺序, idx)]
    cls = type(ds).__name__

    if cls == 'BaseDataSets':           # ACDC: patient001_frame01_slice_3.h5
        for idx, name in enumerate(ds.sample_list):
            m = re.match(r'(.*)_slice_(\d+)\.h5$', os.path.basename(name))
            groups[m.group(1) if m else name].append((int(m.group(2)) if m else 0, idx))
    elif cls == 'ChaosDataset':         # 同一目录下按文件名排序即切片顺序
        for idx, path in enumerate(ds.sample_list):
            groups[os.path.dirname(path)].append((os.path.basename(path), idx))
    elif cls == 'MSCMRDataset':         # 同一 nii 文件内按 j 顺序依次存放
        for idx, f in enumerate(ds.files):
            groups[f['image']].append((idx, idx))
    else:
        raise ValueError('未知数据集类型 %s, 请为其实现邻接表' % cls)

    table = [(i, i) for i in range(n)]
    for items in groups.values():
        items.sort(key=lambda t: t[0])
        ids = [i for _, i in items]
        for p, i in enumerate(ids):
            table[i] = (ids[max(p - 1, 0)], ids[min(p + 1, len(ids) - 1)])
    return table


class VolumetricSliceDataset(Dataset):
    """
    包装一个已带 transform 的 2D 切片数据集, 额外返回:
      vasp_prob  : (C, H, W) float32  增强涂鸦置信图
      vasp_label : (H, W)   int64    增强涂鸦伪标签 (ignore_index 表示未标注)
    其余键 (image / label / idx ...) 与原数据集完全一致.
    """

    def __init__(self, base, vasp, neighbor_table=None):
        self.base = base
        self.vasp = vasp
        self.table = neighbor_table if neighbor_table is not None else build_neighbor_table(base)

    def __len__(self):
        return len(self.base)

    def _get_with_seed(self, idx, seed):
        # 三张切片使用同一随机种子, 保证翻转/旋转/缩放参数一致, 空间位置严格对齐
        random.seed(seed)
        np.random.seed(seed)
        return self.base[idx]

    def __getitem__(self, idx):
        seed = random.getrandbits(32)
        prev_i, next_i = self.table[idx]
        s_prev = self._get_with_seed(prev_i, seed)
        s_cur = self._get_with_seed(idx, seed)
        s_next = self._get_with_seed(next_i, seed)
        random.seed(random.getrandbits(32) ^ seed)      # 后续增强仍保持随机
        np.random.seed(random.getrandbits(32))

        imgs = np.stack([s['image'].squeeze(0).numpy() if torch.is_tensor(s['image']) else np.squeeze(s['image'])
                         for s in (s_prev, s_cur, s_next)])
        scrs = np.stack([s['label'].numpy() if torch.is_tensor(s['label']) else np.asarray(s['label'])
                         for s in (s_prev, s_cur, s_next)])
        prob, label = self.vasp(imgs, scrs)

        out = dict(s_cur)
        out['vasp_prob'] = torch.from_numpy(prob)
        out['vasp_label'] = torch.from_numpy(label)
        return out
