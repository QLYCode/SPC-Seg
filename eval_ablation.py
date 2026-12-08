"""Evaluate a trained checkpoint on the held-out split of ACDC / CHAOS / MSCMR.
Uses the same metric code (val_2D.test_single_volume) as the training-time validation.

    python eval_ablation.py --dataset acdc --exp abl_vasp_acdc --use_vgam 0 --out results/abl_vasp_acdc.json
"""
import argparse, json, os
import numpy as np
import torch
from torch.utils.data import DataLoader

from networks.net_factory import net_factory
from networks.sam_fusion import ChannelAttention, TwoChannelMergeModel
from val_2D import test_single_volume, device

DATASETS = {   # root_path 必须与训练脚本中的判断字符串一致
    'acdc':  dict(root='../data/ACDC',  num_classes=4),
    'chaos': dict(root='../data/CHAOs', num_classes=5),
    'mscmr': dict(root='../data/Abandoned-dataset/MSCMR_dataset', num_classes=4),
}


def build_loader(name, root, fold):
    if name == 'acdc':
        from dataloaders.dataset import BaseDataSets
        ds = BaseDataSets(base_dir=root, fold=fold, split='val')
    elif name == 'chaos':
        from dataloaders.dataset import ChaosDataset
        ds = ChaosDataset(root, split='val', fold=fold)
    else:
        from dataloaders.dataset import MSCMRDataset
        ds = MSCMRDataset(root, split='test')      # MSCMR: 官方 TestSet
    return ds, DataLoader(ds, batch_size=1, shuffle=False, num_workers=1)


def build_net(num_classes, use_vgam):
    net = net_factory(net_type='umamba_vgam' if use_vgam else 'umamba', in_chns=1, class_num=num_classes)
    net.channel_attention = ChannelAttention(in_channels=2)
    net.merge_channel = TwoChannelMergeModel()
    net.sam_attention = ChannelAttention(in_channels=256)
    return net.to(device)


@torch.no_grad()
def evaluate(net, loader, n_samples, num_classes, root):
    net.eval()
    metric_list = 0.0
    for batch in loader:
        metric_list += np.array(test_single_volume(batch['image'], batch['label'], net,
                                                   classes=num_classes, datasets=root))
    metric_list /= n_samples
    mean = np.mean(metric_list, axis=0)
    return float(mean[0]) * 100, float(mean[1]), metric_list.tolist()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True, choices=list(DATASETS))
    p.add_argument('--exp', required=True)
    p.add_argument('--fold', default='fold5')
    p.add_argument('--sup_type', default='scribble')
    p.add_argument('--model', default='umamba')
    p.add_argument('--use_vgam', type=int, default=0)
    p.add_argument('--out', default=None)
    a = p.parse_args()
    cfg = DATASETS[a.dataset]
    ds, loader = build_loader(a.dataset, cfg['root'], a.fold)
    net = build_net(cfg['num_classes'], a.use_vgam)
    ckpt = '../model/{}_{}/{}/{}_best_model.pth'.format(a.exp, a.fold, a.sup_type, a.model)
    net.load_state_dict(torch.load(ckpt, map_location=device))
    dice, hd95, per_class = evaluate(net, loader, len(ds), cfg['num_classes'], cfg['root'])
    res = dict(dataset=a.dataset, exp=a.exp, dice=round(dice, 2), hd95=round(hd95, 2), per_class=per_class, ckpt=ckpt)
    print(json.dumps(res))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        json.dump(res, open(a.out, 'w'), indent=1)
