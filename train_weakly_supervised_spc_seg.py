import argparse
import logging
import os
import random
import shutil
import sys
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss
from torch.utils.data import DataLoader
from dataloaders.dataset import *
from torchvision import transforms
from tqdm import tqdm
from skimage.segmentation import slic
from skimage import filters
from networks.MedSAM_Inference import medsam_model, medsam_inference
from networks.net_factory import net_factory
from val_2D import test_single_volume
from utils import losses
import cv2
from torch.nn import functional as F
import torch.nn as nn

gpu_id = int(os.environ.get("SPC_SEG_GPU", "1"))
device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser()
parser.add_argument('--root_path',      type=str,   default='../data/ACDC')
parser.add_argument('--exp',            type=str,   default='spcseg_capg_pcl')
parser.add_argument('--fold',           type=str,   default='fold5')
parser.add_argument('--sup_type',       type=str,   default='scribble')
parser.add_argument('--model',          type=str,   default='umamba')
parser.add_argument('--num_classes',    type=int,   default=4)
parser.add_argument('--max_iterations', type=int,   default=60000)
parser.add_argument('--init_checkpoint', type=str, default='', help='optional model weights to initialize from')
parser.add_argument('--start_iteration', type=int, default=0, help='global iteration associated with init_checkpoint')
parser.add_argument('--stop_iteration', type=int, default=0, help='optional global iteration at which to stop')
parser.add_argument('--val_interval', type=int, default=1000, help='validation interval')
parser.add_argument('--batch_size',     type=int,   default=6)
parser.add_argument('--deterministic',  type=int,   default=1)
parser.add_argument('--base_lr',        type=float, default=0.03)
parser.add_argument('--patch_size',     type=list,  default=[256, 256])
parser.add_argument('--seed',           type=int,   default=2025)
parser.add_argument('--threshold',      type=float, default=0.4)
parser.add_argument('--kernel_sizes',   type=int,   default=7)
# ---- VA-SAM: VASP / VGAM ----
parser.add_argument('--use_vasp',       type=int,   default=1,    help='1: 用相邻切片传播并增强涂鸦 (VASP)')
parser.add_argument('--use_vgam',       type=int,   default=1,    help='1: 解码器使用 VGAM (model=umamba 时自动换成 umamba_vgam)')
parser.add_argument('--vasp_segments',      type=int,   default=120,  help='VASP 粗超像素个数')
parser.add_argument('--vasp_segments_fine', type=int,   default=480,  help='VASP 复杂区域细超像素个数')
parser.add_argument('--vasp_compactness',   type=float, default=10.0, help='SLIC 紧凑度')
parser.add_argument('--vasp_edge_weight',   type=float, default=1.0,  help='Sobel 边缘置信度并入 SLIC 距离的权重')
parser.add_argument('--vasp_tau',           type=float, default=0.5,  help='增强涂鸦转伪标签的置信度阈值')
parser.add_argument('--w_vasp',         type=float, default=1.0,  help='增强涂鸦交叉熵损失权重')
parser.add_argument('--w_aux',          type=float, default=0.1,  help='VGAM 辅助分割头损失权重')
# ---- CAPG v2 (utils/capg_v2.py) ----
parser.add_argument('--vasp_v2',        type=int,   default=0,    help='1: gated VASP v2 (utils/vasp_v2.py) instead of VASP v1')
parser.add_argument('--capg_v2',        type=int,   default=0,    help='1: CAPG v2 + MedSAM pseudo labels (replaces the v1 SAM branch)')
parser.add_argument('--sam_ckpt',       type=str,   default='MedSAM/medsam_vit_b.pth')
parser.add_argument('--sam_norm',       type=str,   default='medsam', help='medsam: min-max [0,1] input; sam: pixel mean/std')
parser.add_argument('--capg_fuse',      type=str,   default='sam',  help='sam | avg | agree')
parser.add_argument('--capg_points',    type=int,   default=0,    help='1: add scribble point prompts (MedSAM was trained with boxes only)')
parser.add_argument('--capg_sam_conf',  type=float, default=0.9,  help='keep SAM label where it disagrees with the net only if p>conf or p<1-conf')
parser.add_argument('--w_sam',          type=float, default=0.5,  help='weight of CE+Dice on CAPG v2 pseudo labels')
parser.add_argument('--sam_rampup',     type=int,   default=3000, help='linear ramp-up iterations of w_sam')
args = parser.parse_args()


def write_log(log_file='_log.txt', message=''):
    with open(log_file, 'a') as f:
        f.write(message + '\n')


def worker_init_fn(worker_id):
    random.seed(args.seed + worker_id)


def aug_label(label_batch, volume_batch, boundary_generator):
    pseudo_edges = boundary_generator(volume_batch, label_batch)
    pseudo_edges = pseudo_edges.view(
        pseudo_edges.shape[0], pseudo_edges.shape[2], pseudo_edges.shape[3]
    ).to(device)
    label_batch = label_batch.to(device)
    return label_batch


def is_empty_or_degenerate(xyxy) -> bool:
    if isinstance(xyxy, np.ndarray):
        x1, y1, x2, y2 = [float(v) for v in xyxy.tolist()]
    elif torch.is_tensor(xyxy):
        x1, y1, x2, y2 = [float(v) for v in xyxy.detach().cpu().tolist()]
    else:
        x1, y1, x2, y2 = [float(v) for v in xyxy]
    return (x1 == 0 and y1 == 0 and x2 == 0 and y2 == 0) or (x2 <= x1) or (y2 <= y1)


def xyxy_1024_to_pixels(xyxy_1024: np.ndarray, H: int, W: int) -> torch.Tensor:
    scale    = np.array([W / 1024.0, H / 1024.0, W / 1024.0, H / 1024.0], dtype=np.float32)
    xyxy_pix = xyxy_1024.astype(np.float32) * scale
    xyxy_pix = np.array([
        np.clip(xyxy_pix[0], 0, W - 1),
        np.clip(xyxy_pix[1], 0, H - 1),
        np.clip(xyxy_pix[2], 0, W - 1),
        np.clip(xyxy_pix[3], 0, H - 1),
    ], dtype=np.float32)
    return torch.from_numpy(xyxy_pix)


def xyxy_pixels_to_1024(xyxy_pix, H: int, W: int) -> torch.Tensor:
    if not torch.is_tensor(xyxy_pix):
        xyxy_pix = torch.tensor(xyxy_pix, dtype=torch.float32)
    scale    = torch.tensor([1024.0 / W, 1024.0 / H, 1024.0 / W, 1024.0 / H],
                            dtype=xyxy_pix.dtype)
    box_1024 = xyxy_pix * scale
    return torch.stack([box_1024[0].clamp(0., 1024.), box_1024[1].clamp(0., 1024.),
                        box_1024[2].clamp(0., 1024.), box_1024[3].clamp(0., 1024.)])


def make_boxes_Nx4(bboxes, batch_idx, class_id, H, W,
                   to_1024=True, N=1, fallback_xyxy_pix=None, min_box=12):
    dev   = bboxes.device
    dtype = bboxes.dtype
    box   = bboxes[batch_idx, class_id]
    if is_empty_or_degenerate(box):
        if fallback_xyxy_pix is not None and not is_empty_or_degenerate(fallback_xyxy_pix):
            box = fallback_xyxy_pix.to(dtype=dtype, device=dev)
        else:
            cx, cy = W // 2, H // 2
            half   = max(1, min_box // 2)
            box    = torch.tensor([cx - half, cy - half, cx + half, cy + half],
                                  dtype=dtype, device=dev)
    box = box.view(1, 4)
    if to_1024:
        scale = torch.tensor([1024. / W, 1024. / H, 1024. / W, 1024. / H],
                             dtype=dtype, device=dev)
        box   = (box * scale).clamp_(0., 1024.)
    if N > 1:
        box = box.repeat(N, 1)
    return box


class SPGenerator(nn.Module):
    def __init__(self, n_segments=400, compactness=20, num_calsses=4):
        super().__init__()
        self.n_segments  = n_segments
        self.compactness = compactness
        self.num_classes = 4

    def add_background_channel(self, arr):
        foreground = np.sum(arr, axis=0, keepdims=True)
        background = np.clip(1 - foreground, 0, 1)
        return np.concatenate([arr, background], axis=0)

    def tensor_to_numpy(self, tensor):
        return tensor.cpu().numpy().astype(np.uint8)

    def process_single_sample(self, image_np, scribble_np):
        image_rgb = np.stack([image_np] * 3, axis=-1)
        segments  = slic(image_rgb, n_segments=self.n_segments, compactness=self.compactness)
        h, w      = scribble_np.shape
        one_hot   = np.zeros((self.num_classes - 1, h, w), dtype=np.uint8)
        for c in range(self.num_classes - 1):
            one_hot[c] = (scribble_np == c)
        labeled = np.zeros_like(one_hot)
        for seg in np.unique(segments):
            mask   = segments == seg
            counts = np.array([np.sum(one_hot[c][mask]) for c in range(4)])
            if counts.sum() > 0:
                labeled[np.argmax(counts)][mask] = 1
        labeled = self.add_background_channel(labeled)
        for c in range(4):
            smoothed   = filters.gaussian(labeled[c], sigma=2, preserve_range=True)
            smoothed   = smoothed / smoothed.max() if smoothed.max() > 0 else smoothed
            labeled[c] = smoothed > 0.99
        labeled[-1] = 1 - np.sum(labeled[:4], axis=0)
        return labeled.argmax(axis=0)

    def forward(self, image_tensor, scribble_tensor):
        dev     = image_tensor.device
        results = []
        for i in range(image_tensor.shape[0]):
            img_np = self.tensor_to_numpy(image_tensor[i][0])
            scr_np = self.tensor_to_numpy(scribble_tensor[i])
            results.append(torch.from_numpy(self.process_single_sample(img_np, scr_np)))
        return torch.stack(results).to(dev)


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=1):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out   = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out   = self.fc(self.max_pool(x).view(x.size(0), -1))
        attention = self.sigmoid(avg_out + max_out).view(x.size(0), x.size(1), 1, 1)
        return x * attention.expand_as(x)


class TwoChannelMergeModel(nn.Module):
    def __init__(self, in_channels=2, out_channels=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


def train(args, snapshot_path):
    base_lr        = args.base_lr
    num_classes    = args.num_classes
    batch_size     = args.batch_size
    max_iterations = args.max_iterations
    W, H           = args.patch_size

    if args.root_path == '../data/ACDC':
        from dataloaders.dataset import BaseDataSets, RandomGenerator
        db_train = BaseDataSets(base_dir=args.root_path, split="train",
                                transform=transforms.Compose([RandomGenerator(args.patch_size)]),
                                fold=args.fold, sup_type=args.sup_type)
        db_val = BaseDataSets(base_dir=args.root_path, fold=args.fold, split="val")
    elif args.root_path == '../data/CHAOs':
        from dataloaders.dataset import ChaosDataset, RandomGenerator_chaos
        db_train = ChaosDataset(args.root_path, split="train",
                                transform=transforms.Compose([RandomGenerator_chaos(args.patch_size)]),
                                fold=args.fold, W=W, H=H)
        db_val = ChaosDataset(args.root_path, split="val", W=W, H=H, fold=args.fold)
    elif args.root_path in ('../data/MSCMR', '../data/Abandoned-dataset/MSCMR_dataset'):
        from dataloaders.dataset import MSCMRDataset, RandomGenerator
        db_train = MSCMRDataset(args.root_path, split="train",
                                transform=transforms.Compose([RandomGenerator(args.patch_size)]))
        db_val = MSCMRDataset(args.root_path, split="val")

    if args.use_vasp:
        from dataloaders.volumetric import VolumetricSliceDataset
        from utils.vasp import VASP
        if args.vasp_v2:
            from utils.vasp_v2 import VASPv2
            vasp = VASPv2(num_classes=min(num_classes, 4), ignore_index=4)
        else:
            vasp = VASP(num_classes=min(num_classes, 4), ignore_index=4,
                        n_segments=args.vasp_segments, n_segments_fine=args.vasp_segments_fine,
                        compactness=args.vasp_compactness, edge_weight=args.vasp_edge_weight,
                        tau=args.vasp_tau)
        db_train = VolumetricSliceDataset(db_train, vasp)

    trainloader = DataLoader(db_train, batch_size=batch_size, shuffle=True,
                             num_workers=8, pin_memory=True, worker_init_fn=worker_init_fn)
    valloader   = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

    net_type = args.model
    if args.use_vgam and net_type == 'umamba':
        net_type = 'umamba_vgam'
    elif not args.use_vgam and net_type == 'umamba_vgam':
        net_type = 'umamba'
    use_vgam = net_type == 'umamba_vgam'
    logging.info('network: %s (VASP: %s, VGAM: %s)', net_type, bool(args.use_vasp), use_vgam)
    model = net_factory(net_type=net_type, in_chns=1, class_num=num_classes)
    if args.init_checkpoint:
        init_state = torch.load(args.init_checkpoint, map_location='cpu')
        load_result = model.load_state_dict(init_state, strict=False)
        logging.info('initialized from %s (missing=%d, unexpected=%d)',
                     args.init_checkpoint, len(load_result.missing_keys),
                     len(load_result.unexpected_keys))
    model.channel_attention = ChannelAttention(in_channels=2).to(device)
    model.merge_channel     = TwoChannelMergeModel().to(device)
    model.sam_attention     = ChannelAttention(in_channels=256).to(device)
    model.train()

    dice_loss = losses.pDLoss(num_classes, ignore_index=4)

    if args.root_path == '../data/ACDC':
        ce_loss   = CrossEntropyLoss(ignore_index=4)
        optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)
    elif args.root_path == '../data/CHAOs':
        class_weights = torch.FloatTensor([0.3415, 1.9891, 1.6485, 1.0148, 0.0100]).to(device)
        ce_loss   = CrossEntropyLoss(weight=class_weights)
        optimizer = optim.Adam(model.parameters(), lr=base_lr, weight_decay=1e-5)
    elif args.root_path in ('../data/MSCMR', '../data/Abandoned-dataset/MSCMR_dataset'):
        ce_loss   = CrossEntropyLoss(ignore_index=4)
        optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001)

    from utils.capg import CAPromptGenerator
    capg = CAPromptGenerator(n=60, not_n=10, ignore_index=0).to(device)
    if args.capg_v2:
        from utils.capg_v2 import CAPGv2, sam_input, soft_dice_loss, load_sam, dataset_key
        sam2 = load_sam(args.sam_ckpt, device)
        capg2 = CAPGv2(dataset_key(args.root_path), fuse=args.capg_fuse, use_points=bool(args.capg_points),
                       sam_conf=args.capg_sam_conf, seed=args.seed)
        ce_sam = CrossEntropyLoss(ignore_index=255)
        logging.info('CAPG v2: %s, fuse=%s, points=%s, sam_conf=%.2f, w_sam=%.2f',
                     args.sam_ckpt, args.capg_fuse, bool(args.capg_points), args.capg_sam_conf, args.w_sam)

    writer           = SummaryWriter(snapshot_path + '/log')
    iter_num         = int(args.start_iteration)
    stop_iteration   = int(args.stop_iteration) if int(args.stop_iteration) > 0 else max_iterations
    max_epoch        = max(1, (stop_iteration - iter_num) // len(trainloader) + 2)
    best_performance = 0.0
    iterator         = tqdm(range(max_epoch), ncols=70)

    logging.info("{} iterations per epoch".format(len(trainloader)))

    # 置信度过滤基准阈值
    CONF_THRESH_BASE = 0.6

    for epoch_num in iterator:
        for i_batch, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch = volume_batch.to(device)
            label_batch  = label_batch.to(device)

            # ① MedSAM 图像编码
            volume_batch_3c      = volume_batch.repeat(1, 3, 1, 1)
            volume_batch_3c_1024 = F.interpolate(volume_batch_3c, size=(1024, 1024),
                                                 mode="bilinear", align_corners=False)
            if not args.capg_v2:
                with torch.no_grad():
                    batch_image_embedding = medsam_model.image_encoder(volume_batch_3c_1024)

            # ②-a VASP 增强涂鸦 (在 DataLoader worker 中计算) 及其作为 VGAM 先验
            vasp_label, prior = None, None
            if args.use_vasp:
                vasp_label = sampled_batch['vasp_label'].to(device)
                prior      = sampled_batch['vasp_prob'].to(device)
                if prior.shape[1] < num_classes:   # Chaos 等 num_classes>4 的情况补零通道
                    prior = F.pad(prior, (0, 0, 0, 0, 0, num_classes - prior.shape[1]))
            elif use_vgam:                         # 不用 VASP 时, VGAM 先验退化为原始涂鸦
                valid = (label_batch < num_classes).unsqueeze(1).float()
                prior = F.one_hot(label_batch.long().clamp(max=num_classes - 1), num_classes
                                  ).permute(0, 3, 1, 2).float() * valid

            # ② 粗分割
            outputs      = model(volume_batch, prior=prior) if use_vgam else model(volume_batch)
            outputs_soft = torch.softmax(outputs, dim=1)

            if args.capg_v2:
                # CAPG v2: consistency-aware box prompts -> MedSAM -> gated, confidence-filtered pseudo labels
                with torch.no_grad():
                    sam_emb = sam2.image_encoder(sam_input(volume_batch, args.sam_norm))
                    pseudo2, _, accept2 = capg2(sam2, sam_emb, label_batch.long(), outputs_soft.detach())
                ramp = min(1.0, iter_num / max(1, args.sam_rampup))
                w_medsam, w_pls, conf_thresh = args.w_sam * ramp, 0.0, args.capg_sam_conf
                medsam_seg_loss = ce_sam(outputs, pseudo2) + soft_dice_loss(outputs_soft, pseudo2, num_classes)
                l_pls = (pseudo2 != 255).float().mean()          # logged: pseudo-label coverage
                loss_ce = ce_loss(outputs, label_batch.long())
                aux_target = vasp_label if vasp_label is not None else label_batch
                loss_vasp = ce_loss(outputs, vasp_label.long()) if vasp_label is not None                     else torch.zeros((), device=device)
                loss_aux = torch.zeros((), device=device)
                if use_vgam:
                    for aux in model.aux_logits:
                        aux = F.interpolate(aux, size=outputs.shape[-2:], mode='bilinear', align_corners=False)
                        loss_aux = loss_aux + ce_loss(aux, aux_target.long())
                    loss_aux = loss_aux / max(len(model.aux_logits), 1)
                loss = loss_ce + w_medsam * medsam_seg_loss + args.w_vasp * loss_vasp + args.w_aux * loss_aux
                edges_list = []
            else:
                # ③ 中间层特征融合
                try:
                    middle = model.atten_out
                    middle = model.conv_sam(middle)
                    batch_image_embedding = torch.add(batch_image_embedding, middle)
                    batch_image_embedding = model.sam_attention(batch_image_embedding)
                except Exception:
                    pass

                # ④ CAPG 生成提示
                points, labels_capg, bboxes = capg(label_batch, outputs_soft)

                B_val, C1, _ = bboxes.shape
                kept_classes  = list(range(num_classes))
                H_img, W_img  = label_batch.shape[-2:]

                outputs_np = torch.argmax(outputs_soft, dim=1).cpu().numpy()
                label_np   = label_batch.cpu().numpy()
                B_np       = outputs_np.shape[0]

                bounding_boxes  = []
                edges_list      = []
                medsam_seg_list = []

                # ⑤ 逐类 × 逐样本：MedSAM 推理
                for c_idx in range(C1):
                    class_id = kept_classes[c_idx]
                    medsam_seg_batch_list = []

                    for batch_idx in range(B_np):
                        class_mask       = (outputs_np[batch_idx] == class_id).astype(np.uint8)
                        label_class_mask = (label_np[batch_idx]   == class_id).astype(np.uint8)
                        fallback_xyxy_pix = None

                        if class_mask.any() and label_class_mask.any():
                            contours, _ = cv2.findContours(
                                class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            x, y, w_box, h_box = cv2.boundingRect(contours[0])
                            bounding_boxes.append([batch_idx, class_id, x, y, w_box, h_box])
                            edges = cv2.Canny(class_mask * 255, 100, 200)
                            edges_list.append((batch_idx, class_id, edges))

                            # [FIX-B] 使用 union box 而非 intersection，避免空框
                            box_pred_np = np.array([x, y, x + w_box, y + h_box], dtype=np.float32)
                            contours_scr, _ = cv2.findContours(
                                label_class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            x_scr, y_scr, w_scr, h_scr = cv2.boundingRect(contours_scr[0])
                            box_scr_np = np.array(
                                [x_scr, y_scr, x_scr + w_scr, y_scr + h_scr], dtype=np.float32)

                            # Union: 取两框的外包围盒
                            box_union_np = np.array([
                                min(box_pred_np[0], box_scr_np[0]),
                                min(box_pred_np[1], box_scr_np[1]),
                                max(box_pred_np[2], box_scr_np[2]),
                                max(box_pred_np[3], box_scr_np[3]),
                            ], dtype=np.float32)

                            ext = 10
                            box_union_np[0] = max(0,     box_union_np[0] - ext)
                            box_union_np[1] = max(0,     box_union_np[1] - ext)
                            box_union_np[2] = min(W_img, box_union_np[2] + ext)
                            box_union_np[3] = min(H_img, box_union_np[3] + ext)

                            box_1024 = box_union_np / np.array(
                                [W_img, H_img, W_img, H_img], dtype=np.float32) * 1024.0

                            if (box_1024[2] > box_1024[0]) and (box_1024[3] > box_1024[1]):
                                fallback_xyxy_pix = xyxy_1024_to_pixels(box_1024, H_img, W_img)

                        boxes_Nx4 = make_boxes_Nx4(
                            bboxes=bboxes, batch_idx=batch_idx, class_id=class_id,
                            H=H_img, W=W_img, to_1024=True, N=1,
                            fallback_xyxy_pix=fallback_xyxy_pix, min_box=12,
                        )

                        with torch.no_grad():
                            single_embed = batch_image_embedding[batch_idx].unsqueeze(0)
                            medsam_seg   = medsam_inference(medsam_model, single_embed,
                                                            boxes_Nx4, H_img, W_img)

                        if isinstance(medsam_seg, np.ndarray):
                            medsam_seg = torch.from_numpy(medsam_seg)
                        medsam_seg = medsam_seg.to(device)
                        out = medsam_seg.clone()
                        out[out == 0] = 4
                        out[out == 1] = class_id
                        medsam_seg_batch_list.append(out.unsqueeze(0).float())

                    medsam_seg_list.append(medsam_seg_batch_list)

                if iter_num % 20 == 0:
                    for batch_idx, class_id, edges in edges_list:
                        writer.add_image(f'train/edges_class_{class_id}_batch_{batch_idx}',
                                         torch.tensor(edges).unsqueeze(0).float(), iter_num)

                # ⑥ 组装 MedSAM 输出 (B, C1, H, W)
                medsam_per_class  = [torch.cat(cls_list, dim=0) for cls_list in medsam_seg_list]
                medsam_seg_output = torch.stack(medsam_per_class, dim=1).squeeze(2).to(device)

                # ⑦ 通道注意力：逐类配对
                medsam_att_list = []
                for c_idx in range(C1):
                    mseg_c = medsam_seg_output[:, c_idx:c_idx+1, :, :]
                    prob_c = outputs_soft[:, c_idx:c_idx+1, :, :]
                    two_ch = torch.cat([mseg_c, prob_c], dim=1)
                    att    = model.channel_attention(two_ch)
                    merged = model.merge_channel(att)
                    medsam_att_list.append(merged)
                medsam_att = torch.cat(medsam_att_list, dim=1)  # (B, C1, H, W)

                # ⑧ [FIX-C] 融合 + 损失计算
                alpha        = 0.5
                pseudo_logit = (1 - alpha) * medsam_att + alpha * outputs

                # [FIX-D] MedSAM 分支权重固定为小值，不随训练增大
                w_medsam = 0.3

                medsam_seg_loss = ce_loss(medsam_att, label_batch.long())

                # [FIX-E] 置信度过滤伪标签
                progress    = iter_num / max_iterations
                conf_thresh = CONF_THRESH_BASE + 0.1 * progress   # 0.60 → 0.70
                max_prob, pseudo_label = torch.max(torch.softmax(pseudo_logit, dim=1), dim=1)
                pseudo_label_filtered = pseudo_label.clone()
                pseudo_label_filtered[max_prob < conf_thresh] = 4  # ignore

                # [FIX-F] w_pls 固定上限 0.3，不继续增大
                w_pls = min(0.3, 0.3 * progress / 0.3) if progress < 0.3 else 0.3

                loss_ce = ce_loss(outputs, label_batch.long())

                # [FIX-G] 伪标签只监督主干，不再对 medsam_att 加 dice 监督
                l_pls = dice_loss(outputs, pseudo_label_filtered)

                # VASP: 用传播增强后的涂鸦直接监督粗分割; VGAM: 辅助分割头同样用增强涂鸦监督
                aux_target = vasp_label if vasp_label is not None else label_batch
                loss_vasp = ce_loss(outputs, vasp_label.long()) if vasp_label is not None \
                    else torch.zeros((), device=device)
                loss_aux = torch.zeros((), device=device)
                if use_vgam:
                    for aux in model.aux_logits:
                        aux = F.interpolate(aux, size=outputs.shape[-2:], mode='bilinear', align_corners=False)
                        loss_aux = loss_aux + ce_loss(aux, aux_target.long())
                    loss_aux = loss_aux / max(len(model.aux_logits), 1)

                loss = loss_ce + w_medsam * medsam_seg_loss + w_pls * l_pls \
                    + args.w_vasp * loss_vasp + args.w_aux * loss_aux

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num += 1

            writer.add_scalar('info/lr',              lr_,             iter_num)
            writer.add_scalar('info/total_loss',      loss,            iter_num)
            writer.add_scalar('info/loss_ce',         loss_ce,         iter_num)
            writer.add_scalar('info/medsam_seg_loss', medsam_seg_loss, iter_num)
            writer.add_scalar('info/l_pls',           l_pls,           iter_num)
            writer.add_scalar('info/loss_vasp',       loss_vasp,       iter_num)
            writer.add_scalar('info/loss_aux',        loss_aux,        iter_num)
            writer.add_scalar('info/w_pls',           w_pls,           iter_num)
            writer.add_scalar('info/w_medsam',        w_medsam,        iter_num)
            writer.add_scalar('info/conf_thresh',     conf_thresh,     iter_num)

            logging.info(
                'iteration %d : loss : %f, loss_ce: %f, medsam_seg_loss: %f, l_pls: %f, loss_vasp: %f, loss_aux: %f' %
                (iter_num, loss.item(), loss_ce.item(), medsam_seg_loss.item(), l_pls.item(),
                 loss_vasp.item(), loss_aux.item())
            )

            if iter_num % 20 == 0:
                image = volume_batch[0, 0:1, :, :]
                image = (image - image.min()) / (image.max() - image.min())
                writer.add_image('train/Image',       image,                                              iter_num)
                writer.add_image('train/Prediction',  torch.argmax(outputs_soft, dim=1, keepdim=True)[0] * 50, iter_num)
                writer.add_image('train/GroundTruth', label_batch[0].unsqueeze(0) * 50,                  iter_num)
                if vasp_label is not None:
                    writer.add_image('train/VASP_label', vasp_label[0].unsqueeze(0).float() * 50, iter_num)

            if iter_num > 0 and iter_num % max(1, args.val_interval) == 0:
                model.eval()
                metric_list = 0.0
                for _, val_batch in enumerate(valloader):
                    metric_i = test_single_volume(val_batch["image"], val_batch["label"],
                                                  model, classes=num_classes,
                                                  datasets=args.root_path)
                    metric_list += np.array(metric_i)
                metric_list /= len(db_val)

                n_cls = 3 if args.root_path in (
                    '../data/MSCMR', '../data/Abandoned-dataset/MSCMR_dataset') \
                    else num_classes - 1
                for class_i in range(n_cls):
                    writer.add_scalar(f'info/val_{class_i+1}_dice',
                                      metric_list[class_i, 0], iter_num)
                    writer.add_scalar(f'info/val_{class_i+1}_hd95',
                                      metric_list[class_i, 1], iter_num)

                performance = np.mean(metric_list, axis=0)[0]
                mean_hd95   = np.mean(metric_list, axis=0)[1]
                writer.add_scalar('info/val_mean_dice', performance, iter_num)
                writer.add_scalar('info/val_mean_hd95', mean_hd95,   iter_num)

                if performance > best_performance:
                    best_performance = performance
                    torch.save(model.state_dict(),
                               os.path.join(snapshot_path,
                                            f'iter_{iter_num}_dice_{round(best_performance, 4)}.pth'))
                    torch.save(model.state_dict(),
                               os.path.join(snapshot_path, f'{args.model}_best_model.pth'))

                logging.info('iteration %d : mean_dice : %f mean_hd95 : %f' %
                             (iter_num, performance, mean_hd95))
                model.train()

            if iter_num % 500 == 0:
                save_path = os.path.join(snapshot_path, f'iter_{iter_num}.pth')
                torch.save(model.state_dict(), save_path)
                logging.info("save model to {}".format(save_path))

            if iter_num >= stop_iteration:
                save_path = os.path.join(snapshot_path, f'iter_{iter_num}.pth')
                torch.save(model.state_dict(), save_path)
                logging.info('saved stopping checkpoint to %s', save_path)
                break

        if iter_num >= stop_iteration:
            iterator.close()
            break

    writer.close()
    return "Training Finished!"


if __name__ == "__main__":
    if not args.deterministic:
        cudnn.benchmark    = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark    = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    snapshot_path = "../model/{}_{}/{}".format(args.exp, args.fold, args.sup_type)
    os.makedirs(snapshot_path, exist_ok=True)

    def remove_readonly(func, path, excinfo):
        import stat
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if os.path.exists(snapshot_path + '/code'):
        shutil.rmtree(snapshot_path + '/code', onerror=remove_readonly)
    shutil.copytree('.', snapshot_path + '/code',
                    shutil.ignore_patterns(['.git', '__pycache__']))

    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    train(args, snapshot_path)