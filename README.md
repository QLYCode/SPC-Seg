
## SPS-Seg: A SAM-Guided Progressive Consistency Framework with Anatomical Priors for Scribble-Supervised Segmentation

👉 Accepted at **IEEE ICASSP 2026**: This repository is the official implementation of the paper SPC-Seg.

The details of the CAPG module are provided in `utils/capg.py`.

## CAPG v2

`utils/capg_v2.py` adds CAPG v2, which replaces the v1 SAM branch with MedSAM pseudo labels:

* box prompts are built from each class scribble plus the prediction components that touch it;
* MedSAM (`MedSAM/medsam_vit_b.pth`) decodes one mask per class;
* a reliability gate rejects masks with low recall of the class scribble or high leakage onto other classes' scribbles;
* the accepted masks are fused with the network prediction (`--capg_fuse sam`), and disagreeing pixels are kept only when the
  prediction is confident (`--capg_sam_conf 0.9`); the remaining pixels are ignored;
* the network is supervised on these labels with CE + soft Dice, weighted by `--w_sam 0.5` with a linear ramp-up over
  `--sam_rampup 3000` iterations.

Train CAPG v2 on ACDC (fold 5):

```bash
SPC_SEG_GPU=0 python train_weakly_supervised_spc_seg.py --root_path ../data/ACDC --exp capg2_acdc   --fold fold5 --num_classes 4 --base_lr 0.03 --max_iterations 60000 --val_interval 500   --capg_v2 1 --use_vgam 0 --use_vasp 0
```

Evaluate the saved best model:

```bash
SPC_SEG_GPU=0 python eval_ablation.py --dataset acdc --exp capg2_acdc --use_vgam 0
```

The optional VA-SAM modules are switched on with `--use_vasp 1` (adjacent-slice scribble propagation, `utils/vasp.py`;
`--vasp_v2 1` for the gated variant) and `--use_vgam 1` (VGAM decoder, `networks/vgam.py`).
`SPC_SEG_GPU` selects the GPU index.

## Datasets

### ACDC
1. The ACDC dataset with mask annotations can be downloaded from [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/).
2. The scribble annotations of ACDC have been released in [ACDC scribbles](https://vios-s.github.io/multiscale-adversarial-attention-gates/data). 
3. The pre-processed ACDC data used for training could be directly downloaded from [ACDC_dataset](https://github.com/HiLab-git/WSL4MIS/tree/main/data/ACDC).

### MSCMRSeg
1. The MSCMRSeg dataset with mask annotations can be downloaded from [MSCMRseg](https://zmiclab.github.io/zxh/0/mscmrseg19/data.html). 
2. The scribble annotations of MSCMRseg have been released in [MSCMRSeg_scribbles](https://github.com/BWGZK/CycleMix/tree/main/MSCMRSeg_scribbles). 
3. The scribble-annotated MSCMRSeg dataset used for training could be directly downloaded from [MSCMR_dataset](https://github.com/BWGZK/CycleMix/tree/main/MSCMR_dataset).

## Requirements

Download the pretrained [Med-SAM](https://github.com/bowang-lab/MedSAM?tab=readme-ov-file) model [sam_vit_b_01ec64.pth](https://huggingface.co/datasets/Gourieff/ReActor/blob/main/models/sams/sam_vit_b_01ec64.pth), and place it at e.g., `./SPS-Seg/MedSAM`. CAPG v2 additionally uses the MedSAM checkpoint `medsam_vit_b.pth` from the [MedSAM](https://github.com/bowang-lab/MedSAM) release, placed at `MedSAM/medsam_vit_b.pth`.

Some important required packages include:
* Python 3.8
* CUDA 11.8
* causal-conv1d 1.2.0.post2
* einops 0.8.0
* imageio 2.35.1
* mamba-ssm 2.2.2
* matplotlib 3.7.5
* medpy 0.5.2
* nibabel 5.2.1
* opencv-python 4.11.0.86
* pillow 10.2.0
* scikit-image 0.21.0
* scipy 1.10.1
* simpleitk 2.4.1
* six 1.17.0
* tensorboardx 2.6.2.2 
* torch 2.0.0+cu118
* torchaudio 2.0.1+cu118
* torchvision 0.15.1+cu118
* tqdm 4.67.1 

## Training

To train the model, run this command:

```python train_weakly_supervised_spc_seg.py```


## Evaluation

To evaluate the model, run this command:

``` python test_2D_fully.py ```
