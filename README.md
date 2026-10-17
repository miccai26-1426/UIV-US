# UIV-US

This is the official code repository for **“Towards Unified Image–Video Modeling Across B-Mode and Contrast-Enhanced Ultrasound for Multi-Task Analysis”** (UIV-US). It provides the model, data readers, and training and evaluation code for image segmentation, image classification, video segmentation, CEUS video segmentation, and CEUS video classification.

## Requirements

Use Python 3.11 and a compatible PyTorch/torchvision installation. Install the remaining packages with `python -m pip install -r requirements.txt`.

Download the pretrained checkpoints and pass their local paths to `train.py`:

- SAM `vit_b`: [sam_vit_b_01ec64.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth)
- ResNet-34 `resnet34.a1_in1k`: [model.safetensors](https://huggingface.co/timm/resnet34.a1_in1k/resolve/main/model.safetensors)

## Data preparation

The readers use a data root with `segmentation/`, `classification/`, `video_seg/`, `ceus_seg/`, and `ceus_cls/` directories. Each selected dataset has `train.txt`, `val.txt`, and `test.txt` split manifests.

## Training, validation, and independent testing

Run `train.py` from the repository root. The example trains each stage for one epoch. Stage 1 validates segmentation; stage 2 validates all selected tasks. The printed run directory contains both checkpoints and `metrics.json`/`metrics.csv`.

```powershell
& $Python train.py `
  --data_root (Join-Path $WorkRoot 'data') --output_root (Join-Path $WorkRoot 'train') `
  --pretrained_ckpt $SamWeight --resnet_ckpt $ResNetWeight `
  --bmode_img_seg_datasets BUS-BRA TN3K --bmode_img_cls_datasets BUS-BRA TN3K `
  --bmode_vid_seg_datasets CAMUS --ceus_vid_seg_datasets Breast Thyroid `
  --ceus_vid_cls_datasets Breast Thyroid `
  --seg_epochs 1 --cls_epochs 1 --batch_size 1 --bs_img 1 --bs_vid 1 --num_workers 0
```

Run `test.py` with the `stage2_classification.pth` file from the training run being evaluated:

```powershell
$Checkpoint = Read-Host 'Path to stage2_classification.pth'
& $Python test.py `
  --data_root (Join-Path $WorkRoot 'data') --output_root (Join-Path $WorkRoot 'test') `
  --checkpoint $Checkpoint `
  --bmode_img_seg_datasets BUS-BRA TN3K --bmode_img_cls_datasets BUS-BRA TN3K `
  --bmode_vid_seg_datasets CAMUS --ceus_vid_seg_datasets Breast Thyroid `
  --ceus_vid_cls_datasets Breast Thyroid `
  --batch_size 1 --bs_img 1 --bs_vid 1 --num_workers 0
```
