import torch
import torch.nn.functional as F
import argparse
import numpy as np

from torchvision.utils import save_image
from diffusion import create_diffusion

from diffusers.models import AutoencoderKL
from models import VDT_models
from mask_generator import VideoMaskGenerator
from utils import load_checkpoint
from dataset import TemperatureDataset_chouzhen

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, choices=list(VDT_models.keys()), default="VDT-L/2") # 选择模型
parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")
parser.add_argument("--image-size", type=int, default=256) # 图像大小
parser.add_argument("--f", type=str, default=None)
parser.add_argument("--num-classes", type=int, default=1)
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--cfg-scale", type=float, default=4.0)
parser.add_argument("--num-sampling-steps", type=int, default=16) # Set higher for better results! (max 1000)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--num_frames", type=int, default=16)
parser.add_argument("--ckpt", type=str, default="model.pt",
                    help="Optional path to a VDT checkpoint.")
parser.add_argument('--device', default='cuda:0')
parser.add_argument('--stride', default=50, type=int, help='滑动窗口移动步长')
args = parser.parse_args()

# 2. 创建数据集和 Dataloader
dataset = TemperatureDataset_chouzhen(data_dir=data_dir, sequence_length=sequence_length)
loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)