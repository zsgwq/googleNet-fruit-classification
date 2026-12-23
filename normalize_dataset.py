import os

import torch
import torch.utils.data as Data
from torchvision import transforms
from torchvision.datasets import ImageFolder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # 脚本所在目录，避免依赖工作目录
SPLIT_TRAIN_DIR = os.path.join(BASE_DIR, 'fruits-main_split', 'train')
RAW_DIR = os.path.join(BASE_DIR, 'fruits-main/9c5ed-main/fruits/fruits')
# 优先使用划分后的训练集（只用训练集统计，避免验证/测试集信息泄漏），否则用原始数据集
DATA_DIR = SPLIT_TRAIN_DIR if os.path.isdir(SPLIT_TRAIN_DIR) else RAW_DIR

MAX_SAMPLES = 2000     # 参与统计的图片数量上限，None 表示使用全部图片


def compute_mean_std(data_dir, max_samples=MAX_SAMPLES):
    """统计数据集每个 RGB 通道的均值和标准差"""
    # 先统一缩放到固定尺寸，避免图片尺寸不一致导致无法组成 batch（对通道均值/方差影响可忽略）
    stats_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
    ])
    dataset = ImageFolder(root=data_dir, transform=stats_transform)
    n = len(dataset)

    if max_samples is not None and max_samples < n:
        # 固定随机种子，随机抽样，保证结果可复现
        torch.manual_seed(0)
        indices = torch.randperm(n)[:max_samples].tolist()
    else:
        indices = list(range(n))

    loader = Data.DataLoader(Data.Subset(dataset, indices),
                             batch_size=64,
                             shuffle=False,
                             num_workers=0)

    sum_channels = torch.zeros(3)
    sum_sq_channels = torch.zeros(3)
    pixel_count = 0

    for images, _ in loader:
        # images: [B, 3, H, W]，取值范围 [0, 1]
        sum_channels += images.sum(dim=[0, 2, 3])
        sum_sq_channels += (images ** 2).sum(dim=[0, 2, 3])
        pixel_count += images.size(0) * images.size(2) * images.size(3)

    mean = sum_channels / pixel_count
    std = (sum_sq_channels / pixel_count - mean ** 2).clamp(min=0).sqrt()
    return mean.tolist(), std.tolist()


def get_normalize_transform(mean=None, std=None):
    """返回带归一化的预处理流程；不传 mean/std 时自动从 DATA_DIR 统计"""
    if mean is None or std is None:
        mean, std = compute_mean_std(DATA_DIR)
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


if __name__ == '__main__':
    if not os.path.isdir(DATA_DIR):
        raise SystemExit('未找到数据集目录: {}'.format(DATA_DIR))

    print('统计目录: {}'.format(DATA_DIR))
    mean, std = compute_mean_std(DATA_DIR)
    print('mean = [{:.4f}, {:.4f}, {:.4f}]'.format(*mean))
    print('std  = [{:.4f}, {:.4f}, {:.4f}]'.format(*std))
    print()
    print('在训练脚本中这样使用:')
    print('from normalize_dataset import get_normalize_transform')
    print('transform = get_normalize_transform(mean=[{:.4f}, {:.4f}, {:.4f}], '
          'std=[{:.4f}, {:.4f}, {:.4f}])'.format(*mean, *std))
