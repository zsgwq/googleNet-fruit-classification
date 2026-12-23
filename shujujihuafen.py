import os
import random
import shutil
from collections import defaultdict

# 私有数据集根目录（每个类别一个子文件夹）
SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fruits-main/9c5ed-main/fruits/fruits')
# 划分后的输出目录
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fruits-main_split')

# 划分比例，三者之和为 1
SPLIT_RATIO = {'train': 0.8, 'val': 0.0, 'test': 0.2}

IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp')


def split_dataset(src_dir, out_dir, split_ratio, seed=0):
    """按类别遍历私有数据集，把每个类别的图片按比例复制到 train/val/test 目录。

    要求 src_dir 结构为: src_dir/类别名/图片文件
    划分后结构为:       out_dir/train/类别名/图片文件, out_dir/val/类别名/..., out_dir/test/类别名/...
    """
    if abs(sum(split_ratio.values()) - 1.0) > 1e-6:
        raise ValueError('划分比例之和必须为 1，当前为: {}'.format(split_ratio))

    random.seed(seed)
    summary = defaultdict(int)

    # 按类别收集图片
    classes = sorted(d for d in os.listdir(src_dir)
                     if os.path.isdir(os.path.join(src_dir, d)))
    if not classes:
        raise RuntimeError('未在 {} 中找到类别子文件夹'.format(src_dir))

    for cls in classes:
        cls_dir = os.path.join(src_dir, cls)
        images = [f for f in os.listdir(cls_dir)
                  if f.lower().endswith(IMG_EXTENSIONS)
                  and os.path.isfile(os.path.join(cls_dir, f))]
        random.shuffle(images)

        # 计算每个子集分到的图片数量，最后剩余的全部给 test，保证不丢样本
        n = len(images)
        n_train = int(n * split_ratio['train'])
        n_val = int(n * split_ratio['val'])
        parts = {
            'train': images[:n_train],
            'val': images[n_train:n_train + n_val],
            'test': images[n_train + n_val:],
        }

        for split, files in parts.items():
            dst_cls_dir = os.path.join(out_dir, split, cls)
            os.makedirs(dst_cls_dir, exist_ok=True)
            for f in files:
                shutil.copy2(os.path.join(cls_dir, f), os.path.join(dst_cls_dir, f))
            summary[split] += len(files)

        print('类别 {:<15} 总数 {:>5} | train {:>5} | val {:>5} | test {:>5}'.format(
            cls, n, len(parts['train']), len(parts['val']), len(parts['test'])))

    return summary


if __name__ == '__main__':
    if not os.path.isdir(SRC_DIR):
        print('未找到数据集目录: {}'.format(SRC_DIR))
        print('请将私有数据集按  fruits-main/9c5ed-main/fruits/类别名/图片 的结构放置后重新运行')
        raise SystemExit(1)

    summary = split_dataset(SRC_DIR, OUT_DIR, SPLIT_RATIO, seed=0)
    print('-' * 60)
    print('划分完成，结果保存在: {}'.format(OUT_DIR))
    print('各子集图片总数: train={} val={} test={}'.format(
        summary['train'], summary['val'], summary['test']))
