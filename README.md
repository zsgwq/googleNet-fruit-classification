# 水果识别系统（GoogLeNet / PyTorch）

基于 GoogLeNet（Inception）的 5 类水果图像分类项目，包含**数据划分 → 归一化统计 → 模型训练 → 测试评估 → PyQt5 图形界面推理**的完整流程。

- 分类类别：`apple`（苹果）、`banana`（香蕉）、`grape`（葡萄）、`orange`（橙子）、`pear`（梨）
- 当前测试集准确率：约 **86.0%**（`model_test.py` 实测 `0.8598`）
- 运行环境：Windows + Anaconda 环境 `CNN_py312`（Python 3.12 + PyTorch 2.14.1+cu126）

---

## 一、项目目录结构

```text
GoogelNet_fruits/
├── GoogelNet.py              # 模型结构定义
├── shujujihuafen.py          # 数据集划分脚本
├── normalize_dataset.py      # 数据集均值/标准差统计
├── train.py                  # 训练脚本（主入口）
├── model_test.py             # 测试集评估 / 单图预测
├── fruit_gui.py              # PyQt5 图形界面
├── test.py                   # 检查 CUDA 是否可用
├── model_to_device.py        # 早期猫狗二分类推理脚本（遗留）
├── plot.py                   # FashionMNIST 数据可视化示例（遗留）
├── train_process_data.csv    # 最近一次训练过程的指标记录
├── acc_loss.png              # 最近一次训练生成的 Loss / Accuracy 曲线
├── fruits-main/              # 原始水果数据集
├── fruits-main_split/        # 划分后的数据集（train / val / test）
├── best_wt_pth/              # 保存的最佳模型权重
├── logs/                     # 训练日志
├── data/                     # 空目录，预留给 FashionMNIST 等示例数据
├── .vscode/                  # VS Code / Trae 编辑器配置
├── __pycache__/              # Python 自动生成的字节码缓存
└── README.md                 # 本项目说明文档
```

---

## 二、文件夹说明

### 1. `fruits-main/` —— 原始数据集

从压缩包解压得到的原始目录，注意实际层级里有两层 `fruits`：

```text
fruits-main/
└── 9c5ed-main/
    └── fruits/          # 外层 fruits：压缩包自带目录，只有 1 个子文件夹
        └── fruits/      # 内层 fruits：真正的数据根目录
            ├── apple/   # 288 张苹果图片
            ├── banana/  # 275 张香蕉图片
            ├── grape/   # 216 张葡萄图片
            ├── orange/  # 276 张橙子图片
            └── pear/    # 251 张梨图片
```

- 共计 **1306 张**图片，每个类别一个子文件夹。
- 脚本读取时路径必须指向**内层** `fruits`（`fruits-main/9c5ed-main/fruits/fruits`），否则会把外层 `fruits` 当成唯一类别，导致图片数为 0。

### 2. `fruits-main_split/` —— 划分后的数据集

由 `shujujihuafen.py` 生成，按类别分层抽样，目录结构为 `子集/类别名/图片`：

```text
fruits-main_split/
├── train/   # 训练集，1042 张（每类约 80%）
│   ├── apple/  ├── banana/  ├── grape/  ├── orange/  └── pear/
├── val/     # 验证集，0 张（当前 SPLIT_RATIO 中 val=0.0）
└── test/    # 测试集，264 张（每类约 20%）
    ├── apple/  ├── banana/  ├── grape/  ├── orange/  └── pear/
```

- `train.py` 读取 `train/` 后，再用 `random_split` 按 8:2 拆出训练/验证子集，因此训练时仍会有验证集。
- `model_test.py` 读取 `test/` 做最终评估。
- 由于 `val/` 为空，`model_to_device.py` 若直接读取 `val/` 会报 `FileNotFoundError`。

### 3. `best_wt_pth/` —— 模型权重目录

- `best_wt.pth`：`train.py` 训练过程中按最高验证准确率保存的模型权重（约 23.7 MB），测试集准确率约 86%。`fruit_gui.py` 默认加载该文件。

### 4. `logs/` —— 训练日志目录

`train.py` 每次运行都会以 `train_YYYYMMDD_HHMMSS.log` 命名保存终端输出，内容包括每个 epoch 的 Train Loss / Val Loss / Train Acc / Val Acc 以及最佳模型保存时间。

现有 9 个日志：`train_20261219_*.log` 为早期调试记录，`train_20261223_*.log` 为修复 5 分类输出层后的正式训练记录，其中 `train_20261223_123335.log` 对应峰值验证准确率 0.8942 的那次训练。

### 5. `data/` —— 预留空目录

目前为空，原本用于存放 `FashionMNIST` 等示例数据集（`plot.py` 和 `train.py` 中被注释掉的 FashionMNIST 代码），与水果识别主流程无关。

### 6. `.vscode/` —— 编辑器配置

存放 `settings.json`，用于 VS Code / Trae 的工作区设置（如 Python 解释器等），不影响程序运行。

### 7. `__pycache__/` —— Python 字节码缓存

Python 运行脚本时自动生成的 `.pyc` 缓存文件，可随时删除，会自动重建。其中 `AlexNet.*`、`LeNext.*`、`download_cats_dogs.*` 等是早期项目残留的缓存，可忽略。

---

## 三、脚本文件说明

### `GoogelNet.py` —— 模型定义

- `inception` 类：实现 Inception 模块，包含 1×1 卷积分支、1×1→3×3 分支、1×1→5×5 分支、3×3 最大池化→1×1 卷积分支，四路在通道维拼接。
- `GoogelNet` 类：完整网络，`b1`~`b5` 依次为卷积 / 池化 / 多个 Inception / 全局平均池化 / 全连接层，最后一层输出维度为 **5**，对应 5 个水果类别。
- 使用 Kaiming 正态初始化卷积层权重，线性层用正态初始化。
- 直接运行会打印模型结构与参数量（依赖 `torchsummary`）。

### `shujujihuafen.py` —— 数据集划分

- 数据源：`fruits-main/9c5ed-main/fruits/fruits`
- 输出目录：`fruits-main_split`
- 划分比例：`SPLIT_RATIO = {'train': 0.8, 'val': 0.0, 'test': 0.2}`
- 按类别分别打乱后取前 80% 作 train，其余作 test（固定随机种子 `seed=0`，结果可复现）。修改比例后重新运行会向目标目录追加拷贝，建议先清空 `fruits-main_split` 再运行。

### `normalize_dataset.py` —— 数据集统计

- 优先使用 `fruits-main_split/train`（只用训练集统计，避免验证集/测试集信息泄漏），否则退回原始数据集。
- 最多抽样 2000 张图片，计算 RGB 三通道均值与标准差。
- 当前训练/推理统一使用的归一化参数为：
  - `mean = [0.8283, 0.7404, 0.5923]`
  - `std  = [0.2253, 0.2714, 0.3724]`
- 提供 `get_normalize_transform()` 供其他脚本调用。

### `train.py` —— 训练脚本（主入口）

- 读取 `fruits-main_split/train`，预处理：`Resize((224, 224)) → ToTensor → Normalize(mean/std 同上)`。
- 用 `random_split` 将训练集按 8:2 拆成训练/验证子集。
- `DataLoader`：`batch_size=64`，`shuffle=True`，`num_workers=2`。
- 优化器：`Adam(lr=0.001)`；损失函数：`CrossEntropyLoss`。
- 每个 epoch 记录 Train/Val 的 Loss 与 Acc；验证集准确率创新高时保存权重到 `best_wt_pth/best_wt.pth`。
- 训练结束后：
  - 把指标保存为 `train_process_data.csv`（列：`epoch, train_loss, val_loss, train_acc, val_acc`）
  - 绘制损失/准确率曲线保存为 `acc_loss.png`
  - 终端输出通过 `Tee` 同时写入 `logs/train_*.log`
- 当前默认 `epochs=20`（日志中的长训练手动改成了 50）。

### `model_test.py` —— 测试 / 预测脚本

- 加载 `best_wt_pth/best_wt.pth`，在 `fruits-main_split/test` 上按训练一致的预处理做评估，输出 `test_acc`。
- `if __name__ == '__main__'` 中当前只调用 `test_data_process()` 和 `test_process()`；下方被注释的代码是逐张图片打印“预测值 / 真实值”的版本，取消注释后可使用（类别列表为 `['apple', 'banana', 'grape', 'orange', 'pear']`）。

### `fruit_gui.py` —— PyQt5 图形界面

单文件 GUI 程序，启动时一次性加载模型并常驻显存/内存：

- **左侧**：图片预览区，等比例缩放显示所选图片。
- **右侧**：
  - 权重文件区域：`QLineEdit` 显示当前权重路径（默认 `best_wt_pth/best_wt.pth`），可手动修改后按回车加载，或点“浏览”选择 `.pth/.pt` 文件；下方显示“已加载：xxx”状态。
  - “选择图片”“开始识别”按钮。
  - 识别结果与置信度文本。
  - 5 个类别各自的概率进度条。
- `FruitPredictor` 类：封装模型加载与 `predict()` 推理（`@torch.no_grad` + `softmax`），与 Qt 界面解耦。
- 预处理与训练严格一致：`Resize((224, 224)) → ToTensor → Normalize([0.8283, 0.7404, 0.5923], [0.2253, 0.2714, 0.3724])`。
- 界面样式集中在 `MainWindow._style()`（QSS），逻辑与外观分离。

### 其他辅助 / 遗留脚本

| 文件 | 作用 |
|---|---|
| `test.py` | 简单的 CUDA 自检脚本：打印 `torch.cuda.is_available()`、设备名和显卡型号 |
| `model_to_device.py` | 早期猫狗二分类实验的推理脚本（使用 ImageNet 归一化、类别为 `['cat', 'dog']`），路径仍指向 `fruits-main_split/val` 与旧图片，不参与当前水果流程 |
| `plot.py` | FashionMNIST 数据可视化示例：下载/读取数据并显示一批图片，属于早期练习代码 |
| `train_process_data.csv` | 最近一次训练（日志 `train_20261223_*`）每个 epoch 的 loss/acc 数据 |
| `acc_loss.png` | `train.py` 训练结束后生成的 Loss 与 Accuracy 曲线图 |

---

## 四、快速开始

### 1. 环境依赖

```powershell
pip install torch torchvision numpy pandas matplotlib pillow pyqt5 torchsummary
```

> 注：`sklearn` 包名已弃用，实际 `import sklearn` 对应安装的是 `scikit-learn`。

### 2. 数据划分

```powershell
python shujujihuafen.py
```

预期输出每类 train/test 数量，最后总计 `train=1042 val=0 test=264`。

### 3. 统计归一化参数（可选）

```powershell
python normalize_dataset.py
```

如修改了数据集，可重新统计 mean/std 并同步更新 `train.py`、`fruit_gui.py`、`model_test.py` 中的 `Normalize` 参数。

### 4. 训练模型

```powershell
python train.py
```

训练日志保存在 `logs/`，最佳权重保存在 `best_wt_pth/best_wt.pth`。

### 5. 测试评估

```powershell
python model_test.py
```

输出形如：`test_acc: 0.8598484848484849`。

### 6. 启动图形界面

```powershell
python fruit_gui.py
```

在界面中选择水果图片 → 点击“开始识别”，即可看到类别、置信度和各类概率条；也可在顶部更换权重文件后再识别。

---

## 五、注意事项与已知现象

1. **类别顺序必须一致**：`CLASSES = ['apple', 'banana', 'grape', 'orange', 'pear']` 是 `ImageFolder` 按文件夹名排序的结果，训练集目录名顺序不可随意调整。
2. **模型输出层**：网络最后一层为 `nn.Linear(1024, 5)`，若改为其他类别数需同步修改并重新训练。
3. **验证集为空**：`SPLIT_RATIO` 中 `val=0.0`，因此 `fruits-main_split/val` 为空；训练时的验证集来自 `train.py` 中的 `random_split`，测试请使用 `test/`。
4. **训练波动**：训练日志中验证准确率偶尔会明显回落再恢复（如第 16、36 个 epoch），原因是固定学习率 0.001 且无调度器/梯度裁剪、验证集仅 208 张。可按需加入 `ReduceLROnPlateau`、`AdamW + weight_decay`、`clip_grad_norm_` 或 BatchNorm 提升稳定性。
5. **训练/推理预处理一致**：GUI 与测试脚本中的归一化参数必须与 `train.py` 保持一致，否则精度会明显下降。
6. **`best_wt.pth` 格式**：保存的是 `state_dict`（`torch.save(best_w_b, ...)`），加载时使用 `model.load_state_dict(torch.load(..., map_location=device))`。
