import copy
import os
import sys
import time
from torchvision.datasets import ImageFolder
import pandas as pd
import torch
from torchvision import transforms
import torch.utils.data as Data
import matplotlib.pyplot as plt
from GoogelNet import GoogelNet, inception
import torch.nn as  nn



device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")      # 设备选择，优先使用GPU

BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # 脚本所在目录，避免依赖工作目录
SAVE_DIR = os.path.join(BASE_DIR, 'best_wt_pth')               # 最佳权重保存目录
LOG_DIR = os.path.join(BASE_DIR, 'logs')                       # 训练日志保存目录
os.makedirs(SAVE_DIR, exist_ok=True)


class Tee:
    """将输出同时写入终端和日志文件"""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()
        return len(data)

    def flush(self):
        for s in self.streams:
            s.flush()

# train_dataset = FashionMNIST(root='./data/', train=True,
#                              transform=transforms.Compose([transforms.Resize(size = 224),transforms.ToTensor()]),
#                              download=True)
# train_loader = Data.DataLoader(dataset=train_dataset, batch_size=64, shuffle=True, num_workers=0)


def train_val_data_process():

    
    # val_transformers= transforms.Compose([transforms.Resize(size = 224),transforms.ToTensor()])     # 验证数据数据集转换器
    normalize = transforms.Normalize(mean=[0.8283, 0.7404, 0.5923], std=[0.2253, 0.2714, 0.3724])             # 归一化转换器
    train_transformers= transforms.Compose([transforms.Resize(size = (224, 224)),transforms.ToTensor(), normalize])   # 训练数据集转换器   
    train_data = ImageFolder(root=os.path.join(BASE_DIR, 'fruits-main_split/train'), transform=train_transformers)

    # val_data = ImageFolder(root=os.path.join(BASE_DIR, 'fruits-main_split/val'), transform=val_transformers)

    # print(train_data.class_to_idx)
    # print(val_data.class_to_idx)

    train_data, val_data  = Data.random_split(train_data, [round(0.8*len(train_data)), round(0.2*len(train_data))])

    train_loader = Data.DataLoader(dataset=train_data,
                                batch_size=64,
                                shuffle=True,
                                num_workers=2)
    val_loader = Data.DataLoader(dataset=val_data,
                              batch_size=64,
                              shuffle=True,
                              num_workers=2)



    # train_dataset = FashionMNIST(root=os.path.join(BASE_DIR, 'data'), train=True,
    #                               transform=transforms.Compose([transforms.Resize(size = 224),transforms.ToTensor()]),
    #                              download=False)

    # train_data, val_data  = Data.random_split(train_dataset, [round(0.8*len(train_dataset)), round(0.2*len(train_dataset))])
    # train_loader = Data.DataLoader(dataset=train_data,
    #                                batch_size=16,
    #                                shuffle=True,
    #                                num_workers=2)
    # val_loader = Data.DataLoader(dataset=val_data,
    #                              batch_size=16,
    #                              shuffle=False,
    #                              num_workers=2)
    return train_loader, val_loader


def train_process(model, train_loader, val_loader, epochs):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)       # 优化器

    criterion = nn.CrossEntropyLoss()       # 分类用交叉熵损失函数

    model  = model.to(device)
    best_w_b = copy.deepcopy(model.state_dict()) # 保存最佳模型参数
    best_acc = 0.0                               # 最佳准确率
    train_loss_list = []                         # 训练损失列表
    val_loss_list = []                           # 验证损失列表
    train_acc_list = []                          # 训练准确率列表
    val_acc_list = []                            # 验证准确率列表
    since_time  =  time.time()                   # 开始时间
    for epoch in range(epochs):
        print('Epoch {}/{}'.format(epoch, epochs - 1))
        print('-' * 10)

        train_loss = 0.0                         # 训练损失
        train_acc = 0.0                         # 训练准确率
        val_loss = 0.0                         # 验证损失
        val_acc = 0.0                         # 验证准确率

        train_num = 0                          # 训练样本数
        val_num = 0                            # 验证样本数
        for step,(images,labels) in enumerate(train_loader):
            images = images.to(device)                                                                # 输入数据
            labels = labels.to(device)                                                                # 标签
            model.train()                                                                   # 设置模型为训练模式

            outputs = model(images)                                                         # 前向传播
            pre_label = torch.argmax(outputs, dim=1)                                        # 输出预测标签

            loss = criterion(outputs, labels)                                               # 计算损失
            optimizer.zero_grad()                                                           # 清空梯度
            loss.backward()                                                                 # 反向传播
            optimizer.step()                                                                # 更新参数
            train_loss += loss.item()*images.size(0)                                        # 累加损失
            train_acc += (pre_label == labels).sum().item()                                 # 累加准确率
            train_num += images.size(0)                                                    # 累加样本数
            # print('Train Loss: {:.4f}, Train Acc: {:.4f}'.format(train_loss/train_num, train_acc/train_num))

        for step, (images, labels) in enumerate(val_loader):
            images = images.to(device)                                                            # 输入数据
            labels = labels.to(device)                                                            # 标签
            model.eval()                                                                   # 设置模型为验证模式

            outputs = model(images)                                                         # 前向传播
            pre_label = torch.argmax(outputs, dim=1)                                        # 输出预测标签
            loss = criterion(outputs, labels)                                               # 计算损失
            val_loss += loss.item()*images.size(0)                                        # 累加损失
            val_acc += (pre_label == labels).sum().item()                                 # 累加准确率
            val_num += images.size(0)                                                    # 累加样本数
            # print('Val Loss: {:.4f}, Val Acc: {:.4f}'.format(val_loss/val_num, val_acc/val_num))


        train_loss_list.append(train_loss/train_num)                                            # 训练损失列表
        val_loss_list.append(val_loss/val_num)                                            # 验证损失列表
        train_acc_list.append(train_acc/train_num)                                        # 训练准确率列表
        val_acc_list.append(val_acc/val_num)                                            # 验证准确率列表
        print('Epoch: {}/{} | Train Loss: {:.4f} |  Val Loss: {:.4f} '.format(epoch, epochs-1,train_loss_list[-1],val_loss_list[-1]))
        print('Epoch: {}/{} | Train Acc: {:.4f} |  Val Acc: {:.4f} '.format(epoch, epochs-1, train_acc_list[-1], val_acc_list[-1]))


        if val_acc_list[-1] > best_acc:

            best_w_b = copy.deepcopy(model.state_dict())               # 保存最佳模型参数
            best_acc = val_acc_list[-1]                               # 最佳准确率

            time_use = time.time() - since_time
            print('Time use: {:.0f}m {:.0f}s'.format(time_use // 60, time_use % 60))

            torch.save(best_w_b, os.path.join(SAVE_DIR, 'best_wt.pth'))                    # 保存最佳模型参数

    model.load_state_dict(best_w_b)                                # 训练结束后回载最佳模型参数

    train_process_data = pd.DataFrame(
        {'epoch': list(range(len(train_loss_list))),
         'train_loss': train_loss_list,
         'val_loss': val_loss_list,
         'train_acc': train_acc_list,
         'val_acc': val_acc_list})
    train_process_data.to_csv(os.path.join(BASE_DIR, 'train_process_data.csv'), index=False)
    return train_process_data



def matplot_acc_loss(train_process_data):
    plt.figure(figsize=(12, 8))

    plt.subplot(1, 2, 1)
    plt.plot(train_process_data["epoch"], train_process_data.train_loss, 'ro-', label='Train Loss')      # 训练损失
    plt.plot(train_process_data["epoch"], train_process_data.val_loss, 'bo-', label='Val Loss')          # 验证损失
    plt.legend()
    plt.title('Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.subplot(1, 2, 2)
    plt.plot(train_process_data["epoch"], train_process_data.train_acc, 'ro-', label='Train Acc')      # 训练准确率
    plt.plot(train_process_data["epoch"], train_process_data.val_acc, 'bo-', label='Val Acc')          # 验证准确率
    plt.legend()
    plt.title('Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.savefig(os.path.join(BASE_DIR, 'acc_loss.png'))

    plt.show()

if __name__ == '__main__':
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, time.strftime('train_%Y%m%d_%H%M%S.log'))
    log_file = open(log_path, 'w', encoding='utf-8')
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)
    try:
        model = GoogelNet(inception).to(device)
        train_loader, val_loader = train_val_data_process()
        train_process_data = train_process(model, train_loader, val_loader, epochs=50)
        matplot_acc_loss(train_process_data)
    finally:
        sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
        log_file.close()












