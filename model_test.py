import os
import torch
from torchvision.datasets import ImageFolder
from torchvision import transforms
import numpy as np
import torch.utils.data as Data
from GoogelNet import GoogelNet, inception

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def test_data_process():
    # 与训练时保持一致的预处理：缩放到 224x224 + 转张量 + 归一化
    normalize = transforms.Normalize(mean=[0.8283, 0.7404, 0.5923], std=[0.2253, 0.2714, 0.3724])
    test_transform = transforms.Compose([transforms.Resize(size=(224, 224)), transforms.ToTensor(), normalize])
    test_dataset = ImageFolder(root=os.path.join(BASE_DIR, 'fruits-main_split/test'), transform=test_transform)
    test_loader = Data.DataLoader(dataset=test_dataset,
                                  batch_size=1,
                                  shuffle=True,
                                  num_workers=0
                                  )
    return test_loader

def test_process(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model =model.to(device)
    test_acc = 0.0
    test_num = 0

    with torch.no_grad():                                        # 测试时，关闭梯度计算，节省内存
        # 遍历测试集
        for image,labels in test_loader:
            image = image.to(device)
            labels = labels.to(device)
            model.eval()
            # 前向传播 ，获取预测结果
            outputs = model(image)
            # 获取预测结果 ，取最大值的索引 ，作为预测类别
            predicted = torch.argmax(outputs, 1)
            test_acc += torch.sum(predicted == labels.data)
            test_num += image.size(0)
    test_acc = test_acc.double().item() / test_num
    print("test_acc:", test_acc)

     
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GoogelNet(inception).to(device)
    model.load_state_dict(torch.load(os.path.join(BASE_DIR, 'best_wt_pth', 'best_wt.pth'), map_location=device))
    test_loader = test_data_process()
    test_process(model, test_loader)


    
    model = model.to(device)
    classes = ['apple', 'banana','grape', 'orange', 'pear']
    for image,labels in test_loader:
            image = image.to(device)
            labels = labels.to(device)
            model.eval()
            # 前向传播 ，获取预测结果
            outputs = model(image)
            # 获取预测结果 ，取最大值的索引 ，作为预测类别
            predicted = torch.argmax(outputs, 1)
            result = predicted.item()
            label = labels.item()
            print("预测值：", classes[result], "-----------", "真实值：", classes[label])
         