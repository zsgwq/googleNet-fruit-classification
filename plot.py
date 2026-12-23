from torchvision.datasets import FashionMNIST
from torchvision import transforms
import numpy as np
import torch.utils.data as Data
import matplotlib.pyplot as plt
import os
from train import BASE_DIR

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

train_dataset = FashionMNIST(root=os.path.join(BASE_DIR, 'data'), train=True,  
                             transform=transforms.Compose([transforms.Resize(size = 224),transforms.ToTensor()]),
                             download=True)
train_loader = Data.DataLoader(dataset=train_dataset, batch_size=64, shuffle=True, num_workers=0)
# h = 5
# for i in range(h):
#     print(train_loader)
for step, (x, y) in enumerate(train_loader):
    if step == 0:
        break
batch_x = x.squeeze().numpy()
batch_y = y.numpy()
# 打印batch_x和batch_y的形状
print(batch_x.shape, batch_y.shape)     

# 打印batch_x和batch_y的形状
print(batch_x.shape, batch_y.shape)

classlabel = train_dataset.classes
print(classlabel)
print(batch_x.shape, batch_y.shape)

plt.figure(figsize=(12, 6))
for i in range(len(batch_y)):
    plt.subplot(4, 16, i + 1)
    plt.imshow(batch_x[i], cmap='gray')
    plt.title(classlabel[batch_y[i]])
    plt.axis('off')
plt.show()
