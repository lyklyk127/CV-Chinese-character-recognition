import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets, models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
from torchsummary import summary
import matplotlib.pyplot as plt

#对训练集进行预处理的组合操作
transform_train = transforms.Compose([
    transforms.Resize((64, 64)), #将训练集的图像大小统一为64X64
    transforms.Grayscale(), #转为灰度图像
    transforms.ToTensor(), #将图像转换为张量
])

#对验证集也进行预处理的组合操作
transform_val = transforms.Compose([
    transforms.Resize((64, 64)), #将验证集的图像统一为64X64
    transforms.Grayscale(), #转为灰度图像
    transforms.ToTensor(), #将图像转换为张量
])

train_data = datasets.ImageFolder(root='./split_data/train', transform=transform_train)
val_data = datasets.ImageFolder(root='./split_data/validation', transform=transform_val)

# 初始化模型、损失函数和优化器
num_classes = len(train_data.classes)

# 定义一个略微改动的 ResNet 模型，修改第一层卷积的输入通道数
class ModifiedResNet(nn.Module):
    def __init__(self):
        super(ModifiedResNet, self).__init__()
        self.resnet = models.resnet18(pretrained=False) #不加载预训练的权重
        # 修改第一层卷积的输入通道数，卷积核大小设置为5X5，步长为2，填充为2，且不使用偏置项
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=5, stride=2, padding=2, bias=False)
        # 修改全连接层以适应新的任务
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_classes)

    def forward(self, x):
        return self.resnet(x)

# 初始化模型
model = ModifiedResNet()



# 将模型和数据移动到 GPU 上
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# 打印模型摘要
summary(model, (1, 64, 64))

#定义交叉熵损失函数
criterion = nn.CrossEntropyLoss()

# 使用Adam优化器，添加 L2 正则化项，学习率设置为0.005，正则化参数设置为0.00002
optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=0.00002)

#创建用于训练和验证的数据加载器，pin_memory=True表示将数据加载到CUDA固定内存中,在GPU上训练模型，数据从CPU传输到GPU，如此可以提高数据加载的效率。
train_loader = DataLoader(train_data, batch_size=32, shuffle=True, pin_memory=True) #每次输入32个样本，在每次迭代前打乱数据，
val_loader = DataLoader(val_data, batch_size=32, shuffle=False, pin_memory=True) #每次输入32个样本，在每次迭代前验证集不打乱数据，

# 在开始训练之前创建一个文本文件
with open('validation_results_resnet18.txt', 'w') as file:
    file.write("Epoch\tValidation Loss\tValidation Accuracy\tValidation Precision\tValidation Recall\tValidation F1-Score\n")

# 训练模型
num_epochs = 20 #迭代次数
train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []
val_precisions, val_recalls, val_f1s = [], [], []

# 初始化变量以保存最佳模型和对应的准确率
best_val_accuracy = 0.0
best_model_state_dict = None



for epoch in range(num_epochs):
    #训练模型以及计算各项参数
    model.train()
    running_loss = 0.0
    predictions, labels = [], []

    # 使用tqdm显示进度条
    with tqdm(total=len(train_loader), desc=f'Epoch {epoch}/{num_epochs-1}', unit='batch', leave=False) as epoch_pbar:
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward() #反向传播
            optimizer.step()  #梯度下降

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            predictions.extend(predicted.cpu().numpy())
            labels.extend(targets.cpu().numpy())

            # 更新内部进度条
            epoch_pbar.set_postfix({'Loss': loss.item()})
            epoch_pbar.update()

    epoch_train_loss = running_loss / len(train_loader)
    epoch_train_accuracy = accuracy_score(labels, predictions)


    #每次迭代结束时在验证集上评估模型
    model.eval()
    running_loss = 0.0
    predictions, labels = [], []

    #此时为验证过程不需要梯度下降
    with torch.no_grad():
        #获取验证集上的真实结果和预测结果，计算相关评估指标
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)
            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)
            predictions.extend(predicted.cpu().numpy())
            labels.extend(targets.cpu().numpy())

    epoch_val_loss = running_loss / len(val_loader)
    epoch_val_accuracy = accuracy_score(labels, predictions)

    # 如果当前迭代的验证集准确率高于历史最高准确率，则更新最高准确率和对应的模型参数
    if epoch_val_accuracy > best_val_accuracy:
        best_val_accuracy = epoch_val_accuracy
        best_model_state_dict = model.state_dict()


    # 计算Accuracy、Precision、Recall和F1-Score
    epoch_val_precision = precision_score(labels, predictions, average='macro', zero_division=0)
    epoch_val_recall = recall_score(labels, predictions, average='macro')
    epoch_val_f1 = f1_score(labels, predictions, average='macro', zero_division=0)

    # 打开文件并写入当前epoch的结果
    with open('validation_results_resnet18.txt', 'a') as file:
        file.write(f"{epoch + 1:}\t    {epoch_val_loss:.4f}\t    {epoch_val_accuracy:.4f}\t    "
                   f"{epoch_val_precision:.4f}\t    {epoch_val_recall:.4f}\t    {epoch_val_f1:.4f}\n")

    # 保存到相应列表中
    val_accuracies.append(epoch_val_accuracy)
    val_precisions.append(epoch_val_precision)
    val_recalls.append(epoch_val_recall)
    val_f1s.append(epoch_val_f1)

    # 记录训练和验证的Loss和Accuracy
    train_losses.append(epoch_train_loss)
    val_losses.append(epoch_val_loss)
    train_accuracies.append(epoch_train_accuracy)
    val_accuracies.append(epoch_val_accuracy)

    # 在控制台输出Accuracy、Precision、Recall和F1-Score
    tqdm.write(f'Epoch {epoch + 1}/{num_epochs}, '
               f'Training Loss: {epoch_train_loss:.4f}, Training Accuracy: {epoch_train_accuracy:.4f}, '
               f'Validation Loss: {epoch_val_loss:.4f}, Validation Accuracy: {epoch_val_accuracy:.4f}, '
               f'Validation Precision: {epoch_val_precision:.4f}, '
               f'Validation Recall: {epoch_val_recall:.4f}, '
               f'Validation F1-Score: {epoch_val_f1:.4f}')

# 保存最佳模型的参数
torch.save(best_model_state_dict, 'best_model_resnet18.pth')

# 在控制台打印最终的Accuracy、Precision、Recall和F1-Score
print("Final Validation Accuracy:", val_accuracies[-1])
print("Final Validation Precision:", val_precisions[-1])
print("Final Validation Recall:", val_recalls[-1])
print("Final Validation F1-Score:", val_f1s[-1])


#绘制出训练集和验证集随迭代次数的损失图
plt.figure(figsize=(12, 6))
plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig('loss_results_resnet18.png')
plt.show()



#绘制出训练集和验证集随迭代次数的准确率图
plt.figure(figsize=(12, 6))
plt.plot(train_accuracies, label='Training Accuracy')
plt.plot(val_accuracies, label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('accuracy_results_resnet18.png')
plt.show()

# 绘制 Precision、Recall、F1-Score 的折线图
plt.figure(figsize=(12, 6))
#设置折线样式以免混淆
plt.plot(val_precisions, label='Precision', linestyle='--')
plt.plot(val_recalls, label='Recall', linestyle='-.')
plt.plot(val_f1s, label='F1-Score', linestyle='-')
plt.xlabel('Epoch')
plt.ylabel('Score')
plt.legend()
plt.savefig('precision_recall_f1_results_resnet18.png')
plt.show()
