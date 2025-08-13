import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageTk
import json
import tkinter as tk
from tkinter import filedialog

# 定义一个稍作修改的 ResNet18 类，使其适应输入为单通道灰度图像
class ModifiedResNet(nn.Module):
    def __init__(self):
        super(ModifiedResNet, self).__init__()
        self.resnet = models.resnet18(pretrained=False)
        self.resnet.conv1 = nn.Conv2d(1, 64, kernel_size=5, stride=2, padding=2, bias=False) # 修改第一层卷积层，使其输入为单通道图像
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, 500) # 修改全连接层，适应新的分类任务

    def forward(self, x):
        return self.resnet(x)

# 加载字符字典文件，用于将模型预测的类别转换为汉字
with open('char_dict.json', 'r') as f:
    char_dict = json.load(f)

# 定义图像预处理操作
transform = transforms.Compose([
    transforms.Resize((64, 64)),  # 转换为单通道灰度图像
    transforms.Grayscale(),# 将图像大小调整为64x64像素
    transforms.ToTensor(),         # 将图像转换为张量
])

# 加载训练好的模型
model = ModifiedResNet()
model.load_state_dict(torch.load('best_model_resnet18.pth', map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu")))  # 加载模型参数
model.eval()  # 将模型设置为评估模式

# 初始化 GUI 应用程序
root = tk.Tk()
root.title("加载模型识别汉字")
root.geometry("600x450")  # 修改窗口高度以容纳图像显示区域

# 定义函数

# 打开文件对话框并处理用户选择的图像文件
def open_file():
    file_path = filedialog.askopenfilename()  # 打开文件对话框并获取用户选择的文件路径
    if file_path:
        img = Image.open(file_path)  # 打开图像文件
        img_tensor = transform(img).unsqueeze(0)  # 对图像进行预处理并转换为张量

        # 进行推理
        with torch.no_grad():
            outputs = model(img_tensor)  # 输入模型进行推理

        predicted_class = outputs.argmax().item() + 1000  # 获取预测的类别，+1000以便与文件夹中的汉字编号进行对应
        predicted_char = char_dict.get(str(predicted_class), "Unknown")  # 根据预测的类别获取对应的汉字

        # 更新结果标签
        result_label.config(text=f"Predicted Character: {predicted_char}")

        # 显示图像
        display_image(img)

# 在 GUI 中显示图像
def display_image(img):
    img.thumbnail((500, 500))  # 将图像大小调整为适合窗口的尺寸
    img = ImageTk.PhotoImage(img)  # 将图像转换为可在 Tkinter 中显示的格式
    img_label.config(image=img)  # 在图像标签中显示图像
    img_label.image = img  # 保持对图像的引用，以防止垃圾回收


# 创建GUI界面
# 创建按钮，点击后打开文件对话框
upload_button = tk.Button(root, text="请在文件夹选择图片", command=open_file)
upload_button.pack(pady=10)

# 创建标签，用于显示预测的汉字
result_label = tk.Label(root, text="")
result_label.pack()

# 创建标签，用于显示图像
img_label = tk.Label(root)
img_label.pack()

# 运行 GUI 应用程序
root.mainloop()