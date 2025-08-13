import os
import random
import shutil


def split_train_validation_data(src_data_folder, target_data_folder):
    # 获取所有数字文件夹
    digit_folders = sorted([f for f in os.listdir(src_data_folder) if os.path.isdir(os.path.join(src_data_folder, f))])

    # 遍历每个数字文件夹
    for digit_folder in digit_folders:
        images_folder_path = os.path.join(src_data_folder, digit_folder)

        # 检查文件夹是否存在
        if not os.path.exists(images_folder_path):
            print(f"Skipping {digit_folder}, folder not found.")
            continue

        # 创建标签文件夹
        train_data_folder = os.path.join(target_data_folder, "train", digit_folder)
        validation_data_folder = os.path.join(target_data_folder, "validation", digit_folder)
        os.makedirs(train_data_folder, exist_ok=True)
        os.makedirs(validation_data_folder, exist_ok=True)

        # 获取文件夹下所有图片文件
        image_files = [f for f in os.listdir(images_folder_path) if f.endswith('.jpg') or f.endswith('.png')]

        # 随机打乱图片文件列表
        random.shuffle(image_files)

        # 把训练集和验证集分为7：3
        split_index = int(len(image_files) * 0.7)

        # 将图片分为训练集和验证集
        train_images = image_files[:split_index]  #训练集
        validation_images = image_files[split_index:]  #验证集

        # 复制图片到目标文件夹
        for image_file in train_images:
            src_img_path = os.path.join(images_folder_path, image_file)
            dst_img_path = os.path.join(train_data_folder, image_file)

            shutil.copy2(src_img_path, dst_img_path)



        for image_file in validation_images:
            src_img_path = os.path.join(images_folder_path, image_file)
            dst_img_path = os.path.join(validation_data_folder, image_file)
            shutil.copy2(src_img_path, dst_img_path)

if __name__ == '__main__':
    src_data_folder = "train_data"  # 原始数据集路径
    target_data_folder = "split_data"  # 数据集目标文件夹路径
    split_train_validation_data(src_data_folder, target_data_folder)



    print("*****************************************************************")
    print("数据集已分割并调整大小完成，请在{}目录下查看".format(target_data_folder))



