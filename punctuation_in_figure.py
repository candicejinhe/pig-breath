import cv2
import numpy as np
import os
# 文件路径
image_path = r'对照/1/frame_0000.jpg'  # 替换为你的原图路径
coordinates_file = r'对照输出/TU1/1/pig1_top_50_dis_pixel.txt'  # 替换为存储坐标的文件路径
output_path = r'1-pig1-hou.jpg'  # 输出图像路径

# 获取文件的绝对路径
image_path = os.path.abspath(image_path)
coordinates_file = os.path.abspath(coordinates_file)
output_path = os.path.abspath(output_path)

# 加载原图
image = cv2.imread(image_path)

# 检查图像是否加载成功
if image is None:
    print("Error: Unable to load image.")
    exit()

# 获取图像的高度和宽度
image_height, image_width = image.shape[:2]

# 打开并读取坐标文件
points_info = []
with open(coordinates_file, 'r', encoding='utf-8') as file:  # 添加 encoding='utf-8' 以确保支持非 ASCII 字符
    for line in file:
        if line.strip():
            # 提取坐标
            parts = line.split(":")[0]  # 获取 "Pixel (x, y)" 部分
            coords_str = parts.strip()[7:-1]  # 去掉 "Pixel (" 和 ")"
            x, y = map(int, coords_str.split(", "))  # 将坐标解析为整数
            points_info.append((x, y))

# 在图像上标记点
for x, y in points_info:
    # 直接使用从文件中读取的坐标
    # 图像坐标系与文件坐标系一致，不需要进行调整

    # 绘制点（红色圆点）
    cv2.circle(image, (x, y), radius=5, color=(0, 0, 255), thickness=-1)  # 红色点

# 保存标注后的图像
cv2.imwrite(output_path, image)
print(f"Annotated image saved to {output_path}")
