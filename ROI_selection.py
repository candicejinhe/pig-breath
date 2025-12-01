import os
import xml.etree.ElementTree as ET

# 输入和输出目录
input_dir = "2min/xml"
output_dir = "2min/ROI"
os.makedirs(output_dir, exist_ok=True)

# 遍历输入目录下的所有 XML 文件
for filename in os.listdir(input_dir):
    if filename.endswith(".xml"):
        input_file = os.path.join(input_dir, filename)
        
        # 读取 XML 文件
        tree = ET.parse(input_file)
        root = tree.getroot()
        
        # 遍历所有 object 节点
        for obj in root.findall("object"):
            robndbox = obj.find("robndbox")
            if robndbox is not None:
                # 提取 w 和 h
                w = float(robndbox.find("w").text)
                h = float(robndbox.find("h").text)
                
                # 对比 w 和 h，将较大的值除以 3
                if w > h:
                    robndbox.find("w").text = f"{w / 3:.6f}"
                else:
                    robndbox.find("h").text = f"{h / 3:.6f}"
        
        # 保存修改后的 XML 文件到输出目录
        output_file = os.path.join(output_dir, filename)
        tree.write(output_file, encoding="utf-8", xml_declaration=True)

print(f"save all: {output_dir}")
