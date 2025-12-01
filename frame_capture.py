import cv2
import os

def extract_frames(video_path, output_dir, frame_prefix="frame"):
    """
    从视频中严格按照帧率提取每一帧。
    
    :param video_path: 视频文件路径
    :param output_dir: 保存帧的输出目录
    :param frame_prefix: 保存帧的文件名前缀
    """
    # 检查输出目录是否存在，不存在则创建
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"can not open：{video_path}")
        return
    
    # 获取视频的帧率和总帧数
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"video frame rate: {fps} FPS, total frame count: {total_frames}")
    
    frame_count = 0

    while frame_count < total_frames:
        ret, frame = cap.read()
        if not ret:
            print("success/fail")
            break
        
        # 构造帧文件名
        frame_filename = os.path.join(output_dir, f"{frame_prefix}_{frame_count:04d}.jpg")
        
        # 保存帧
        cv2.imwrite(frame_filename, frame)
        print(f"save frame:{frame_filename}")
        
        frame_count += 1

    cap.release()
    print(f"total save {frame_count} frames")

# 使用示例
video_path = "D:/呼吸率论文及相关数据/呼吸率实验数据/最终数据集/视频/5.mp4"  # 替换为你的视频路径
#video_path = "D:/呼吸率论文及相关数据/数据分析/夜晚/视频/N002.mp4"  # 替换为你的视频路径
output_dir = "2min-test/20"    # 替换为保存帧的目录
extract_frames(video_path, output_dir)

