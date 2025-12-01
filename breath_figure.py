import cv2
import math
import numpy as np
import os
import xml.etree.ElementTree as ET
from scipy.signal import butter, filtfilt
import time

# 定义计算点到线段的距离（向量化优化）
def point_to_line_distance_vectorized(coords, points):
    # coords: Nx2, points: 4x2
    distances = np.empty((len(coords), 4), dtype=np.float32)
    for i in range(4):
        p1 = points[i]
        p2 = points[(i + 1) % 4]
        x0, y0 = coords[:, 1], coords[:, 0]  # x=col, y=row
        x1, y1 = p1
        x2, y2 = p2
        num = np.abs((y2 - y1)*x0 - (x2 - x1)*y0 + x2*y1 - y2*x1)
        denom = np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
        distances[:, i] = num / denom
    min_distances = np.min(distances, axis=1)
    return min_distances

# 定义旋转点函数
def rotate_point(x, y, cx, cy, angle):
    s = math.sin(angle)
    c = math.cos(angle)
    x_new = c * (x - cx) + s * (y - cy) + cx
    y_new = -s * (x - cx) + c * (y - cy) + cy
    return x_new, y_new

# 计算旋转框四个顶点
def get_rotated_box(cx, cy, w, h, angle):
    half_w = w / 2
    half_h = h / 2
    points = [
        (-half_w, half_h),
        (half_w, half_h),
        (half_w, -half_h),
        (-half_w, -half_h)
    ]
    rotated_points = []
    for px, py in points:
        rx, ry = rotate_point(px, py, 0, 0, angle)
        rotated_points.append((rx + cx, cy - ry))
    return np.array(rotated_points, dtype=np.int32)

# Butterworth 低通滤波器
def butter_lowpass(cutoff, fs, order=4):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def butter_lowpass_filter(data, cutoff, fs, order=4):
    b, a = butter_lowpass(cutoff, fs, order)
    y = filtfilt(b, a, data)
    return y

# 优化导数（递归修正）
def optimize_derivative_recursive(derivative, threshold=9):
    optimized_derivative = derivative.copy()
    modified = True
    while modified:
        modified = False
        i = 0
        while i < len(optimized_derivative):
            if optimized_derivative[i] > 0:
                start = i
                while i < len(optimized_derivative) and optimized_derivative[i] > 0:
                    i += 1
                end = i
                if end - start <= threshold and start != 0:
                    optimized_derivative[start:end] = -optimized_derivative[start:end]
                    modified = True
            elif optimized_derivative[i] < 0:
                start = i
                while i < len(optimized_derivative) and optimized_derivative[i] < 0:
                    i += 1
                end = i
                if end - start <= threshold and start != 0:
                    optimized_derivative[start:end] = -optimized_derivative[start:end]
                    modified = True
            else:
                i += 1
    return optimized_derivative

# 生成猪唯一ID
def pig_uid_from_robndbox(robndbox, decimals=(1,1,1,1,3)):
    tags = ['cx','cy','w','h','angle']
    parts = []
    for tag, prec in zip(tags, decimals):
        v = float(robndbox.find(tag).text)
        parts.append(f"{v:.{prec}f}")
    return "pig_" + "_".join(parts)

# 提取 ROI 并计算像素时间序列
def extract_pixel_series(video_frames, xml_file, output_path):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    all_breaths_per_minute = []

    for obj in root.findall("object"):
        total_start = time.perf_counter()
        robndbox = obj.find("robndbox")
        cx = float(robndbox.find("cx").text)
        cy = float(robndbox.find("cy").text)
        w = float(robndbox.find("w").text)
        h = float(robndbox.find("h").text)
        angle = float(robndbox.find("angle").text)

        pig_uid = pig_uid_from_robndbox(robndbox)
        points = get_rotated_box(cx, cy, w, h, angle)
        print(f"[TARGET] {pig_uid}  |  cx={cx:.4f}, cy={cy:.4f}, w={w:.4f}, h={h:.4f}, angle={angle:.6f}")
        print(f"[BOX] Rotated Box Coordinates: {points.tolist()}")

        # 初始化时间序列
        time_series = None
        frame_means, frame_stds = [], []

        # 一次性读取所有帧图像并转换为RGB
        frames_rgb = [cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB) for f in video_frames]

        # 遍历帧计算每个像素的归一化RGB和
        for frame in frames_rgb:
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [points], 255)
            coords = np.column_stack(np.where(mask > 0))
            pixel_sums = frame[coords[:,0], coords[:,1]].sum(axis=1).astype(np.float32)
            mean, std = pixel_sums.mean(), pixel_sums.std()
            frame_means.append(mean)
            frame_stds.append(std)
            normalized_sums = (pixel_sums - mean) / std

            if time_series is None:
                time_series = np.zeros((len(coords), len(video_frames)), dtype=np.float32)
            time_series[:, len(frame_means)-1] = normalized_sums

        # 计算每个像素的时间序列标准差，选择前10%
        pixel_std = np.std(time_series, axis=1)
        top_10_idx = np.argsort(pixel_std)[-int(0.1 * len(pixel_std)):]
        top_coords = coords[top_10_idx]

        # 计算每个像素到边界最小距离并删除靠近边界的50%
        occlusion_start = time.perf_counter()
        distances = point_to_line_distance_vectorized(top_coords, points)
        sorted_idx = np.argsort(distances)
        remaining_coords = top_coords[sorted_idx[int(len(sorted_idx)*0.5):]]
        occlusion_end = time.perf_counter()
        print(f"[OCCLUSION TIME] {occlusion_end - occlusion_start:.6f} sec")

        # 保存每帧平均归一化RGB
        avg_rgb_sums = []
        for i, frame in enumerate(frames_rgb):
            pixel_vals = frame[remaining_coords[:,0], remaining_coords[:,1]].sum(axis=1)
            normalized_vals = (pixel_vals - frame_means[i]) / frame_stds[i]
            avg_rgb_sums.append(normalized_vals.mean())

        avg_rgb_sums = np.array(avg_rgb_sums)
        window_size = 15
        smoothed = np.convolve(avg_rgb_sums, np.ones(window_size)/window_size, mode='same')
        filtered = butter_lowpass_filter(smoothed, cutoff=2, fs=25)

        derivative = np.gradient(filtered)

        # 计算呼吸次数
        def count_breaths(derivative):
            zero_crossings = np.where(np.diff(np.sign(derivative)))[0]
            odd_zero = zero_crossings[::2]
            return max(len(odd_zero)-1, 0)

        breath_count = count_breaths(derivative)
        frame_count = len(video_frames)
        breaths_per_minute = breath_count / frame_count * 1500
        print(f"Breaths before optimization: {breaths_per_minute}")

        threshold = 12 if breaths_per_minute < 40 else 6
        optimized_derivative = optimize_derivative_recursive(derivative, threshold)
        optimized_breath_count = count_breaths(optimized_derivative)
        optimized_breaths_per_minute = optimized_breath_count / frame_count * 1500
        print(f"Optimized Breaths: {optimized_breaths_per_minute}")
        all_breaths_per_minute.append(optimized_breaths_per_minute)

        total_end = time.perf_counter()
        print(f"[TIME] Occlusion: {occlusion_end - occlusion_start:.4f} sec | Total: {total_end - total_start:.4f} sec | Ratio = {(occlusion_end - occlusion_start)/(total_end - total_start)*100:.6f}%")
        # ←—————— 新增代码开始 ——————
        # 保存每头猪的时间记录
        time_record_file = os.path.join(output_path, f"{pig_uid}_time_record.txt")
        with open(time_record_file, "w") as f:
            f.write("Occlusion_Handling_Time(s)\tTotal_Time(s)\n")
            f.write(f"{occlusion_end - occlusion_start:.6f}\t{total_end - total_start:.6f}\n")
        # ←—————— 新增代码结束 ——————
# 使用示例
frame_dir = "night/N004"
xml_file = "night/ROI/N004.xml"
output_path = "night输出/N004-time"
os.makedirs(output_path, exist_ok=True)
video_frames = sorted([os.path.join(frame_dir, f) for f in os.listdir(frame_dir) if f.endswith((".jpg",".png"))])

extract_pixel_series(video_frames, xml_file, output_path)
