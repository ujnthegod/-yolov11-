import json
import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from tqdm import tqdm
import shutil

# --- 1. 路径配置 ---
OLD_JSON_DIR = r"D:\pyproject\hd1\hagrid-sample-30k-384p\ann_train_val"
OLD_IMG_DIR = r"D:\pyproject\hd1\datasets\images" 
NEW_IMG_DIR = r"D:\pyproject\21h\datasets\images"
NEW_LABEL_DIR = r"D:\pyproject\21h\datasets\labels"
MODEL_PATH = r"D:\pyproject\21h\hand_landmarker.task"

os.makedirs(NEW_IMG_DIR, exist_ok=True)
os.makedirs(NEW_LABEL_DIR, exist_ok=True)

class_names = ["call", "dislike", "fist", "four", "like", "mute", "ok", "one", "palm", "peace", "peace_inverted", "rock", "stop", "stop_inverted", "three", "three2", "two_up", "two_up_inverted"]
class_map = {name: i for i, name in enumerate(class_names)}

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

def process():
    print(f"🚀 开始扫描 JSON 目录: {OLD_JSON_DIR}")
    if not os.path.exists(OLD_JSON_DIR):
        print(f"路径不存在: {OLD_JSON_DIR}")
        return

    json_files = [f for f in os.listdir(OLD_JSON_DIR) if f.endswith('.json')]
    
    if not json_files:
        print("该文件夹下没找到任何 JSON 文件")
        return

    for json_name in json_files:
        # 修正：处理 ann_ 前缀
        label_key = json_name.replace('ann_', '').replace('.json', '')
        
        if label_key not in class_map:
            continue
        
        print(f"\n正在处理类别: {label_key}")
        
        with open(os.path.join(OLD_JSON_DIR, json_name), 'r', encoding='utf-8') as f:
            data = json.load(f)

        success_count = 0
        for img_id, info in tqdm(data.items(), desc=f"Processing {label_key}"):
            src_img_path = os.path.join(OLD_IMG_DIR, f"{img_id}.jpg")
            
            if not os.path.exists(src_img_path):
                continue
            
            image = cv2.imread(src_img_path)
            if image is None: continue
            
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
            
            detection_result = detector.detect(mp_image)
            
            if detection_result.hand_landmarks:
                # 确定识别到了才生成文件
                dst_img_path = os.path.join(NEW_IMG_DIR, f"{img_id}.jpg")
                if not os.path.exists(dst_img_path):
                    shutil.copy(src_img_path, dst_img_path)
                
                landmarks = detection_result.hand_landmarks[0]
                class_id = class_map[label_key]
                
                # 获取原 JSON 的 bbox (HaGRID 格式为 [x, y, w, h] 且已归一化)
                tl_x, tl_y, w, h = info['bboxes'][0]
                cx, cy = tl_x + w/2, tl_y + h/2
                
                kpts_str = ""
                for lm in landmarks:
                    kpts_str += f" {lm.x:.6f} {lm.y:.6f} 2.000000"
                
                with open(os.path.join(NEW_LABEL_DIR, f"{img_id}.txt"), 'w') as f_txt:
                    f_txt.write(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}{kpts_str}\n")
                
                success_count += 1

        print(f"{label_key} 完成，生成 {success_count} 个文件。")

if __name__ == "__main__":
    process()