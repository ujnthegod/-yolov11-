from ultralytics import YOLO

# 1. 加载预训练模型 (YOLO11n-pose 是目前最轻量且速度最快的)
model = YOLO("yolo11n-pose.pt") 

if __name__ == "__main__":
    # 2. 开始训练
    model.train(
        data=r"D:\pyproject\21h\hand_pose.yaml",
        epochs=100,         # 训练轮次
        imgsz=640,          # 图像尺寸
        batch=16,           # 根据 3060 的 6G 显存调整，若爆显存请改小至 8
        device=0,           # 使用 GPU
        workers=4,          # 数据读取线程
        project="hand_21h", # 项目名称
        name="yolo11_hand_pose"
    )