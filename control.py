import cv2
import pyautogui
from ultralytics import YOLO
import screen_brightness_control as sbc  # 导入亮度控制库

# 1. 加载模型
model = YOLO(r"D:\pyproject\21h\best.pt")

# 2. 控制逻辑配置
# 我们把动作分为“按键动作”和“自定义函数动作”
GESTURE_ACTIONS = {
    "palm": "volumemute",    # 静音
    "one": "volumeup",      # 增加音量
    "two_up": "volumedown", # 减小音量
    "ok": "enter",          # 回车
}

# 亮度调节步长
BRIGHTNESS_STEP = 5

last_gesture = None
gesture_hold_count = 0 
HOLD_THRESHOLD = 5  # 连续5帧触发

cap = cv2.VideoCapture(0)

print("系统启动成功！")
print("👍 Like: 增加亮度 | 👎 Dislike: 降低亮度 | ✋ Palm: 静音 | ☝ One/Two: 音量调节")

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    results = model.predict(frame, conf=0.7, verbose=False)
    
    current_gesture = None
    for r in results:
        if len(r.boxes) > 0:
            cls_id = int(r.boxes.cls[0])
            current_gesture = model.names[cls_id]
            frame = r.plot()

    # --- 核心控制逻辑 ---
    if current_gesture:
        if current_gesture == last_gesture:
            gesture_hold_count += 1
        else:
            gesture_hold_count = 1
            last_gesture = current_gesture
        
        # 达到防抖阈值
        if gesture_hold_count == HOLD_THRESHOLD:
            # 1. 处理亮度调节 (like/dislike)
            if current_gesture == "like":
                curr_br = sbc.get_brightness(display=0)[0]
                sbc.set_brightness(min(100, curr_br + BRIGHTNESS_STEP))
                print(f"亮度增加至: {min(100, curr_br + BRIGHTNESS_STEP)}%")
                
            elif current_gesture == "dislike":
                curr_br = sbc.get_brightness(display=0)[0]
                sbc.set_brightness(max(0, curr_br - BRIGHTNESS_STEP))
                print(f"亮度降低至: {max(0, curr_br - BRIGHTNESS_STEP)}%")

            # 2. 处理普通按键动作
            elif current_gesture in GESTURE_ACTIONS:
                action = GESTURE_ACTIONS[current_gesture]
                pyautogui.press(action)
                print(f"触发动作: {current_gesture} -> 执行 {action}")
            
            # 动作执行后重置计数器
            gesture_hold_count = 0 
    else:
        gesture_hold_count = 0
        last_gesture = None

    cv2.imshow("Gesture Control System", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()