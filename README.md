# moondream-crowd-and-fire-detection
import cv2
import time
import base64
import requests
import threading
import numpy as np
import winsound
import pyttsx3
import csv
import os
from datetime import datetime
from ultralytics import YOLO
from collections import deque

# ==============================
# YOLO MODEL
# ==============================
yolo = YOLO("yolov8n.pt")

# ==============================
# TELEGRAM CONFIG
# ==============================
BOT_TOKEN = "8573304197:AAE89B75xYZoJHQPletHyhIsMA120siDV4Q"
CHAT_ID = "6354350348"
# ==============================
# CROWD CONFIG  ⭐ NEW
# ==============================
CROWD_THRESHOLD = 6      # number of people
CROWD_PERSIST_FRAMES = 10
crowd_frames = 0

# ==============================
# CSV LOG CONFIG
# ==============================
LOG_FILE = "alert_log.csv"

def log_alert(alert_type, message):
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode="a", newline="") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["Time", "Alert Type", "Message"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            alert_type,
            message
        ])

# ==============================
# TELEGRAM FUNCTIONS
# ==============================
def send_telegram_alert(message):
    try:
        url = f"https://api.telegram.org/bot8573304197:AAE89B75xYZoJHQPletHyhIsMA120siDV4Q/sendMessage"
        payload = {
            "chat_id": 6354350348,
            "text": message
        }
        r = requests.post(url, data=payload, timeout=10)
        print("Telegram message status:", r.status_code)
    except Exception as e:
        print("Telegram message error:", e)


def send_telegram_photo(frame, caption="Alert snapshot"):
    try:
        _, img_encoded = cv2.imencode(".jpg", frame)
        files = {
            "photo": ("alert.jpg", img_encoded.tobytes())
        }
        data = {
            "chat_id": 6354350348,
            "caption": caption
        }
        url = f"https://api.telegram.org/bot8573304197:AAE89B75xYZoJHQPletHyhIsMA120siDV4Q/sendPhoto"
        r = requests.post(url, files=files, data=data, timeout=15)
        print("Telegram photo status:", r.status_code)
    except Exception as e:
        print("Telegram photo error:", e)


# ==============================
# ALERT SYSTEM
# ==============================
last_alert_time = 0
ALERT_GAP = 6

def play_beep(alert_type):
    if alert_type == "fire":
        winsound.Beep(2000, 900)
    elif alert_type == "spill":
        winsound.Beep(900, 700)
    elif alert_type == "crowd":
        winsound.Beep(1500, 400)

def voice_alert(message):
    engine = pyttsx3.init()
    engine.setProperty("rate", 160)
    engine.say(message)
    engine.runAndWait()

def trigger_alert(alert_type, message, frame):
    global last_alert_time
    if time.time() - last_alert_time > ALERT_GAP:
        log_alert(alert_type, message)
        threading.Thread(target=play_beep, args=(alert_type,), daemon=True).start()
        threading.Thread(target=voice_alert, args=(message,), daemon=True).start()
        threading.Thread(target=send_telegram_alert, args=(f"⚠️ {message}",), daemon=True).start()
        threading.Thread(target=send_telegram_photo, args=(frame.copy(), f"⚠️ {message}"), daemon=True).start()
        last_alert_time = time.time()

# ==============================
# MOONDREAM (OLLAMA)
# ==============================
def moondream_reason(frame):
    _, buffer = cv2.imencode(".jpg", frame)
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    payload = {
        "model": "moondream",
        "prompt": (
            "You are a cafe safety monitoring system. "
            "Is there crowding, a wet floor, fire, or any unsafe situation? "
            "Answer briefly."
        ),
        "images": [img_b64],
        "stream": False
    }

    try:
        r = requests.post("http://localhost:11434/api/generate", json=payload, timeout=60)
        return r.json().get("response", "").lower()
    except:
        return ""

# ==============================
# DETECTION FUNCTIONS
# ==============================
prev_gray = None

def detect_spill(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([0, 0, 225])
    upper = np.array([180, 20, 255])
    mask = cv2.inRange(hsv, lower, upper)
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.countNonZero(mask) > 9000

def detect_fire(frame):
    global prev_gray

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 🔥 Fire color range (red + orange, allow some yellow)
    lower_fire = np.array([0, 150, 180])
    upper_fire = np.array([30, 255, 255])

    mask = cv2.inRange(hsv, lower_fire, upper_fire)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    fire_pixels = cv2.countNonZero(mask)

    if prev_gray is None:
        prev_gray = gray
        return False

    diff = cv2.absdiff(prev_gray, gray)
    motion = np.mean(diff)
    prev_gray = gray

    # ✅ Balanced condition
    return fire_pixels > 5000 and motion > 2

# ==============================
# CAMERA SETUP
# ==============================
cap = cv2.VideoCapture(0)

scene_text = "Analyzing scene..."
last_vlm_time = 0
danger_history = deque(maxlen=5)

def run_vlm(frame):
    global scene_text
    scene_text = moondream_reason(frame)

# ==============================
# MAIN LOOP
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    danger = "LOW"
    status = "SAFE"
    issues = []

    small = cv2.resize(frame, (640, 480))

    results = yolo(small, conf=0.4, verbose=False)[0]
    people_count = sum(1 for box in results.boxes if int(box.cls[0]) == 0)

    # FIRE (highest priority)
    if detect_fire(small):
        danger = "HIGH"
        status = "FIRE ALERT"
        issues.append("Fire detected")
        trigger_alert("fire", "Fire detected! Immediate action required.", frame)

    # SPILL
    elif detect_spill(small) and ("wet" in scene_text or "spill" in scene_text):
        danger = "MEDIUM"
        status = "CAUTION"
        issues.append("Wet floor detected")
        trigger_alert("spill", "Wet floor detected. Please take action.", frame)

    # CROWD
    elif people_count >= 6:
        danger = "MEDIUM"
        status = "OVERCROWDED"
        issues.append("Crowd density high")
        trigger_alert("crowd", "Cafe overcrowded. Please manage crowd.", frame)

    # VLM refresh
    if time.time() - last_vlm_time > 12:
        last_vlm_time = time.time()
        threading.Thread(target=run_vlm, args=(frame.copy(),), daemon=True).start()

    danger_history.append(danger)
    danger = max(set(danger_history), key=danger_history.count)

    color = (0, 255, 0) if danger == "LOW" else (0, 255, 255) if danger == "MEDIUM" else (0, 0, 255)

    cv2.putText(frame, f"DANGER: {danger}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.putText(frame, f"STATUS: {status}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    cv2.putText(frame, f"People Count: {people_count}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Cafe Monitoring System", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
