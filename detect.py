print("===== PROGRAM START =====")

import cv2
import time
import serial
import requests
from ultralytics import YOLO

PORT = 'COM5'
BAUD = 9600

SERVER_URL = "http://localhost:5000/add"

print("Connecting Arduino...")

try:
    arduino = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2)
    print("Arduino Connected!")
    arduino_connected = True
except:
    print("Arduino not connected")
    print("Software will continue running without hardware")
    arduino_connected = False


print("Loading YOLO model...")
model = YOLO("best.pt")
print("YOLO Loaded!")

print("Opening camera...")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera error")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

DETECT_DELAY = 3
last_detection_time = 0

print("System Ready. Press Q to exit.")

try:

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, imgsz=640, conf=0.65, verbose=False)

        annotated = results[0].plot()
        cv2.imshow("YOLO Waste Detection", annotated)

        boxes = results[0].boxes

        if boxes is not None and len(boxes) > 0:

            current_time = time.time()

            if current_time - last_detection_time > DETECT_DELAY:

                cls_id = int(boxes.cls[0])
                label = model.names[cls_id].lower()

                print("Detected:", label)

                # ส่งข้อมูลไป Dashboard
                try:

                    requests.post(
                        SERVER_URL,
                        json={"type": label},
                        timeout=1
                    )

                    print("Dashboard updated")

                except:
                    print("Dashboard connection error")

                last_detection_time = current_time

                # ส่งคำสั่งไป Arduino
                if arduino_connected:

                    try:

                        command = label + "\n"
                        arduino.write(command.encode())

                        print("Sent to Arduino:", label)

                        while True:

                            if arduino.in_waiting:

                                response = arduino.readline().decode().strip()

                                if response == "DONE":
                                    print("Arduino finished")
                                    break

                    except:
                        print("Arduino communication error")

                else:
                    print("Arduino skipped (not connected)")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    if arduino_connected:
        arduino.close()

    print("===== PROGRAM END =====")