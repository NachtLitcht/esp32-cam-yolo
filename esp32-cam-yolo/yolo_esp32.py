import cv2
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
stream_url = "http://10.192.179.132:81/stream"
cap = cv2.VideoCapture(stream_url)

if not cap.isOpened():
    print("Error: Could not open stream. Check IP and close browser tab.")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    results = model(frame, conf=0.4, verbose=False)
    annotated_frame = results[0].plot()
    cv2.imshow("ESP32-CAM YOLO", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()