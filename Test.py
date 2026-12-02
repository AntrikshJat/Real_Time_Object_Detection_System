from ultralytics import YOLO
import cv2

# Load trained model
model = YOLO(r"D:\PROJECT\Real time object detection\yolo26n.pt")

# Webcam
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Detection
    results = model(frame)

    # Draw detections
    annotated_frame = results[0].plot()

    # Show
    cv2.imshow("Custom Object Detection", annotated_frame)

    # Quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()