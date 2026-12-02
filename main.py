from ultralytics import YOLO
import cv2
import torch
import threading
import time
from playsound import playsound


# LOAD MODEL

model = YOLO(r"D:\PROJECT\Real time object detection\Models\yolo26m.pt")


# DEVICE SETUP

device = "cuda" if torch.cuda.is_available() else "cpu"

model.to(device)

print(f"Using Device: {device}")

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# CAMERA SETUP

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

cap.set(cv2.CAP_PROP_FPS, 30)

# Reduce webcam latency
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


# WINDOW SETUP

window_name = "AI SMART SURVEILLANCE SYSTEM"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

cv2.resizeWindow(window_name, 1400, 800)


# GLOBAL VARIABLES

frame = None
annotated_frame = None

running = True

alarm_playing = False

fps = 0
prev_time = time.time()


# RESTRICTED OBJECTS

restricted_objects = ["person"]

# restricted_objects = ["person", "car"]
# restricted_objects = ["dog"]


# RESTRICTED AREA VARIABLES

drawing = False
zone_defined = False

ix, iy = -1, -1
fx, fy = -1, -1


# MOUSE FUNCTION

def draw_rectangle(event, x, y, flags, param):

    global ix, iy, fx, fy
    global drawing
    global zone_defined

    # Mouse button pressed
    if event == cv2.EVENT_LBUTTONDOWN:

        drawing = True
        zone_defined = False

        ix, iy = x, y

    # Mouse moving
    elif event == cv2.EVENT_MOUSEMOVE:

        if drawing:
            fx, fy = x, y

    # Mouse released
    elif event == cv2.EVENT_LBUTTONUP:

        drawing = False

        fx, fy = x, y

        zone_defined = True

# Attach mouse callback
cv2.setMouseCallback(window_name, draw_rectangle)


# CAMERA THREAD

def capture_frames():

    global frame
    global running

    while running:

        ret, img = cap.read()

        if ret:
            frame = img


# ALARM FUNCTION

def play_alarm():

    global alarm_playing

    try:

        if not alarm_playing:

            alarm_playing = True

            playsound("alarm.mp3")

    except:
        pass

    finally:
        alarm_playing = False


# DETECTION THREAD

def detect_objects():

    global frame
    global annotated_frame
    global running
    global fps
    global prev_time
    global alarm_playing

    while running:

        if frame is None:
            continue

        img = frame.copy()

        
        # YOLO TRACKING
        
        results = model.track(
            source=img,
            tracker="bytetrack.yaml",
            persist=True,
            imgsz=416,
            conf=0.5,
            device=device,
            verbose=False
        )

        
        # DRAW DETECTIONS
        
        annotated = results[0].plot()

        
        # DRAW RESTRICTED AREA
        
        if drawing or zone_defined:

            cv2.rectangle(
                annotated,
                (ix, iy),
                (fx, fy),
                (0, 0, 255),
                3
            )

            cv2.putText(
                annotated,
                "RESTRICTED AREA",
                (ix, iy - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        
        # INTRUSION DETECTION
        
        if zone_defined and results[0].boxes is not None:

            boxes = results[0].boxes.xyxy.cpu().numpy()

            classes = results[0].boxes.cls.cpu().numpy()

            total_objects = len(boxes)

            
            # OBJECT COUNT
            
            cv2.putText(
                annotated,
                f"Objects: {total_objects}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            
            # LOOP THROUGH OBJECTS
            
            for box, cls_id in zip(boxes, classes):

                x1, y1, x2, y2 = map(int, box)

                # Object center
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                # Get object name
                object_name = model.names[int(cls_id)]

                # Draw center point
                cv2.circle(
                    annotated,
                    (center_x, center_y),
                    5,
                    (255, 0, 0),
                    -1
                )

                
                # CHECK ONLY RESTRICTED OBJECTS
                
                if object_name in restricted_objects:

                    # Check if object enters zone
                    if (
                        min(ix, fx) < center_x < max(ix, fx)
                        and
                        min(iy, fy) < center_y < max(iy, fy)
                    ):

                        # ALERT BANNER
                        cv2.rectangle(
                            annotated,
                            (0, 0),
                            (640, 100),
                            (0, 0, 255),
                            -1
                        )

                        cv2.putText(
                            annotated,
                            f"⚠ ALERT: {object_name.upper()} DETECTED!",
                            (30, 60),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (255, 255, 255),
                            3
                        )

                        # PLAY ALARM
                        if not alarm_playing:

                            threading.Thread(
                                target=play_alarm,
                                daemon=True
                            ).start()

        
        # FPS
        
        current_time = time.time()

        fps = 1 / (current_time - prev_time)

        prev_time = current_time

        
        # SOFTWARE TITLE
        
        cv2.putText(
            annotated,
            "AI SMART SURVEILLANCE SYSTEM",
            (650, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )

        
        # MONITORING OBJECTS
        
        cv2.putText(
            annotated,
            f"Monitoring: {', '.join(restricted_objects)}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        annotated_frame = annotated


# START THREADS

capture_thread = threading.Thread(target=capture_frames)

detection_thread = threading.Thread(target=detect_objects)

capture_thread.start()
detection_thread.start()


# DISPLAY LOOP

while True:

    if annotated_frame is not None:

        cv2.imshow(window_name, annotated_frame)

    key = cv2.waitKey(1) & 0xFF

    # Quit
    if key == ord('q'):

        running = False
        break

    # Clear restricted area
    if key == ord('c'):

        zone_defined = False

# CLEANUP

running = False

capture_thread.join()
detection_thread.join()

cap.release()
cv2.destroyAllWindows()