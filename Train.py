from ultralytics import YOLO

# Load model
model = YOLO(r"D:\PROJECT\Real time object detection\Models\yolo26m.pt")

# Train model
model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    device=0
)