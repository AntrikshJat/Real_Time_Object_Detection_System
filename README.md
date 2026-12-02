#  Object Detection using Python, OpenCV & YOLO

A computer vision project that detects objects in images or video using **YOLO (You Only Look Once)** and **OpenCV**. The project identifies objects, draws bounding boxes around them, and displays their class labels and confidence scores.

##  Project Overview

Object detection is a computer vision technique used to identify and locate objects within an image or video frame.

This project uses a pretrained YOLO model to detect multiple objects in real time or from visual input and displays the detection results using OpenCV.

## Features

- 🔍 Detect multiple objects in a frame
- 📦 Draw bounding boxes around detected objects
- 🏷️ Display object labels
- 📊 Show detection confidence scores
- 🎥 Process video or visual input
- ⚡ Fast detection using YOLO
- 🖥️ Visualize results using OpenCV

## 🛠️ Technologies Used

- **Python**
- **OpenCV**
- **YOLO**
- **Computer Vision**
- **NumPy**

##  Project Structure

```text
Object_Detection/
│
├── main.py
├── requirements.txt
├── README.md
└── other project files
```

##  Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/Mayank200301/Object_Detection.git
```

### 2. Navigate to the project folder

```bash
cd Object_Detection
```

### 3. Create a virtual environment (optional)

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

##  How to Run

Run the Python application:

```bash
python main.py
```

Follow the program's instructions to start object detection.

## Supported Object Detection

Depending on the pretrained YOLO model, the system can detect objects such as:

- Person
- Car
- Bicycle
- Motorcycle
- Bus
- Dog
- Cat
- Bottle
- Chair
- Mobile phone

## How it work

1. Input image or video is provided to the program.
2. OpenCV processes the input.
3. YOLO analyzes the frame and detects objects.
4. The model generates bounding boxes and confidence scores.
5. OpenCV displays the detection results.

## 📸 Project Preview

_Add screenshots of your object detection results here._

## 📚 Applications

- Smart surveillance systems
- Traffic monitoring
- Autonomous vehicles
- Crowd detection
- Retail analytics
- Robotics
- Security systems

## Future Improvements

- Real-time webcam detection
- Object tracking with unique IDs
- Custom-trained YOLO models
- Detection accuracy improvements
- Object counting system
- Web-based interface



GitHub: [Mayank200301](https://github.com/Mayank200301)

---

⭐ If you find this project interesting, feel free to explore the repository!
