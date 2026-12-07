# 🚗 Driver Drowsiness Detection System

A computer vision-based application that detects driver fatigue in real time and generates an audio alert when signs of drowsiness are identified. The system uses facial landmark detection and Eye Aspect Ratio (EAR) analysis to monitor eye movements and help improve road safety.

## 📌 Project Overview

Driver fatigue is one of the major risks during long-distance driving. This project aims to reduce fatigue-related accidents by continuously monitoring the driver's eyes through a webcam. When prolonged eye closure is detected, the system triggers an alarm to alert the driver.

## ✨ Features

- Real-time face and eye detection.
- Facial landmark detection using dlib.
- Eye Aspect Ratio (EAR) calculation.
- Detection of prolonged eye closure.
- Automatic audio alert when drowsiness is detected.
- Webcam-based monitoring.

## 🛠️ Technologies Used

- Python
- OpenCV
- Dlib
- Imutils
- SciPy

## ⚙️ Working Principle

1. Capture live video using a webcam.
2. Detect the driver's face in each frame.
3. Identify 68 facial landmarks using dlib.
4. Extract six landmark coordinates for each eye.
5. Calculate the Eye Aspect Ratio (EAR).
6. Monitor eye closure over consecutive frames.
7. Trigger an audio alarm when the EAR remains below the threshold.

## 🧠 Eye Aspect Ratio (EAR)

The Eye Aspect Ratio is used to measure whether the eyes are open or closed.

The formula is:

EAR = (||p2-p6|| + ||p3-p5||) / (2 × ||p1-p4||)

When the EAR falls below the threshold of 0.25 for 20 consecutive frames, the system identifies possible drowsiness and generates an alert.

## 📂 Project Structure

```text
Drowsiness-Detection/
│
├── assets/
│   ├── eye1.jpg
│   ├── eye2.png
│   └── eye3.jpg
│
├── models/
│   └── shape_predictor_68_face_landmarks.dat
│
├── Drowsiness_Detection.py
├── dd.py
├── sdd.python.py
├── README.md
└── LICENSE.txt
```

Note: Download the facial landmark model separately and place it inside the `models` folder.

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/Teja06-ps/Drowsiness-Detection.git
cd Drowsiness-Detection
```

Install the required dependencies:

```bash
pip install opencv-python imutils scipy
pip install dlib
```

Download the dlib facial landmark model:

[Download Shape Predictor 68 Face Landmarks](https://github.com/davisking/dlib-models)

Extract the model and place `shape_predictor_68_face_landmarks.dat` inside the `models` directory.

## ▶️ Execution

Run the following command:

```bash
python Drowsiness_Detection.py
```

Make sure your webcam is connected and accessible.

## 🎯 Applications

- Driver fatigue monitoring systems.
- Long-distance vehicle safety.
- Intelligent transportation systems.
- Real-time driver assistance applications.

## 🔮 Future Enhancements

- Integration with vehicle monitoring systems.
- Yawning detection for improved fatigue analysis.
- Mobile-based driver monitoring.
- Advanced deep learning-based fatigue prediction.

## 📚 References

- [PyImageSearch – Drowsiness Detection with OpenCV](https://www.pyimagesearch.com/2017/05/08/drowsiness-detection-opencv/)
- [Dlib – Facial Landmark Detection](http://dlib.net/)

---

Developed using Python, OpenCV and Computer Vision ❤️
