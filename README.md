# 🎯 AI Vision Tracker Pro

> Real-Time Object Detection and Multi-Object Tracking using YOLO, BoT-SORT, OpenCV and Streamlit.

## 📌 Overview

AI Vision Tracker Pro is a computer vision application developed for **CodeAlpha Internship – Task 4**.

The system detects objects from images, videos and live webcam input using a pretrained YOLO model and provides real-time multi-object tracking with unique tracking IDs.

The project combines object detection, object tracking and an interactive Streamlit dashboard into a single application.

---

## ✨ Features

- 🎯 Real-time object detection
- 🆔 Multi-object tracking with unique IDs
- 📷 Image detection
- 🎬 Video object tracking
- 📹 Live webcam detection
- 🤖 YOLO pretrained model
- 🔄 BoT-SORT tracking algorithm
- 🖥️ Interactive Streamlit dashboard
- 📊 Object count and tracking statistics
- 🎯 Confidence scores
- ⚡ CPU-optimized inference
- 📈 Real-time FPS monitoring

---

## 🧠 How It Works

```text
Camera / Image / Video
          ↓
     OpenCV Input
          ↓
      YOLO Model
          ↓
   Object Detection
          ↓
     BoT-SORT
          ↓
   Object Tracking
          ↓
 Bounding Boxes + IDs
          ↓
 Streamlit Dashboard