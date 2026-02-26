# 🎯 MOOD DETECTION - Quick Setup Guide

## What This Project Does
This project detects **facial moods** from images using AI:
- 😊 **HAPPY** - Happy/smiling face
- 😢 **SAD** - Sad/unhappy face  
- 😠 **ANGRY** - Angry face

---

## ⚙️ Setup Instructions

### Step 1: Install Python
1. Download Python 3.10+ from https://www.python.org/downloads/
2. During installation, **CHECK** the box: "Add Python to PATH"
3. Click "Install Now"

### Step 2: Install Dependencies
Open Command Prompt in the project folder and run:
```bash
pip install -r requirements.txt
```

This will install:
- TensorFlow (AI framework)
- OpenCV (image processing)
- CustomTkinter (GUI)
- And other required libraries

*This may take 5-15 minutes*

---

## 🚀 How to Use

### Option 1: Test with Images (Recommended)
```bash
python test_mood_detection.py
```
Place any image files (.jpg, .png, .bmp) in the project folder, then run the script.

### Option 2: Launch GUI App
```bash
python -m src.gui.app
```
- Upload images with the button
- Or use camera for real-time detection
- See mood prediction with confidence score

### Option 3: Use Command Line
```bash
python -m src.cli predict path/to/image.jpg
```

### Option 4: Real-Time Camera
```python
from test_mood_detection import MoodDetector
detector = MoodDetector()
detector.detect_from_camera()  # Press 'q' to quit
```

---

## 📁 What Each File Does

| File | Purpose |
|------|---------|
| `test_mood_detection.py` | 🆕 Test script for analyzing images |
| `src/cli.py` | Command-line interface |
| `src/inference.py` | AI prediction engine |
| `src/gui/app.py` | Visual interface |
| `models/mood.h5` | Pre-trained AI model |
| `notebooks/` | Training notebooks |

---

## 🎯 Testing with Your Images

1. Copy image files to the project folder:
   ```
   Mood-Detection/
   ├── happy_face.jpg
   ├── sad_face.jpg
   ├── angry_face.jpg
   └── test_mood_detection.py
   ```

2. Run the test:
   ```bash
   python test_mood_detection.py
   ```

3. Get results like:
   ```
   Found 3 face(s)
   Face 1:
       😊 HAPPY
       Confidence: 95.23%
   ```

---

## 🔧 Troubleshooting

**Python not found?**
- Make sure to check "Add Python to PATH" during installation
- Restart Command Prompt after installation

**Module not found?**
- Run: `pip install -r requirements.txt`

**Camera not working?**
- Check if Windows allows camera access
- Or just use image files instead

**Model file not found?**
- The model should be in `models/mood.h5`
- If missing, download from: https://github.com/3bsalam-1/Mood-Detection

---

## 📸 Supported Image Formats
- JPG / JPEG
- PNG
- BMP
- WebP

---

## ✨ Features
✅ Face detection  
✅ Multi-mood classification (Happy/Sad/Angry)  
✅ Real-time camera support  
✅ Batch image processing  
✅ GUI interface  
✅ 80%+ accuracy  

---

**Next Steps:** Install Python, then run `python test_mood_detection.py` 🚀
