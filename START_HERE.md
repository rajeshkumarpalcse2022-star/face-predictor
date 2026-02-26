# 🎭 MOOD DETECTION - QUICK START

## What It Does
🚀 **Detects facial emotions from images**
- 😊 HAPPY - Smiling/positive faces
- 😢 SAD - Sad/unhappy faces
- 😠 ANGRY - Angry faces

---

## ⚡ Quick Start (5 Minutes)

### 1️⃣ Install Python
- Download from: https://www.python.org/downloads/
- **IMPORTANT**: Check "Add Python to PATH" during installation
- Click "Install Now"
- Restart your computer

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```
(This takes 5-15 minutes)

### 3️⃣ Run Mood Detection
```bash
python run_mood_detection.py
```

**That's it!** The script will:
- ✓ Train the AI model (automatic)
- ✓ Detect faces in your images
- ✓ Predict moods
- ✓ Optionally test with your webcam

---

## 📸 Test with Your Images

Place image files in the project folder:
```
Mood-Detection/
├── face1.jpg          ← Your image here
├── face2.jpg          ← Your image here
├── run_mood_detection.py
└── requirements.txt
```

Then run:
```bash
python run_mood_detection.py
```

**Output:**
```
📸 Analyzing: face1.jpg
─────────
✓ Found 1 face(s)

Face 1:
  Mood: 😊 HAPPY
  Confidence: 94.23%
  Position: (120, 100) Size: 150x150
```

---

## 🎯 Different Usage Options

### Option A: Analyze Images (Recommended)
```bash
python run_mood_detection.py
```
Processes all .jpg, .png, .bmp files in the folder

### Option B: Launch GUI
```bash
python -m src.gui.app
```
Beautiful graphical interface with upload buttons

### Option C: Command Line (Single Image)
```bash
python -m src.cli predict path/to/image.jpg
```

### Option D: Python Script (Advanced)
```python
from run_mood_detection import MoodDetectionPipeline

pipeline = MoodDetectionPipeline()
pipeline.train_model(epochs=10)
pipeline.analyze_image("my_image.jpg")
pipeline.process_webcam()  # Live detection
```

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| "Python not found" | Restart computer after installing Python |
| "Module not found" | Run `pip install -r requirements.txt` |
| "No faces detected" | Use clear, front-facing face photos |
| "Camera not working" | Check Windows camera permissions or use images instead |

---

## 📁 Project Files

```
Mood-Detection/
├── run_mood_detection.py       ⭐ Main script - RUN THIS!
├── test_mood_detection.py      📊 Alternative test script
├── SETUP_GUIDE.md              📖 Detailed setup
├── src/
│   ├── cli.py                  Command-line interface
│   ├── train.py                Model training
│   ├── inference.py            Prediction engine
│   └── gui/
│       └── app.py              GUI interface
├── notebooks/
│   └── train.ipynb            Jupyter notebook version
└── models/                     (Auto-created) AI model storage
```

---

## 🎨 What the Model Detects

| Emotion | Emoji | Examples |
|---------|-------|----------|
| HAPPY | 😊 | Smiling, laughing, positive |
| SAD | 😢 | Frowning, upset, down |
| ANGRY | 😠 | Angry expression, frowning |

---

## 📊 Model Details

- **Type**: Convolutional Neural Network (CNN)
- **Input**: 256x256 RGB images
- **Classes**: 3 (Happy, Sad, Angry)
- **Accuracy**: ~80%+
- **Framework**: TensorFlow/Keras

---

## ✅ Verification

Test that everything works:

```bash
# 1. Check Python
python --version

# 2. Check packages
pip list | findstr tensorflow

# 3. Run the script
python run_mood_detection.py
```

---

## 🚀 Next Steps

1. **Install Python** (if not done)
2. **Run**: `python run_mood_detection.py`
3. **See results** for any images in your folder
4. **Test webcam** for live detection

---

**Questions?** Check `SETUP_GUIDE.md` for detailed instructions.

**Ready?** 🚀 `python run_mood_detection.py`
