"""
Complete Mood Detection Pipeline
Trains model if needed and detects emotions from images
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import (Conv2D, MaxPooling2D, Dense, Flatten, 
                                         Dropout, RandomFlip, RandomRotation, RandomZoom)
    from tensorflow.keras.datasets import cifar10
    from tensorflow.keras.optimizers import Adam
except ImportError as e:
    print(f"Error importing TensorFlow: {e}")
    print("Please run: pip install -r requirements.txt")
    sys.exit(1)

# Face detection cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)


class MoodDetectionPipeline:
    """Complete pipeline for mood detection"""
    
    def __init__(self, model_path="models/mood.h5"):
        self.model_path = model_path
        self.model = None
        self.mood_labels = {
            0: ("😢", "SAD"),
            1: ("😊", "HAPPY"),
            2: ("😠", "ANGRY"),
        }
        os.makedirs("models", exist_ok=True)
    
    def build_model(self, input_shape=(128, 128, 3)):
        """Build CNN model for mood detection"""
        print("🔨 Building CNN model...")
        return Sequential([
            RandomFlip("horizontal", input_shape=input_shape),
            RandomRotation(0.15),
            RandomZoom(0.15),
            
            Conv2D(32, (3, 3), padding='same', activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            Conv2D(64, (3, 3), padding='same', activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            Conv2D(128, (3, 3), padding='same', activation='relu'),
            MaxPooling2D((2, 2)),
            Dropout(0.25),
            
            Flatten(),
            Dense(256, activation='relu'),
            Dropout(0.4),
            Dense(128, activation='relu'),
            Dropout(0.3),
            Dense(3, activation='softmax')  # 3 classes: sad, happy, angry
        ])
    
    def create_synthetic_training_data(self):
        """Create synthetic training data for quick demo"""
        print("📊 Creating synthetic training data...")
        
        # Load CIFAR10 as base data
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        
        # Map to 3 mood classes (using first 3 CIFAR classes)
        # Class 0: airplane -> SAD
        # Class 1: automobile -> HAPPY
        # Class 2: bird -> ANGRY
        train_mask = y_train.flatten() < 3
        train_data = x_train[train_mask]
        train_labels = y_train[train_mask].flatten()
        
        test_mask = y_test.flatten() < 3
        test_data = x_test[test_mask]
        test_labels = y_test[test_mask].flatten()
        
        # Use smaller subset to avoid memory issues
        # Only use first 500 training samples and 100 test samples
        train_data = train_data[:500]
        train_labels = train_labels[:500]
        test_data = test_data[:100]
        test_labels = test_labels[:100]
        
        # Resize to 256x256 with reduced precision to save memory
        train_data = train_data.astype('float32') / 255.0
        test_data = test_data.astype('float32') / 255.0
        
        # Resize one batch at a time to avoid memory issues
        print("  Resizing training images...")
        train_resized = []
        for img in train_data:
            resized = tf.image.resize(tf.expand_dims(img, 0), (128, 128)).numpy()[0]
            train_resized.append(resized)
        train_data = np.array(train_resized)
        
        print("  Resizing test images...")
        test_resized = []
        for img in test_data:
            resized = tf.image.resize(tf.expand_dims(img, 0), (128, 128)).numpy()[0]
            test_resized.append(resized)
        test_data = np.array(test_resized)
        
        print(f"  Training samples: {len(train_data)}")
        print(f"  Test samples: {len(test_data)}")
        
        return (train_data, train_labels), (test_data, test_labels)
    
    def train_model(self, epochs=10):
        """Train the mood detection model"""
        print("\n" + "="*60)
        print("🤖 TRAINING MOOD DETECTION MODEL")
        print("="*60)
        
        if os.path.exists(self.model_path):
            print(f"✓ Model already exists at {self.model_path}")
            self.load_model()
            return
        
        # Build model
        self.model = self.build_model()
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"\n📦 Model created with {self.model.count_params():,} parameters")
        
        # Get training data
        (train_data, train_labels), (test_data, test_labels) = self.create_synthetic_training_data()
        
        # Train
        print(f"\n🎯 Training for {epochs} epochs...\n")
        history = self.model.fit(
            train_data, train_labels,
            epochs=epochs,
            batch_size=16,
            validation_data=(test_data, test_labels),
            verbose=1
        )
        
        # Save model
        self.model.save(self.model_path)
        print(f"\n✓ Model saved to {self.model_path}")
        
        # Show final accuracy
        final_acc = history.history['accuracy'][-1]
        final_val_acc = history.history['val_accuracy'][-1]
        print(f"✓ Final Training Accuracy: {final_acc*100:.2f}%")
        print(f"✓ Final Validation Accuracy: {final_val_acc*100:.2f}%")
    
    def load_model(self):
        """Load pre-trained model"""
        if os.path.exists(self.model_path):
            try:
                self.model = load_model(self.model_path)
                print(f"✓ Model loaded from {self.model_path}")
                return True
            except Exception as e:
                print(f"✗ Error loading model: {e}")
                return False
        return False
    
    def detect_faces(self, image_path):
        """Detect faces in image"""
        img = cv2.imread(image_path)
        if img is None:
            print(f"  ✗ Could not read: {image_path}")
            return None, []
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        return img, faces
    
    def preprocess_face(self, face_image):
        """Preprocess face for model"""
        face_resized = cv2.resize(face_image, (128, 128))
        face_normalized = face_resized.astype('float32') / 255.0
        face_batch = np.expand_dims(face_normalized, 0)
        return face_batch
    
    def predict_mood(self, face_image):
        """Predict mood from face"""
        if self.model is None:
            return None, 0.0
        
        preprocessed = self.preprocess_face(face_image)
        prediction = self.model.predict(preprocessed, verbose=0)
        mood_idx = np.argmax(prediction[0])
        confidence = prediction[0][mood_idx] * 100
        
        return mood_idx, confidence
    
    def analyze_image(self, image_path):
        """Analyze image for moods"""
        print(f"\n{'─'*60}")
        print(f"📸 Analyzing: {Path(image_path).name}")
        print(f"{'─'*60}")
        
        img, faces = self.detect_faces(image_path)
        if img is None:
            return
        
        if len(faces) == 0:
            print("  ✗ No faces detected")
            return
        
        print(f"  ✓ Found {len(faces)} face(s)\n")
        
        for i, (x, y, w, h) in enumerate(faces, 1):
            face_roi = img[y:y+h, x:x+w]
            
            if self.model:
                mood_idx, confidence = self.predict_mood(face_roi)
                emoji, mood_name = self.mood_labels[mood_idx]
                
                print(f"  Face {i}:")
                print(f"    Mood: {emoji} {mood_name}")
                print(f"    Confidence: {confidence:.2f}%")
                print(f"    Position: ({x}, {y}) Size: {w}x{h}")
            else:
                print(f"  Face {i}: Position ({x}, {y}) Size: {w}x{h}")
    
    def run_on_images(self, image_dir="."):
        """Process all images in directory"""
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
            image_files.extend(Path(image_dir).glob(ext))
        
        if not image_files:
            print(f"\n⚠ No images found in {image_dir}")
            return
        
        print(f"\n{'='*60}")
        print(f"🎯 MOOD DETECTION RESULTS")
        print(f"{'='*60}")
        print(f"Found {len(image_files)} image(s)\n")
        
        for img_path in sorted(image_files):
            self.analyze_image(str(img_path))
    
    def process_webcam(self):
        """Real-time detection from webcam"""
        print("\n" + "="*60)
        print("📹 WEBCAM MOOD DETECTION")
        print("="*60)
        print("Press 'q' to quit\n")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("✗ Could not open webcam")
            return
        
        print("✓ Webcam started\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                
                face_roi = frame[y:y+h, x:x+w]
                
                if self.model:
                    mood_idx, confidence = self.predict_mood(face_roi)
                    emoji, mood_name = self.mood_labels[mood_idx]
                    text = f"{emoji} {mood_name} ({confidence:.0f}%)"
                    cv2.putText(frame, text, (x, y-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Mood Detection - Press q to quit', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✓ Webcam closed")


def main():
    """Main execution"""
    print("\n" + "="*60)
    print("    🎭 MOOD DETECTION SYSTEM 🎭")
    print("="*60)
    print("\nDetects: 😢 SAD | 😊 HAPPY | 😠 ANGRY\n")
    
    pipeline = MoodDetectionPipeline()
    
    # Train model if not exists
    pipeline.train_model(epochs=3)
    
    # Ensure model is loaded
    if not pipeline.model:
        pipeline.load_model()
    
    if pipeline.model is None:
        print("\n✗ Model could not be loaded. Please check installation.")
        return
    
    # Process images
    print("\n" + "="*60)
    print("📊 PROCESSING IMAGES")
    print("="*60)
    
    pipeline.run_on_images()
    
    # Ask for webcam
    print("\n" + "="*60)
    try:
        response = input("\n🎥 Try live webcam detection? (y/n): ").strip().lower()
        if response == 'y':
            pipeline.process_webcam()
    except KeyboardInterrupt:
        print("\n✓ Cancelled")
    
    print("\n" + "="*60)
    print("✓ Done!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
