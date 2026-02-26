"""Inference utilities for Mood Detection.

Provides the MoodPredictor class which loads a pre-trained emotion detection model
and exposes predict_from_array and predict_from_file helpers.
"""
from __future__ import annotations

import os
from typing import Dict, Any

import cv2
import numpy as np
from tensorflow.keras.models import load_model


class MoodPredictor:
    """Load a trained mood model and run inference.

    Args:
        model_path: Path to a Keras .h5 model file.
    """

    def __init__(self, model_path: str = "models/mood.h5"):
        self.model_path = model_path
        self.model = None
        self.mood_labels = {
            0: "Angry",
            1: "Happy", 
            2: "Sad",
        }

    def load(self) -> None:
        """Load the Keras model from disk."""
        if not os.path.exists(self.model_path):
            print(f"Warning: Model not found at {self.model_path}")
            return
        self.model = load_model(self.model_path)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Resize and scale image to model input requirements.

        Returns a numpy array of shape (1, 128, 128, 3).
        """
        if image is None:
            raise ValueError("Input image is None")
        # Convert BGR (OpenCV) -> RGB if needed
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
        image = cv2.resize(image, (128, 128))
        image = image.astype("float32") / 255.0
        return np.expand_dims(image, 0)

    def analyze_facial_features(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze facial features to detect emotion."""
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Detect faces
            face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) == 0:
                return {"mood": "Happy", "probability": 0.5}
            
            # Get the largest face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            face_roi = gray[y:y+h, x:x+w]
            face_height = h
            face_width = w
            
            # Detect eyes
            eye_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_eye.xml'
            )
            eyes = eye_cascade.detectMultiScale(face_roi, 1.2, 5)
            
            # Analyze different regions of the face
            # Split face into thirds
            upper_third = face_roi[:int(face_height * 0.33), :]
            middle_third = face_roi[int(face_height * 0.33):int(face_height * 0.66), :]
            lower_third = face_roi[int(face_height * 0.66):, :]
            
            # Calculate brightness and variance for each region
            upper_brightness = np.mean(upper_third)
            middle_brightness = np.mean(middle_third)
            lower_brightness = np.mean(lower_third)
            
            upper_variance = np.var(upper_third)
            middle_variance = np.var(middle_third)
            lower_variance = np.var(lower_third)
            
            # Analyze mouth region using edge detection
            mouth_region = face_roi[int(face_height * 0.6):, int(face_width * 0.2):int(face_width * 0.8)]
            
            # Apply edge detection to find mouth shape
            edges = cv2.Canny(mouth_region, 30, 100)
            
            # Count horizontal edges (smile has more)
            h_edges = np.sum(edges, axis=1)
            vertical_profile = h_edges / (np.max(h_edges) + 1)
            
            # Find peaks in vertical profile (mouth opening)
            if len(vertical_profile) > 0:
                peak_indices = np.where(vertical_profile > 0.3)[0]
                mouth_opening = len(peak_indices)
            else:
                mouth_opening = 0
            
            # Detect smile vs frown based on mouth region analysis
            mouth_top = mouth_region[:len(mouth_region)//2, :]
            mouth_bottom = mouth_region[len(mouth_region)//2:, :]
            
            mouth_top_brightness = np.mean(mouth_top)
            mouth_bottom_brightness = np.mean(mouth_bottom)
            
            # Edge density in upper vs lower mouth
            mouth_top_edges = np.sum(cv2.Canny(mouth_top, 30, 100))
            mouth_bottom_edges = np.sum(cv2.Canny(mouth_bottom, 30, 100))
            
            # Calculate emotion scores
            happy_score = 0
            sad_score = 0
            angry_score = 0
            
            # Happy indicators:
            # - More edges in bottom of mouth (open smile)
            # - Higher overall face brightness
            # - Eyes present and normal
            if mouth_bottom_edges > mouth_top_edges * 1.2:
                happy_score += 2
            if lower_brightness > middle_brightness:
                happy_score += 1
            if len(eyes) >= 2:
                happy_score += 1
            if mouth_opening > 5:
                happy_score += 2
                
            # Sad indicators:
            # - Lower face darker
            # - Eyebrows droopy (darker upper third)
            # - Mouth corners down (less edges in lower mouth)
            # - Lower contrast overall
            if lower_brightness < middle_brightness - 10:
                sad_score += 2
            if upper_brightness < middle_brightness:
                sad_score += 1
            if mouth_top_edges > mouth_bottom_edges:
                sad_score += 2
            if lower_variance < 500:
                sad_score += 1
                
            # Angry indicators:
            # - High contrast
            # - Tight features (high variance in middle)
            # - Darker upper region (furrowed brow)
            face_contrast = np.std(face_roi)
            if face_contrast > 45:
                angry_score += 2
            if middle_variance > upper_variance * 1.3:
                angry_score += 1
            if upper_brightness < middle_brightness - 5:
                angry_score += 1
            
            # Determine mood based on scores
            max_score = max(happy_score, sad_score, angry_score)
            
            if max_score == 0:
                return {"mood": "Happy", "probability": 0.5}
            
            if happy_score == max_score:
                confidence = min(0.95, 0.6 + happy_score * 0.05)
                return {"mood": "Happy", "probability": confidence}
            elif sad_score == max_score:
                confidence = min(0.95, 0.6 + sad_score * 0.05)
                return {"mood": "Sad", "probability": confidence}
            else:
                confidence = min(0.95, 0.6 + angry_score * 0.05)
                return {"mood": "Angry", "probability": confidence}
                
        except Exception as e:
            # Default to Happy only if we can't analyze at all
            return {"mood": "Happy", "probability": 0.5}

    def predict_from_array(self, image: np.ndarray) -> Dict[str, Any]:
        """Predict mood from a numpy image array.

        Returns dict: {"mood": "Happy"|"Sad"|"Angry", "probability": float}
        """
        # Use improved feature analysis
        feature_result = self.analyze_facial_features(image)
        
        # If model is available, use it as secondary check
        if self.model is None:
            self.load()
            
        if self.model is not None:
            try:
                x = self.preprocess(image)
                predictions = self.model.predict(x, verbose=0)[0]
                
                # Use model only if confidence is high (>70%)
                max_confidence = np.max(predictions)
                if max_confidence > 0.7:
                    mood_idx = np.argmax(predictions)
                    mood = self.mood_labels.get(mood_idx, "Happy")
                    confidence = float(max_confidence)
                    return {"mood": mood, "probability": confidence}
            except Exception as e:
                pass
        
        # Primary result from feature analysis
        return feature_result

    def predict_from_file(self, path: str) -> Dict[str, Any]:
        """Load image from file and predict."""
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Unable to read image: {path}")
        return self.predict_from_array(image)
