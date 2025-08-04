import cv2
import numpy as np
import mediapipe as mp
from deepface import DeepFace
from typing import Dict, List, Tuple, Optional
import logging
import os
import tempfile

class VideoAnalyzer:
    """
    Analyzes video frames for facial expressions, eye contact, and posture
    to assess speaker confidence.
    """
    
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Initialize MediaPipe Face Mesh for real-time landmarks
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize DeepFace for accurate emotion recognition
        self.deepface_models = {
            'emotion': 'emotion',
            'age': 'age',
            'gender': 'gender',
            'race': 'race'
        }
        
        # Confidence indicators
        self.confidence_indicators = {
            'eye_contact': 0.0,
            'facial_expression': 0.0,
            'head_movement': 0.0,
            'posture': 0.0,
            'smile_intensity': 0.0,
            'emotion_confidence': 0.0
        }
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def _analyze_emotion_deepface(self, frame: np.ndarray) -> Dict[str, float]:
        """Analyze emotion using DeepFace for high accuracy."""
        try:
            # Save frame to temporary file for DeepFace
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
                cv2.imwrite(tmp_file.name, frame)
                temp_path = tmp_file.name
            
            # Analyze emotion using DeepFace
            result = DeepFace.analyze(
                img_path=temp_path,
                actions=['emotion'],
                enforce_detection=False,
                detector_backend='opencv'
            )
            
            # Clean up temporary file
            os.unlink(temp_path)
            
            # Handle different result formats
            if isinstance(result, list):
                if len(result) > 0:
                    result = result[0]
                else:
                    raise ValueError("DeepFace returned empty result list")
            
            # Extract emotion scores
            emotions = result.get('emotion', {})
            
            if not emotions:
                raise ValueError("No emotion data found in DeepFace result")
            
            # Calculate confidence based on dominant emotion
            dominant_emotion = max(emotions.items(), key=lambda x: x[1])
            emotion_confidence = dominant_emotion[1] / 100.0
            
            # Map emotions to confidence indicators
            # Negative emotions should have negative scores
            confidence_mapping = {
                'happy': 0.8,
                'sad': -0.3,
                'angry': -0.4,
                'fear': -0.5,
                'surprise': 0.6,
                'disgust': -0.3,
                'neutral': 0.5
            }
            
            emotion_score = confidence_mapping.get(dominant_emotion[0], 0.5)
            
            return {
                'emotion_confidence': emotion_confidence,
                'dominant_emotion': dominant_emotion[0],
                'emotion_score': emotion_score,
                'all_emotions': emotions
            }
            
        except Exception as e:
            self.logger.warning(f"DeepFace emotion analysis failed: {e}")
            return {
                'emotion_confidence': 0.0,
                'dominant_emotion': 'neutral',
                'emotion_score': 0.5,
                'all_emotions': {}
            }
    
    def analyze_frame(self, frame: np.ndarray) -> Dict[str, float]:
        """
        Analyze a single video frame for confidence indicators.
        
        Args:
            frame: Input video frame (BGR format)
            
        Returns:
            Dictionary containing confidence scores for various indicators
        """
        if frame is None:
            return self.confidence_indicators.copy()
        
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Analyze emotion using DeepFace (high accuracy)
        try:
            emotion_analysis = self._analyze_emotion_deepface(frame)
        except Exception as e:
            print(f"Error in emotion analysis: {e}")
            emotion_analysis = {
                'emotion_confidence': 0.0,
                'dominant_emotion': 'neutral',
                'emotion_score': 0.5,
                'all_emotions': {}
            }
        
        # Analyze facial landmarks for additional features
        try:
            facial_features = self._analyze_facial_landmarks(rgb_frame)
        except Exception as e:
            print(f"Error in facial landmarks analysis: {e}")
            facial_features = {'expression_confidence': 0.0}
        
        # Analyze eye contact
        try:
            eye_contact_score = self._analyze_eye_contact(rgb_frame)
        except Exception as e:
            print(f"Error in eye contact analysis: {e}")
            eye_contact_score = 0.5
        
        # Analyze head movement
        try:
            head_movement_score = self._analyze_head_movement(rgb_frame)
        except Exception as e:
            print(f"Error in head movement analysis: {e}")
            head_movement_score = 0.5
        
        # Analyze posture (simplified)
        try:
            posture_score = self._analyze_posture(frame)
        except Exception as e:
            print(f"Error in posture analysis: {e}")
            posture_score = 0.5
        
        # Analyze smile intensity
        try:
            smile_score = self._analyze_smile_intensity(rgb_frame)
        except Exception as e:
            print(f"Error in smile intensity analysis: {e}")
            smile_score = 0.5
        
        # Update confidence indicators
        self.confidence_indicators.update({
            'eye_contact': eye_contact_score,
            'facial_expression': emotion_analysis['emotion_score'],
            'head_movement': head_movement_score,
            'posture': posture_score,
            'smile_intensity': smile_score,
            'emotion_confidence': emotion_analysis['emotion_confidence']
        })
        
        return self.confidence_indicators.copy()
    
    def _analyze_facial_landmarks(self, rgb_frame: np.ndarray) -> Dict[str, float]:
        """Analyze facial landmarks using MediaPipe."""
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks or len(results.multi_face_landmarks) == 0:
            return {'expression_confidence': 0.0}
        
        landmarks = results.multi_face_landmarks[0]
        
        # Extract key facial features
        features = {
            'mouth_open': self._calculate_mouth_openness(landmarks),
            'eye_open': self._calculate_eye_openness(landmarks),
            'brow_position': self._calculate_brow_position(landmarks),
            'cheek_contour': self._calculate_cheek_contour(landmarks)
        }
        
        # Calculate overall expression confidence
        expression_confidence = np.mean(list(features.values()))
        
        return {
            'expression_confidence': expression_confidence,
            'features': features
        }
    
    def _analyze_eye_contact(self, rgb_frame: np.ndarray) -> float:
        """Analyze eye contact with camera."""
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks or len(results.multi_face_landmarks) == 0:
            return 0.0
        
        landmarks = results.multi_face_landmarks[0]
        
        # Simplified eye contact analysis - just check if face is detected and centered
        try:
            # Get face center (nose tip)
            if len(landmarks.landmark) > 1:
                nose_tip = landmarks.landmark[1]
                
                # Calculate face position relative to frame center
                frame_center_x = rgb_frame.shape[1] / 2
                face_center_x = nose_tip.x * rgb_frame.shape[1]
                
                # Eye contact score based on face centering
                position_diff = abs(face_center_x - frame_center_x) / frame_center_x
                eye_contact_score = 1.0 - position_diff
                
                return max(0.0, min(1.0, eye_contact_score))
            else:
                return 0.5
        except Exception as e:
            print(f"Error in eye contact calculation: {e}")
            return 0.5
    
    def _analyze_head_movement(self, rgb_frame: np.ndarray) -> float:
        """Analyze head movement and stability."""
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks or len(results.multi_face_landmarks) == 0:
            return 0.0
        
        landmarks = results.multi_face_landmarks[0]
        
        # Get head pose landmarks
        nose_tip = landmarks.landmark[1]
        left_ear = landmarks.landmark[234]
        right_ear = landmarks.landmark[454]
        
        # Calculate head tilt and rotation
        head_tilt = abs(left_ear.y - right_ear.y)
        head_rotation = abs(left_ear.x - right_ear.x)
        
        # Stability score (less movement = higher confidence)
        stability_score = 1.0 - (head_tilt + head_rotation) / 2.0
        
        return max(0.0, stability_score)
    
    def _analyze_posture(self, frame: np.ndarray) -> float:
        """Analyze posture using body detection."""
        # Simplified posture analysis using MediaPipe face detection
        # In a full implementation, you would use pose estimation models
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return 0.0
        
        # Get face landmarks
        landmarks = results.multi_face_landmarks[0]
        
        # Calculate face position relative to frame center
        frame_center_y = frame.shape[0] / 2
        face_center_y = landmarks.landmark[1].y * frame.shape[0]  # Nose tip
        
        # Posture score based on face position
        position_diff = abs(face_center_y - frame_center_y) / frame_center_y
        posture_score = 1.0 - position_diff
        
        return max(0.0, posture_score)
    
    def _analyze_smile_intensity(self, rgb_frame: np.ndarray) -> float:
        """Analyze smile intensity using facial landmarks."""
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks or len(results.multi_face_landmarks) == 0:
            return 0.0
        
        landmarks = results.multi_face_landmarks[0]
        
        # Get mouth corner landmarks
        left_mouth_corner = landmarks.landmark[61]
        right_mouth_corner = landmarks.landmark[291]
        
        # Get upper lip landmarks
        upper_lip_center = landmarks.landmark[13]
        
        # Calculate smile intensity
        mouth_width = abs(left_mouth_corner.x - right_mouth_corner.x)
        smile_intensity = min(1.0, mouth_width * 2.0)  # Normalize
        
        return smile_intensity
    
    def _calculate_mouth_openness(self, landmarks) -> float:
        """Calculate mouth openness."""
        # Upper and lower lip landmarks
        upper_lip = landmarks.landmark[13]
        lower_lip = landmarks.landmark[14]
        
        mouth_openness = abs(upper_lip.y - lower_lip.y)
        return min(1.0, mouth_openness * 5.0)  # Normalize
    
    def _calculate_eye_openness(self, landmarks) -> float:
        """Calculate eye openness."""
        # Left eye landmarks
        left_eye_top = landmarks.landmark[159]
        left_eye_bottom = landmarks.landmark[145]
        
        eye_openness = abs(left_eye_top.y - left_eye_bottom.y)
        return min(1.0, eye_openness * 3.0)  # Normalize
    
    def _calculate_brow_position(self, landmarks) -> float:
        """Calculate eyebrow position."""
        # Eyebrow landmarks
        left_brow = landmarks.landmark[70]
        right_brow = landmarks.landmark[300]
        
        brow_height = (left_brow.y + right_brow.y) / 2
        return min(1.0, brow_height * 2.0)  # Normalize
    
    def _calculate_cheek_contour(self, landmarks) -> float:
        """Calculate cheek contour."""
        # Cheek landmarks
        left_cheek = landmarks.landmark[123]
        right_cheek = landmarks.landmark[352]
        
        cheek_contour = (left_cheek.y + right_cheek.y) / 2
        return min(1.0, cheek_contour * 1.5)  # Normalize
    
    def _eye_aspect_ratio(self, eye_landmarks) -> float:
        """Calculate eye aspect ratio."""
        # Vertical distances
        A = np.linalg.norm(np.array([eye_landmarks[1].x - eye_landmarks[5].x,
                                    eye_landmarks[1].y - eye_landmarks[5].y]))
        B = np.linalg.norm(np.array([eye_landmarks[2].x - eye_landmarks[4].x,
                                    eye_landmarks[2].y - eye_landmarks[4].y]))
        
        # Horizontal distance
        C = np.linalg.norm(np.array([eye_landmarks[0].x - eye_landmarks[3].x,
                                    eye_landmarks[0].y - eye_landmarks[3].y]))
        
        # Eye aspect ratio
        ear = (A + B) / (2.0 * C)
        return ear
    
    def get_overall_confidence(self) -> float:
        """Calculate overall confidence score from all indicators."""
        weights = {
            'eye_contact': 0.25,
            'facial_expression': 0.3,  # Increased weight for emotion
            'head_movement': 0.15,
            'posture': 0.15,
            'smile_intensity': 0.1,
            'emotion_confidence': 0.05  # Additional emotion confidence
        }
        
        overall_score = sum(
            self.confidence_indicators[indicator] * weight
            for indicator, weight in weights.items()
        )
        
        # Clamp to 0-1 range, but allow negative emotions to reduce confidence
        return max(0.0, min(1.0, overall_score)) 