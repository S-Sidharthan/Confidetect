import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import os

class ConfidenceAssessor:
    """
    Combines audio and video analysis to assess overall speaker confidence.
    """
    
    def __init__(self):
        self.video_weights = {
            'eye_contact': 0.3,
            'facial_expression': 0.25,
            'head_movement': 0.2,
            'posture': 0.15,
            'smile_intensity': 0.1
        }
        
        self.audio_weights = {
            'speech_rate': 0.2,
            'pitch_stability': 0.25,
            'volume_consistency': 0.2,
            'prosody': 0.15,
            'clarity': 0.15,
            'energy': 0.05
        }
        
        self.modality_weights = {
            'video': 0.6,
            'audio': 0.4
        }
        
        # Setup logging first
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Initialize machine learning model for confidence prediction
        self.confidence_model = None
        self.scaler = StandardScaler()
        self.model_path = "models/confidence_model.pkl"
        self.scaler_path = "models/confidence_scaler.pkl"
        
        # Load pre-trained model if available
        self._load_model()
        
        # Confidence history for temporal analysis
        self.confidence_history = []
        self.max_history_length = 100
    
    def _load_model(self):
        """Load pre-trained confidence prediction model."""
        try:
            if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
                self.confidence_model = joblib.load(self.model_path)
                self.scaler = joblib.load(self.scaler_path)
                self.logger.info("Loaded pre-trained confidence model")
            else:
                self.logger.info("No pre-trained model found, using rule-based approach")
        except Exception as e:
            self.logger.warning(f"Could not load confidence model: {e}")
    
    def assess_confidence(self, video_indicators: Dict[str, float], 
                         audio_indicators: Dict[str, float]) -> Dict[str, float]:
        """
        Assess overall confidence using both video and audio indicators.
        
        Args:
            video_indicators: Dictionary of video confidence indicators
            audio_indicators: Dictionary of audio confidence indicators
            
        Returns:
            Dictionary containing overall confidence assessment
        """
        # Calculate modality-specific confidence scores
        video_confidence = self._calculate_video_confidence(video_indicators)
        audio_confidence = self._calculate_audio_confidence(audio_indicators)
        
        # Combine modalities
        overall_confidence = self._combine_modalities(video_confidence, audio_confidence)
        
        # Add temporal analysis
        temporal_confidence = self._analyze_temporal_patterns(overall_confidence)
        
        # Prepare comprehensive assessment
        assessment = {
            'overall_confidence': overall_confidence,
            'video_confidence': video_confidence,
            'audio_confidence': audio_confidence,
            'temporal_confidence': temporal_confidence,
            'confidence_level': self._get_confidence_level(overall_confidence),
            'recommendations': self._generate_recommendations(video_indicators, audio_indicators)
        }
        
        # Update history
        self._update_confidence_history(overall_confidence)
        
        return assessment
    
    def _calculate_video_confidence(self, video_indicators: Dict[str, float]) -> float:
        """Calculate video-based confidence score."""
        if not video_indicators:
            return 0.5
        
        weighted_score = sum(
            video_indicators.get(indicator, 0.0) * weight
            for indicator, weight in self.video_weights.items()
        )
        
        return min(1.0, max(0.0, weighted_score))
    
    def _calculate_audio_confidence(self, audio_indicators: Dict[str, float]) -> float:
        """Calculate audio-based confidence score."""
        if not audio_indicators:
            return 0.5
        
        weighted_score = sum(
            audio_indicators.get(indicator, 0.0) * weight
            for indicator, weight in self.audio_weights.items()
        )
        
        return min(1.0, max(0.0, weighted_score))
    
    def _combine_modalities(self, video_confidence: float, audio_confidence: float) -> float:
        """Combine video and audio confidence scores."""
        if self.confidence_model is not None:
            # Use machine learning model for combination
            features = np.array([[
                video_confidence, audio_confidence,
                video_confidence * audio_confidence,  # Interaction term
                abs(video_confidence - audio_confidence)  # Disagreement
            ]])
            
            features_scaled = self.scaler.transform(features)
            combined_confidence = self.confidence_model.predict(features_scaled)[0]
            
            return min(1.0, max(0.0, combined_confidence))
        else:
            # Use weighted average
            combined_confidence = (
                video_confidence * self.modality_weights['video'] +
                audio_confidence * self.modality_weights['audio']
            )
            
            return min(1.0, max(0.0, combined_confidence))
    
    def _analyze_temporal_patterns(self, current_confidence: float) -> float:
        """Analyze confidence patterns over time."""
        if len(self.confidence_history) < 3:
            return current_confidence
        
        recent_confidences = self.confidence_history[-10:]  # Last 10 measurements
        
        # Calculate temporal features
        confidence_trend = np.polyfit(range(len(recent_confidences)), recent_confidences, 1)[0]
        confidence_stability = 1.0 - np.std(recent_confidences)
        confidence_improvement = current_confidence - np.mean(recent_confidences)
        
        # Combine temporal features
        temporal_score = (
            current_confidence * 0.5 +
            max(0.0, confidence_trend) * 0.2 +
            confidence_stability * 0.2 +
            max(0.0, confidence_improvement) * 0.1
        )
        
        return min(1.0, max(0.0, temporal_score))
    
    def _get_confidence_level(self, confidence_score: float) -> str:
        """Convert confidence score to descriptive level."""
        if confidence_score >= 0.8:
            return "Very High"
        elif confidence_score >= 0.6:
            return "High"
        elif confidence_score >= 0.4:
            return "Moderate"
        elif confidence_score >= 0.2:
            return "Low"
        else:
            return "Very Low"
    
    def _generate_recommendations(self, video_indicators: Dict[str, float], 
                                 audio_indicators: Dict[str, float]) -> List[str]:
        """Generate improvement recommendations based on analysis."""
        recommendations = []
        
        # Video-based recommendations
        if video_indicators.get('eye_contact', 0.0) < 0.6:
            recommendations.append("Maintain better eye contact with the camera")
        
        if video_indicators.get('facial_expression', 0.0) < 0.5:
            recommendations.append("Express more confidence through facial expressions")
        
        if video_indicators.get('head_movement', 0.0) < 0.4:
            recommendations.append("Reduce excessive head movements for more stability")
        
        if video_indicators.get('posture', 0.0) < 0.5:
            recommendations.append("Maintain better posture - sit up straight")
        
        # Audio-based recommendations
        if audio_indicators.get('speech_rate', 0.0) < 0.5:
            recommendations.append("Adjust speech rate - speak more clearly and at a moderate pace")
        
        if audio_indicators.get('pitch_stability', 0.0) < 0.6:
            recommendations.append("Maintain more consistent pitch throughout speech")
        
        if audio_indicators.get('volume_consistency', 0.0) < 0.5:
            recommendations.append("Keep volume consistent - avoid speaking too softly or loudly")
        
        if audio_indicators.get('clarity', 0.0) < 0.6:
            recommendations.append("Improve articulation and speech clarity")
        
        if audio_indicators.get('energy', 0.0) < 0.4:
            recommendations.append("Show more enthusiasm and energy in your voice")
        
        # General recommendations
        if not recommendations:
            recommendations.append("Great job! Maintain your current speaking style")
        
        return recommendations
    
    def _update_confidence_history(self, confidence_score: float):
        """Update confidence history for temporal analysis."""
        self.confidence_history.append(confidence_score)
        
        # Keep only recent history
        if len(self.confidence_history) > self.max_history_length:
            self.confidence_history = self.confidence_history[-self.max_history_length:]
    
    def get_confidence_trend(self) -> Dict[str, float]:
        """Get confidence trend analysis."""
        if len(self.confidence_history) < 2:
            return {
                'trend': 0.0,
                'stability': 0.0,
                'improvement': 0.0
            }
        
        recent_confidences = np.array(self.confidence_history[-20:])
        
        # Calculate trend (positive = improving)
        if len(recent_confidences) > 1:
            trend = np.polyfit(range(len(recent_confidences)), recent_confidences, 1)[0]
        else:
            trend = 0.0
        
        # Calculate stability (lower std = more stable)
        stability = 1.0 - min(1.0, np.std(recent_confidences))
        
        # Calculate improvement (current vs average)
        improvement = recent_confidences[-1] - np.mean(recent_confidences)
        
        return {
            'trend': trend,
            'stability': stability,
            'improvement': improvement
        }
    
    def train_model(self, training_data: List[Tuple[Dict, float]]):
        """
        Train the confidence prediction model.
        
        Args:
            training_data: List of (features_dict, confidence_score) pairs
        """
        try:
            X = []
            y = []
            
            for features_dict, confidence_score in training_data:
                # Extract features
                video_conf = features_dict.get('video_confidence', 0.5)
                audio_conf = features_dict.get('audio_confidence', 0.5)
                
                features = [
                    video_conf, audio_conf,
                    video_conf * audio_conf,  # Interaction
                    abs(video_conf - audio_conf)  # Disagreement
                ]
                
                X.append(features)
                y.append(confidence_score)
            
            X = np.array(X)
            y = np.array(y)
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Train model
            self.confidence_model = RandomForestRegressor(n_estimators=100, random_state=42)
            self.confidence_model.fit(X_scaled, y)
            
            # Save model
            os.makedirs("models", exist_ok=True)
            joblib.dump(self.confidence_model, self.model_path)
            joblib.dump(self.scaler, self.scaler_path)
            
            self.logger.info("Confidence model trained and saved successfully")
            
        except Exception as e:
            self.logger.error(f"Error training confidence model: {e}")
    
    def get_detailed_analysis(self, video_indicators: Dict[str, float], 
                             audio_indicators: Dict[str, float]) -> Dict[str, any]:
        """Get detailed confidence analysis with all metrics."""
        assessment = self.assess_confidence(video_indicators, audio_indicators)
        trend_analysis = self.get_confidence_trend()
        
        detailed_analysis = {
            **assessment,
            'trend_analysis': trend_analysis,
            'video_breakdown': {
                indicator: {
                    'score': score,
                    'weight': self.video_weights.get(indicator, 0.0),
                    'contribution': score * self.video_weights.get(indicator, 0.0)
                }
                for indicator, score in video_indicators.items()
            },
            'audio_breakdown': {
                indicator: {
                    'score': score,
                    'weight': self.audio_weights.get(indicator, 0.0),
                    'contribution': score * self.audio_weights.get(indicator, 0.0)
                }
                for indicator, score in audio_indicators.items()
            },
            'modality_contributions': {
                'video': assessment['video_confidence'] * self.modality_weights['video'],
                'audio': assessment['audio_confidence'] * self.modality_weights['audio']
            }
        }
        
        return detailed_analysis 