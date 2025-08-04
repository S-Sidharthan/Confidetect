import librosa
import numpy as np
import torch
from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2FeatureExtractor
from typing import Dict, List, Tuple, Optional
import logging
from scipy import signal
from scipy.stats import entropy
import matplotlib.pyplot as plt

class AudioAnalyzer:
    """
    Analyzes audio for speech characteristics that indicate confidence.
    """
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self.confidence_indicators = {
            'speech_rate': 0.0,
            'pitch_stability': 0.0,
            'volume_consistency': 0.0,
            'prosody': 0.0,
            'clarity': 0.0,
            'energy': 0.0
        }
        
        # Initialize audio analysis parameters
        self.frame_length = int(0.025 * sample_rate)  # 25ms frames
        self.hop_length = int(0.010 * sample_rate)    # 10ms hop
        
        # Setup logging first
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        
        # Load pre-trained models
        self.emotion_model = self._load_emotion_model()
        self.feature_extractor = self._load_feature_extractor()
    
    def _load_emotion_model(self):
        """Load pre-trained emotion recognition model."""
        try:
            # Using Wav2Vec2 for emotion recognition
            model_name = "superb/wav2vec2-base-superb-ks"
            model = Wav2Vec2ForSequenceClassification.from_pretrained(model_name)
            return model
        except Exception as e:
            self.logger.warning(f"Could not load emotion model: {e}")
            return None
    
    def _load_feature_extractor(self):
        """Load feature extractor for audio processing."""
        try:
            model_name = "superb/wav2vec2-base-superb-ks"
            feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
            return feature_extractor
        except Exception as e:
            self.logger.warning(f"Could not load feature extractor: {e}")
            return None
    
    def analyze_audio(self, audio_data: np.ndarray) -> Dict[str, float]:
        """
        Analyze audio data for confidence indicators.
        
        Args:
            audio_data: Audio signal as numpy array
            
        Returns:
            Dictionary containing confidence scores for various audio indicators
        """
        if len(audio_data) == 0:
            return self.confidence_indicators.copy()
        
        # Ensure audio is mono
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        # Resample if necessary
        if len(audio_data) > 0:
            current_sr = self.sample_rate
            if hasattr(audio_data, 'sample_rate'):
                current_sr = audio_data.sample_rate
            
            if current_sr != self.sample_rate:
                audio_data = librosa.resample(audio_data, orig_sr=current_sr, target_sr=self.sample_rate)
        
        # Analyze various audio characteristics
        speech_rate_score = self._analyze_speech_rate(audio_data)
        pitch_stability_score = self._analyze_pitch_stability(audio_data)
        volume_consistency_score = self._analyze_volume_consistency(audio_data)
        prosody_score = self._analyze_prosody(audio_data)
        clarity_score = self._analyze_clarity(audio_data)
        energy_score = self._analyze_energy(audio_data)
        
        # Update confidence indicators
        self.confidence_indicators.update({
            'speech_rate': speech_rate_score,
            'pitch_stability': pitch_stability_score,
            'volume_consistency': volume_consistency_score,
            'prosody': prosody_score,
            'clarity': clarity_score,
            'energy': energy_score
        })
        
        return self.confidence_indicators.copy()
    
    def _analyze_speech_rate(self, audio_data: np.ndarray) -> float:
        """Analyze speech rate and rhythm."""
        try:
            # Extract tempo and beat information
            tempo, beats = librosa.beat.beat_track(y=audio_data, sr=self.sample_rate)
            
            # Calculate speech rate based on tempo
            # Optimal speech rate is typically 120-150 words per minute
            optimal_tempo = 130
            tempo_score = 1.0 - abs(tempo - optimal_tempo) / optimal_tempo
            
            # Analyze rhythm consistency
            if len(beats) > 1:
                beat_intervals = np.diff(beats)
                rhythm_consistency = 1.0 - np.std(beat_intervals) / np.mean(beat_intervals)
            else:
                rhythm_consistency = 0.5
            
            # Combine tempo and rhythm scores
            speech_rate_score = (tempo_score + rhythm_consistency) / 2.0
            
            return max(0.0, min(1.0, speech_rate_score))
            
        except Exception as e:
            self.logger.warning(f"Error analyzing speech rate: {e}")
            return 0.5
    
    def _analyze_pitch_stability(self, audio_data: np.ndarray) -> float:
        """Analyze pitch stability and variation."""
        try:
            # Extract pitch using librosa
            pitches, magnitudes = librosa.piptrack(y=audio_data, sr=self.sample_rate)
            
            # Get the pitch track with highest magnitude at each time
            pitch_track = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_track.append(pitch)
            
            if len(pitch_track) < 2:
                return 0.5
            
            pitch_track = np.array(pitch_track)
            
            # Calculate pitch stability metrics
            pitch_mean = np.mean(pitch_track)
            pitch_std = np.std(pitch_track)
            pitch_cv = pitch_std / pitch_mean if pitch_mean > 0 else 1.0
            
            # Stability score (lower coefficient of variation = higher stability)
            stability_score = 1.0 - min(1.0, pitch_cv)
            
            # Analyze pitch range (confident speakers often have moderate pitch range)
            pitch_range = np.max(pitch_track) - np.min(pitch_track)
            optimal_range = 200  # Hz
            range_score = 1.0 - abs(pitch_range - optimal_range) / optimal_range
            
            # Combine stability and range scores
            pitch_stability_score = (stability_score + range_score) / 2.0
            
            return max(0.0, min(1.0, pitch_stability_score))
            
        except Exception as e:
            self.logger.warning(f"Error analyzing pitch stability: {e}")
            return 0.5
    
    def _analyze_volume_consistency(self, audio_data: np.ndarray) -> float:
        """Analyze volume consistency and dynamics."""
        try:
            # Calculate RMS energy over time
            rms = librosa.feature.rms(y=audio_data, frame_length=self.frame_length, hop_length=self.hop_length)[0]
            
            # Calculate volume consistency
            rms_mean = np.mean(rms)
            rms_std = np.std(rms)
            rms_cv = rms_std / rms_mean if rms_mean > 0 else 1.0
            
            # Consistency score (lower coefficient of variation = higher consistency)
            consistency_score = 1.0 - min(1.0, rms_cv)
            
            # Analyze volume range (confident speakers maintain good volume)
            volume_range = np.max(rms) - np.min(rms)
            optimal_range = 0.5  # Normalized RMS range
            range_score = 1.0 - abs(volume_range - optimal_range) / optimal_range
            
            # Combine consistency and range scores
            volume_consistency_score = (consistency_score + range_score) / 2.0
            
            return max(0.0, min(1.0, volume_consistency_score))
            
        except Exception as e:
            self.logger.warning(f"Error analyzing volume consistency: {e}")
            return 0.5
    
    def _analyze_prosody(self, audio_data: np.ndarray) -> float:
        """Analyze prosody and intonation patterns."""
        try:
            # Extract MFCC features
            mfcc = librosa.feature.mfcc(y=audio_data, sr=self.sample_rate, n_mfcc=13)
            
            # Calculate prosody features
            # 1. Intonation variation
            pitch_contour = librosa.yin(audio_data, fmin=75, fmax=300)
            pitch_contour = pitch_contour[pitch_contour > 0]  # Remove unvoiced segments
            
            if len(pitch_contour) > 1:
                intonation_variation = np.std(pitch_contour) / np.mean(pitch_contour)
                intonation_score = 1.0 - min(1.0, intonation_variation)
            else:
                intonation_score = 0.5
            
            # 2. Spectral centroid variation (brightness)
            spectral_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=self.sample_rate)[0]
            centroid_variation = np.std(spectral_centroid) / np.mean(spectral_centroid)
            centroid_score = 1.0 - min(1.0, centroid_variation)
            
            # 3. Spectral rolloff variation
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_data, sr=self.sample_rate)[0]
            rolloff_variation = np.std(spectral_rolloff) / np.mean(spectral_rolloff)
            rolloff_score = 1.0 - min(1.0, rolloff_variation)
            
            # Combine prosody scores
            prosody_score = (intonation_score + centroid_score + rolloff_score) / 3.0
            
            return max(0.0, min(1.0, prosody_score))
            
        except Exception as e:
            self.logger.warning(f"Error analyzing prosody: {e}")
            return 0.5
    
    def _analyze_clarity(self, audio_data: np.ndarray) -> float:
        """Analyze speech clarity and articulation."""
        try:
            # Calculate spectral features
            spectral_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=self.sample_rate)[0]
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio_data, sr=self.sample_rate)[0]
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio_data, sr=self.sample_rate)[0]
            
            # Clarity indicators
            # 1. High spectral centroid indicates clear articulation
            centroid_score = np.mean(spectral_centroid) / 4000.0  # Normalize
            
            # 2. Moderate bandwidth indicates good articulation
            bandwidth_mean = np.mean(spectral_bandwidth)
            optimal_bandwidth = 1000  # Hz
            bandwidth_score = 1.0 - abs(bandwidth_mean - optimal_bandwidth) / optimal_bandwidth
            
            # 3. Spectral rolloff indicates frequency distribution
            rolloff_mean = np.mean(spectral_rolloff)
            optimal_rolloff = 2000  # Hz
            rolloff_score = 1.0 - abs(rolloff_mean - optimal_rolloff) / optimal_rolloff
            
            # Combine clarity scores
            clarity_score = (centroid_score + bandwidth_score + rolloff_score) / 3.0
            
            return max(0.0, min(1.0, clarity_score))
            
        except Exception as e:
            self.logger.warning(f"Error analyzing clarity: {e}")
            return 0.5
    
    def _analyze_energy(self, audio_data: np.ndarray) -> float:
        """Analyze speech energy and enthusiasm."""
        try:
            # Calculate energy features
            rms = librosa.feature.rms(y=audio_data, frame_length=self.frame_length, hop_length=self.hop_length)[0]
            spectral_centroid = librosa.feature.spectral_centroid(y=audio_data, sr=self.sample_rate)[0]
            
            # Energy indicators
            # 1. RMS energy level
            rms_mean = np.mean(rms)
            energy_level_score = min(1.0, rms_mean * 2.0)  # Normalize
            
            # 2. Spectral centroid (higher = more energetic)
            centroid_mean = np.mean(spectral_centroid)
            centroid_score = min(1.0, centroid_mean / 3000.0)  # Normalize
            
            # 3. Energy variation (moderate variation indicates engagement)
            rms_std = np.std(rms)
            rms_mean = np.mean(rms)
            variation_score = 1.0 - abs(rms_std / rms_mean - 0.3) if rms_mean > 0 else 0.5
            
            # Combine energy scores
            energy_score = (energy_level_score + centroid_score + variation_score) / 3.0
            
            return max(0.0, min(1.0, energy_score))
            
        except Exception as e:
            self.logger.warning(f"Error analyzing energy: {e}")
            return 0.5
    
    def get_overall_confidence(self) -> float:
        """Calculate overall confidence score from all audio indicators."""
        weights = {
            'speech_rate': 0.2,
            'pitch_stability': 0.25,
            'volume_consistency': 0.2,
            'prosody': 0.15,
            'clarity': 0.15,
            'energy': 0.05
        }
        
        overall_score = sum(
            self.confidence_indicators[indicator] * weight
            for indicator, weight in weights.items()
        )
        
        return min(1.0, overall_score)
    
    def extract_audio_features(self, audio_data: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract comprehensive audio features for analysis."""
        features = {}
        
        try:
            # Basic features
            features['mfcc'] = librosa.feature.mfcc(y=audio_data, sr=self.sample_rate, n_mfcc=13)
            features['spectral_centroid'] = librosa.feature.spectral_centroid(y=audio_data, sr=self.sample_rate)[0]
            features['spectral_bandwidth'] = librosa.feature.spectral_bandwidth(y=audio_data, sr=self.sample_rate)[0]
            features['spectral_rolloff'] = librosa.feature.spectral_rolloff(y=audio_data, sr=self.sample_rate)[0]
            features['rms'] = librosa.feature.rms(y=audio_data, frame_length=self.frame_length, hop_length=self.hop_length)[0]
            
            # Advanced features
            features['chroma'] = librosa.feature.chroma_stft(y=audio_data, sr=self.sample_rate)
            features['mel_spectrogram'] = librosa.feature.melspectrogram(y=audio_data, sr=self.sample_rate)
            
            # Pitch features
            pitches, magnitudes = librosa.piptrack(y=audio_data, sr=self.sample_rate)
            features['pitch'] = pitches
            features['pitch_magnitudes'] = magnitudes
            
        except Exception as e:
            self.logger.warning(f"Error extracting audio features: {e}")
        
        return features 