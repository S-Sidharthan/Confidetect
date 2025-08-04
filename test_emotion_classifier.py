#!/usr/bin/env python3
"""
Test script for the Emotion Classifier application.
This script tests all major components and functionality.
"""

import unittest
import numpy as np
import cv2
import tempfile
import os
from typing import Dict, List

from video_analyzer import VideoAnalyzer
from audio_analyzer import AudioAnalyzer
from confidence_assessor import ConfidenceAssessor
from main import EmotionClassifier

class TestVideoAnalyzer(unittest.TestCase):
    """Test cases for VideoAnalyzer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.analyzer = VideoAnalyzer()
        
        # Create a dummy frame for testing
        self.dummy_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    def test_analyzer_initialization(self):
        """Test that the analyzer initializes correctly."""
        self.assertIsNotNone(self.analyzer.face_mesh)
        self.assertIsInstance(self.analyzer.confidence_indicators, dict)
        self.assertIn('eye_contact', self.analyzer.confidence_indicators)
    
    def test_analyze_frame(self):
        """Test frame analysis functionality."""
        result = self.analyzer.analyze_frame(self.dummy_frame)
        
        self.assertIsInstance(result, dict)
        self.assertIn('eye_contact', result)
        self.assertIn('facial_expression', result)
        self.assertIn('head_movement', result)
        self.assertIn('posture', result)
        self.assertIn('smile_intensity', result)
        
        # Check that all values are between 0 and 1
        for value in result.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
    
    def test_get_overall_confidence(self):
        """Test overall confidence calculation."""
        confidence = self.analyzer.get_overall_confidence()
        self.assertIsInstance(confidence, float)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)

class TestAudioAnalyzer(unittest.TestCase):
    """Test cases for AudioAnalyzer class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.analyzer = AudioAnalyzer()
        
        # Create dummy audio data
        self.dummy_audio = np.random.randn(16000)  # 1 second at 16kHz
    
    def test_analyzer_initialization(self):
        """Test that the analyzer initializes correctly."""
        self.assertEqual(self.analyzer.sample_rate, 16000)
        self.assertIsInstance(self.analyzer.confidence_indicators, dict)
        self.assertIn('speech_rate', self.analyzer.confidence_indicators)
    
    def test_analyze_audio(self):
        """Test audio analysis functionality."""
        result = self.analyzer.analyze_audio(self.dummy_audio)
        
        self.assertIsInstance(result, dict)
        self.assertIn('speech_rate', result)
        self.assertIn('pitch_stability', result)
        self.assertIn('volume_consistency', result)
        self.assertIn('prosody', result)
        self.assertIn('clarity', result)
        self.assertIn('energy', result)
        
        # Check that all values are between 0 and 1
        for value in result.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
    
    def test_get_overall_confidence(self):
        """Test overall confidence calculation."""
        confidence = self.analyzer.get_overall_confidence()
        self.assertIsInstance(confidence, float)
        self.assertGreaterEqual(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)
    
    def test_extract_audio_features(self):
        """Test audio feature extraction."""
        features = self.analyzer.extract_audio_features(self.dummy_audio)
        self.assertIsInstance(features, dict)
        self.assertIn('mfcc', features)
        self.assertIn('spectral_centroid', features)

class TestConfidenceAssessor(unittest.TestCase):
    """Test cases for ConfidenceAssessor class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.assessor = ConfidenceAssessor()
        
        # Create dummy indicators
        self.video_indicators = {
            'eye_contact': 0.7,
            'facial_expression': 0.6,
            'head_movement': 0.8,
            'posture': 0.9,
            'smile_intensity': 0.5
        }
        
        self.audio_indicators = {
            'speech_rate': 0.6,
            'pitch_stability': 0.7,
            'volume_consistency': 0.8,
            'prosody': 0.5,
            'clarity': 0.9,
            'energy': 0.6
        }
    
    def test_assessor_initialization(self):
        """Test that the assessor initializes correctly."""
        self.assertIsInstance(self.assessor.video_weights, dict)
        self.assertIsInstance(self.assessor.audio_weights, dict)
        self.assertIsInstance(self.assessor.modality_weights, dict)
    
    def test_assess_confidence(self):
        """Test confidence assessment functionality."""
        result = self.assessor.assess_confidence(self.video_indicators, self.audio_indicators)
        
        self.assertIsInstance(result, dict)
        self.assertIn('overall_confidence', result)
        self.assertIn('video_confidence', result)
        self.assertIn('audio_confidence', result)
        self.assertIn('temporal_confidence', result)
        self.assertIn('confidence_level', result)
        self.assertIn('recommendations', result)
        
        # Check that confidence values are between 0 and 1
        self.assertGreaterEqual(result['overall_confidence'], 0.0)
        self.assertLessEqual(result['overall_confidence'], 1.0)
        self.assertGreaterEqual(result['video_confidence'], 0.0)
        self.assertLessEqual(result['video_confidence'], 1.0)
        self.assertGreaterEqual(result['audio_confidence'], 0.0)
        self.assertLessEqual(result['audio_confidence'], 1.0)
    
    def test_get_confidence_level(self):
        """Test confidence level classification."""
        levels = []
        for score in [0.1, 0.3, 0.5, 0.7, 0.9]:
            level = self.assessor._get_confidence_level(score)
            levels.append(level)
        
        self.assertIn('Very Low', levels)
        self.assertIn('Low', levels)
        self.assertIn('Moderate', levels)
        self.assertIn('High', levels)
        self.assertIn('Very High', levels)
    
    def test_generate_recommendations(self):
        """Test recommendation generation."""
        recommendations = self.assessor._generate_recommendations(
            self.video_indicators, self.audio_indicators
        )
        
        self.assertIsInstance(recommendations, list)
        self.assertGreater(len(recommendations), 0)
        
        for rec in recommendations:
            self.assertIsInstance(rec, str)
            self.assertGreater(len(rec), 0)

class TestEmotionClassifier(unittest.TestCase):
    """Test cases for main EmotionClassifier class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.classifier = EmotionClassifier()
    
    def test_classifier_initialization(self):
        """Test that the classifier initializes correctly."""
        self.assertIsNotNone(self.classifier.video_analyzer)
        self.assertIsNotNone(self.classifier.audio_analyzer)
        self.assertIsNotNone(self.classifier.confidence_assessor)
    
    def test_generate_final_report(self):
        """Test final report generation."""
        # Create dummy results
        self.classifier.confidence_results = [
            {'overall_confidence': 0.7, 'video_confidence': 0.8, 'audio_confidence': 0.6},
            {'overall_confidence': 0.8, 'video_confidence': 0.9, 'audio_confidence': 0.7},
            {'overall_confidence': 0.6, 'video_confidence': 0.7, 'audio_confidence': 0.5}
        ]
        
        report = self.classifier._generate_final_report()
        
        self.assertIsInstance(report, dict)
        self.assertIn('summary', report)
        self.assertIn('modality_analysis', report)
        self.assertIn('recommendations', report)
        
        summary = report['summary']
        self.assertIn('total_frames', summary)
        self.assertIn('average_confidence', summary)
        self.assertIn('final_confidence', summary)
        self.assertIn('confidence_level', summary)

def run_integration_test():
    """Run integration test with sample data."""
    print("🧪 Running Integration Test...")
    
    # Initialize classifier
    classifier = EmotionClassifier()
    
    # Create sample video frame
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Create sample audio data
    audio_data = np.random.randn(16000)
    
    # Test video analysis
    print("📹 Testing video analysis...")
    video_indicators = classifier.video_analyzer.analyze_frame(frame)
    print(f"   Video indicators: {video_indicators}")
    
    # Test audio analysis
    print("🎤 Testing audio analysis...")
    audio_indicators = classifier.audio_analyzer.analyze_audio(audio_data)
    print(f"   Audio indicators: {audio_indicators}")
    
    # Test confidence assessment
    print("🎯 Testing confidence assessment...")
    assessment = classifier.confidence_assessor.assess_confidence(video_indicators, audio_indicators)
    print(f"   Overall confidence: {assessment['overall_confidence']:.3f}")
    print(f"   Confidence level: {assessment['confidence_level']}")
    print(f"   Recommendations: {assessment['recommendations']}")
    
    print("✅ Integration test completed successfully!")

def run_performance_test():
    """Run performance test with multiple frames."""
    print("⚡ Running Performance Test...")
    
    classifier = EmotionClassifier()
    
    # Test with multiple frames
    n_frames = 100
    frame_size = (640, 480)
    
    start_time = time.time()
    
    for i in range(n_frames):
        # Create dummy frame
        frame = np.random.randint(0, 255, (*frame_size, 3), dtype=np.uint8)
        
        # Analyze frame
        video_indicators = classifier.video_analyzer.analyze_frame(frame)
        
        # Create dummy audio
        audio_data = np.random.randn(1600)  # 0.1 second
        audio_indicators = classifier.audio_analyzer.analyze_audio(audio_data)
        
        # Assess confidence
        assessment = classifier.confidence_assessor.assess_confidence(video_indicators, audio_indicators)
        
        if i % 10 == 0:
            print(f"   Processed {i+1}/{n_frames} frames...")
    
    end_time = time.time()
    total_time = end_time - start_time
    fps = n_frames / total_time
    
    print(f"✅ Performance test completed!")
    print(f"   Total time: {total_time:.2f} seconds")
    print(f"   Average FPS: {fps:.2f}")
    print(f"   Time per frame: {total_time/n_frames*1000:.2f} ms")

if __name__ == "__main__":
    import time
    
    print("🧪 Emotion Classifier Test Suite")
    print("=" * 50)
    
    # Run unit tests
    print("\n📋 Running Unit Tests...")
    unittest.main(argv=[''], exit=False, verbosity=2)
    
    # Run integration test
    print("\n🔗 Running Integration Test...")
    run_integration_test()
    
    # Run performance test
    print("\n⚡ Running Performance Test...")
    run_performance_test()
    
    print("\n🎉 All tests completed!") 