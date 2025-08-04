import cv2
import numpy as np
import argparse
import os
import sys
from typing import Optional, Tuple, Dict
import logging
from pathlib import Path
import traceback

from video_analyzer import VideoAnalyzer
from audio_analyzer import AudioAnalyzer
from confidence_assessor import ConfidenceAssessor

class EmotionClassifier:
    """
    Main application for analyzing video input and assessing speaker confidence.
    """
    
    def __init__(self):
        print("Initializing EmotionClassifier...")
        try:
            self.video_analyzer = VideoAnalyzer()
            print("VideoAnalyzer initialized successfully")
        except Exception as e:
            print(f"Error initializing VideoAnalyzer: {e}")
            traceback.print_exc()
            raise
        
        try:
            self.audio_analyzer = AudioAnalyzer()
            print("AudioAnalyzer initialized successfully")
        except Exception as e:
            print(f"Error initializing AudioAnalyzer: {e}")
            traceback.print_exc()
            raise
        
        try:
            self.confidence_assessor = ConfidenceAssessor()
            print("ConfidenceAssessor initialized successfully")
        except Exception as e:
            print(f"Error initializing ConfidenceAssessor: {e}")
            traceback.print_exc()
            raise
        
        # Analysis results
        self.video_results = []
        self.audio_results = []
        self.confidence_results = []
        
        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        print("EmotionClassifier initialization completed")
    
    def analyze_video_file(self, video_path: str, output_path: Optional[str] = None) -> Dict:
        """
        Analyze a video file for speaker confidence.
        
        Args:
            video_path: Path to the input video file
            output_path: Optional path for output video with annotations
            
        Returns:
            Dictionary containing analysis results
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        self.logger.info(f"Starting analysis of video: {video_path}")
        
        # Open video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.logger.info(f"Video properties: {width}x{height}, {fps} FPS, {frame_count} frames")
        
        # Setup output video writer if specified
        output_writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            output_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Initialize results storage
        self.video_results = []
        self.audio_results = []
        self.confidence_results = []
        
        # Extract audio from video file
        print("Extracting audio from video...")
        audio_data = self._extract_audio_from_video(video_path)
        if audio_data is not None:
            print(f"Audio extracted: {len(audio_data)} samples")
        else:
            print("No audio data available, using simulated values")
        
        frame_idx = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Analyze video frame
                try:
                    video_indicators = self.video_analyzer.analyze_frame(frame)
                    self.video_results.append(video_indicators)
                except Exception as e:
                    print(f"Error analyzing video frame: {e}")
                    traceback.print_exc()
                    # Use default indicators if analysis fails
                    video_indicators = {
                        'eye_contact': 0.5,
                        'facial_expression': 0.5,
                        'head_movement': 0.5,
                        'posture': 0.5,
                        'smile_intensity': 0.5,
                        'emotion_confidence': 0.5
                    }
                    self.video_results.append(video_indicators)
                
                # Analyze audio for this frame
                if audio_data is not None:
                    # Extract audio segment for this frame
                    frame_start_sample = int(frame_idx * fps * 16000)  # 16000 Hz sample rate
                    frame_end_sample = int((frame_idx + 1) * fps * 16000)
                    
                    if frame_start_sample < len(audio_data):
                        frame_audio = audio_data[frame_start_sample:frame_end_sample]
                        if len(frame_audio) > 0:
                            audio_indicators = self.audio_analyzer.analyze_audio(frame_audio)
                        else:
                            audio_indicators = self.audio_analyzer.confidence_indicators.copy()
                    else:
                        audio_indicators = self.audio_analyzer.confidence_indicators.copy()
                else:
                    # Use simulated audio indicators
                    audio_indicators = {
                        'speech_rate': 0.6,
                        'pitch_stability': 0.7,
                        'volume_consistency': 0.8,
                        'prosody': 0.6,
                        'clarity': 0.7,
                        'energy': 0.6
                    }
                
                self.audio_results.append(audio_indicators)
                
                # Assess overall confidence
                confidence_assessment = self.confidence_assessor.assess_confidence(
                    video_indicators, audio_indicators
                )
                self.confidence_results.append(confidence_assessment)
                
                # Add annotations to frame if output is specified
                if output_writer:
                    annotated_frame = self._add_annotations(frame, confidence_assessment)
                    output_writer.write(annotated_frame)
                
                # Progress logging
                frame_idx += 1
                if frame_idx % 30 == 0:  # Log every 30 frames
                    self.logger.info(f"Processed {frame_idx}/{frame_count} frames")
        
        finally:
            cap.release()
            if output_writer:
                output_writer.release()
        
        # Generate final analysis report
        final_report = self._generate_final_report()
        
        self.logger.info("Analysis completed successfully")
        return final_report
    
    def analyze_live_video(self, camera_index: int = 0, duration: Optional[int] = None):
        """
        Analyze live video from camera for real-time confidence assessment.
        
        Args:
            camera_index: Camera device index
            duration: Optional duration in seconds to record
        """
        self.logger.info(f"Starting live analysis from camera {camera_index}")
        
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise ValueError(f"Could not open camera {camera_index}")
        
        # Initialize results
        self.video_results = []
        self.audio_results = []
        self.confidence_results = []
        
        frame_count = 0
        start_time = cv2.getTickCount()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    self.logger.warning("Failed to read frame from camera")
                    break
                
                # Analyze frame
                video_indicators = self.video_analyzer.analyze_frame(frame)
                self.video_results.append(video_indicators)
                
                # Simulate audio analysis (in practice, you'd capture audio separately)
                audio_indicators = self.audio_analyzer.confidence_indicators.copy()
                self.audio_results.append(audio_indicators)
                
                # Assess confidence
                confidence_assessment = self.confidence_assessor.assess_confidence(
                    video_indicators, audio_indicators
                )
                self.confidence_results.append(confidence_assessment)
                
                # Add real-time annotations
                annotated_frame = self._add_annotations(frame, confidence_assessment)
                
                # Display frame
                cv2.imshow('Emotion Classifier - Live Analysis', annotated_frame)
                
                # Check for exit conditions
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                
                # Check duration limit
                if duration:
                    elapsed_time = (cv2.getTickCount() - start_time) / cv2.getTickFrequency()
                    if elapsed_time >= duration:
                        break
                
                frame_count += 1
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
        
        # Generate report
        final_report = self._generate_final_report()
        self.logger.info("Live analysis completed")
        return final_report
    
    def _extract_audio_from_frame(self, frame: np.ndarray, fps: float) -> Optional[np.ndarray]:
        """
        Extract audio data from video frame.
        Note: This is a simplified implementation. In practice, you'd use
        proper audio extraction libraries like moviepy or pydub.
        """
        # This is a placeholder - in a real implementation, you'd extract
        # audio from the video file separately
        return None
    
    def _extract_audio_from_video(self, video_path: str) -> Optional[np.ndarray]:
        """
        Extract audio from video file using moviepy.
        """
        try:
            from moviepy.editor import VideoFileClip
            
            # Load video and extract audio
            video = VideoFileClip(video_path)
            audio = video.audio
            
            if audio is None:
                print("No audio track found in video")
                return None
            
            # Convert to numpy array
            audio_array = audio.to_soundarray(fps=16000)
            
            # Convert to mono if stereo
            if len(audio_array.shape) > 1:
                audio_array = np.mean(audio_array, axis=1)
            
            # Close video to free memory
            video.close()
            
            return audio_array
            
        except ImportError:
            print("moviepy not available, using simulated audio")
            return None
        except Exception as e:
            print(f"Error extracting audio: {e}")
            return None
    
    def _add_annotations(self, frame: np.ndarray, confidence_assessment: Dict) -> np.ndarray:
        """Add confidence annotations to video frame."""
        annotated_frame = frame.copy()
        
        # Get confidence scores
        overall_confidence = confidence_assessment.get('overall_confidence', 0.0)
        video_confidence = confidence_assessment.get('video_confidence', 0.0)
        audio_confidence = confidence_assessment.get('audio_confidence', 0.0)
        confidence_level = confidence_assessment.get('confidence_level', 'Unknown')
        
        # Add text annotations
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        
        # Overall confidence
        text = f"Overall Confidence: {overall_confidence:.2f} ({confidence_level})"
        cv2.putText(annotated_frame, text, (10, 30), font, font_scale, (0, 255, 0), thickness)
        
        # Video confidence
        text = f"Video Confidence: {video_confidence:.2f}"
        cv2.putText(annotated_frame, text, (10, 60), font, font_scale, (255, 0, 0), thickness)
        
        # Audio confidence
        text = f"Audio Confidence: {audio_confidence:.2f}"
        cv2.putText(annotated_frame, text, (10, 90), font, font_scale, (0, 0, 255), thickness)
        
        # Confidence bar
        bar_width = 200
        bar_height = 20
        bar_x = 10
        bar_y = 120
        
        # Background bar
        cv2.rectangle(annotated_frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
        
        # Confidence level bar
        confidence_width = int(bar_width * overall_confidence)
        color = (0, 255, 0) if overall_confidence > 0.6 else (0, 255, 255) if overall_confidence > 0.4 else (0, 0, 255)
        cv2.rectangle(annotated_frame, (bar_x, bar_y), (bar_x + confidence_width, bar_y + bar_height), color, -1)
        
        return annotated_frame
    
    def _generate_final_report(self) -> Dict:
        """Generate comprehensive analysis report."""
        if not self.confidence_results:
            return {"error": "No analysis results available"}
        
        # Calculate statistics
        overall_confidences = [r.get('overall_confidence', 0.0) for r in self.confidence_results]
        video_confidences = [r.get('video_confidence', 0.0) for r in self.confidence_results]
        audio_confidences = [r.get('audio_confidence', 0.0) for r in self.confidence_results]
        
        # Get latest assessment
        latest_assessment = self.confidence_results[-1]
        
        report = {
            'summary': {
                'total_frames': len(self.confidence_results),
                'average_confidence': np.mean(overall_confidences),
                'max_confidence': np.max(overall_confidences),
                'min_confidence': np.min(overall_confidences),
                'confidence_std': np.std(overall_confidences),
                'final_confidence': latest_assessment.get('overall_confidence', 0.0),
                'confidence_level': latest_assessment.get('confidence_level', 'Unknown')
            },
            'modality_analysis': {
                'video': {
                    'average': np.mean(video_confidences),
                    'std': np.std(video_confidences),
                    'final': latest_assessment.get('video_confidence', 0.0)
                },
                'audio': {
                    'average': np.mean(audio_confidences),
                    'std': np.std(audio_confidences),
                    'final': latest_assessment.get('audio_confidence', 0.0)
                }
            },
            'recommendations': latest_assessment.get('recommendations', []),
            'detailed_analysis': self.confidence_assessor.get_detailed_analysis(
                self.video_results[-1] if self.video_results else {},
                self.audio_results[-1] if self.audio_results else {}
            )
        }
        
        return report
    
    def print_report(self, report: Dict):
        """Print analysis report in a formatted way."""
        print("\n" + "="*60)
        print("EMOTION CLASSIFIER - CONFIDENCE ANALYSIS REPORT")
        print("="*60)
        
        summary = report.get('summary', {})
        print(f"\n📊 SUMMARY:")
        print(f"   Total Frames Analyzed: {summary.get('total_frames', 0)}")
        print(f"   Average Confidence: {summary.get('average_confidence', 0.0):.3f}")
        print(f"   Final Confidence: {summary.get('final_confidence', 0.0):.3f}")
        print(f"   Confidence Level: {summary.get('confidence_level', 'Unknown')}")
        print(f"   Confidence Range: {summary.get('min_confidence', 0.0):.3f} - {summary.get('max_confidence', 0.0):.3f}")
        
        modality_analysis = report.get('modality_analysis', {})
        print(f"\n🎥 VIDEO ANALYSIS:")
        video_stats = modality_analysis.get('video', {})
        print(f"   Average Score: {video_stats.get('average', 0.0):.3f}")
        print(f"   Final Score: {video_stats.get('final', 0.0):.3f}")
        
        print(f"\n🎤 AUDIO ANALYSIS:")
        audio_stats = modality_analysis.get('audio', {})
        print(f"   Average Score: {audio_stats.get('average', 0.0):.3f}")
        print(f"   Final Score: {audio_stats.get('final', 0.0):.3f}")
        
        recommendations = report.get('recommendations', [])
        if recommendations:
            print(f"\n💡 RECOMMENDATIONS:")
            for i, rec in enumerate(recommendations, 1):
                print(f"   {i}. {rec}")
        
        print("\n" + "="*60)


def main():
    """Main entry point for the emotion classifier application."""
    print("Starting main function...")
    parser = argparse.ArgumentParser(description='Analyze video for speaker confidence')
    parser.add_argument('--video_path', type=str, help='Path to input video file')
    parser.add_argument('--output_path', type=str, help='Path for output video with annotations')
    parser.add_argument('--live', action='store_true', help='Analyze live video from camera')
    parser.add_argument('--camera', type=int, default=0, help='Camera index for live analysis')
    parser.add_argument('--duration', type=int, help='Duration in seconds for live analysis')
    
    args = parser.parse_args()
    print(f"Arguments parsed: {args}")
    
    # Initialize emotion classifier
    print("About to initialize EmotionClassifier...")
    classifier = EmotionClassifier()
    print("EmotionClassifier initialized successfully")
    
    try:
        if args.live:
            # Live analysis
            report = classifier.analyze_live_video(args.camera, args.duration)
        elif args.video_path:
            # File analysis
            print("Starting video file analysis...")
            report = classifier.analyze_video_file(args.video_path, args.output_path)
        else:
            print("Please specify either --video_path for file analysis or --live for camera analysis")
            return
        
        # Print results
        classifier.print_report(report)
        
    except Exception as e:
        print(f"Error during analysis: {e}")
        print("Full traceback:")
        traceback.print_exc()
        logging.error(f"Analysis failed: {e}")


if __name__ == "__main__":
    main() 