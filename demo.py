#!/usr/bin/env python3
"""
Demo script for the Emotion Classifier application.
This script demonstrates the capabilities of the emotion classifier
with sample data and visualizations.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List
import time
import random

from main import EmotionClassifier
from confidence_assessor import ConfidenceAssessor

def run_demo():
    """Run the emotion classifier demo."""
    print("🎭 Emotion Classifier Demo")
    print("=" * 50)
    
    # Initialize classifier
    classifier = EmotionClassifier()
    
    # Demo scenarios
    scenarios = [
        "confident_speaker",
        "nervous_speaker", 
        "mixed_confidence",
        "improving_speaker"
    ]
    
    for scenario in scenarios:
        print(f"\n📊 Running {scenario.replace('_', ' ').title()} scenario...")
        run_scenario_demo(classifier, scenario)
        time.sleep(1)
    
    print("\n✅ Demo completed successfully!")

def run_scenario_demo(classifier: EmotionClassifier, scenario: str):
    """Run demo for a specific scenario."""
    
    # Generate sample data based on scenario
    video_data, audio_data = generate_scenario_data(scenario)
    
    # Simulate analysis
    results = simulate_analysis(classifier, video_data, audio_data)
    
    # Display results
    display_scenario_results(scenario, results)
    
    # Create visualizations
    create_scenario_visualizations(scenario, results)

def generate_scenario_data(scenario: str) -> tuple:
    """Generate sample video and audio data for scenario."""
    
    # Number of frames to simulate
    n_frames = 300
    
    if scenario == "confident_speaker":
        # High confidence indicators
        video_data = {
            'eye_contact': np.random.normal(0.85, 0.1, n_frames),
            'facial_expression': np.random.normal(0.80, 0.08, n_frames),
            'head_movement': np.random.normal(0.75, 0.12, n_frames),
            'posture': np.random.normal(0.90, 0.05, n_frames),
            'smile_intensity': np.random.normal(0.70, 0.15, n_frames)
        }
        
        audio_data = {
            'speech_rate': np.random.normal(0.75, 0.10, n_frames),
            'pitch_stability': np.random.normal(0.80, 0.08, n_frames),
            'volume_consistency': np.random.normal(0.85, 0.06, n_frames),
            'prosody': np.random.normal(0.70, 0.12, n_frames),
            'clarity': np.random.normal(0.85, 0.07, n_frames),
            'energy': np.random.normal(0.80, 0.10, n_frames)
        }
        
    elif scenario == "nervous_speaker":
        # Low confidence indicators
        video_data = {
            'eye_contact': np.random.normal(0.30, 0.20, n_frames),
            'facial_expression': np.random.normal(0.25, 0.15, n_frames),
            'head_movement': np.random.normal(0.20, 0.25, n_frames),
            'posture': np.random.normal(0.35, 0.18, n_frames),
            'smile_intensity': np.random.normal(0.15, 0.20, n_frames)
        }
        
        audio_data = {
            'speech_rate': np.random.normal(0.40, 0.25, n_frames),
            'pitch_stability': np.random.normal(0.25, 0.30, n_frames),
            'volume_consistency': np.random.normal(0.30, 0.25, n_frames),
            'prosody': np.random.normal(0.20, 0.30, n_frames),
            'clarity': np.random.normal(0.35, 0.20, n_frames),
            'energy': np.random.normal(0.25, 0.25, n_frames)
        }
        
    elif scenario == "mixed_confidence":
        # Mixed confidence indicators
        video_data = {
            'eye_contact': np.random.normal(0.60, 0.20, n_frames),
            'facial_expression': np.random.normal(0.55, 0.18, n_frames),
            'head_movement': np.random.normal(0.50, 0.22, n_frames),
            'posture': np.random.normal(0.65, 0.15, n_frames),
            'smile_intensity': np.random.normal(0.45, 0.25, n_frames)
        }
        
        audio_data = {
            'speech_rate': np.random.normal(0.55, 0.20, n_frames),
            'pitch_stability': np.random.normal(0.50, 0.25, n_frames),
            'volume_consistency': np.random.normal(0.60, 0.18, n_frames),
            'prosody': np.random.normal(0.45, 0.22, n_frames),
            'clarity': np.random.normal(0.55, 0.20, n_frames),
            'energy': np.random.normal(0.50, 0.25, n_frames)
        }
        
    else:  # improving_speaker
        # Improving confidence over time
        time_factor = np.linspace(0, 1, n_frames)
        
        video_data = {
            'eye_contact': np.random.normal(0.50 + 0.3 * time_factor, 0.15, n_frames),
            'facial_expression': np.random.normal(0.45 + 0.25 * time_factor, 0.12, n_frames),
            'head_movement': np.random.normal(0.40 + 0.3 * time_factor, 0.18, n_frames),
            'posture': np.random.normal(0.55 + 0.25 * time_factor, 0.10, n_frames),
            'smile_intensity': np.random.normal(0.35 + 0.3 * time_factor, 0.20, n_frames)
        }
        
        audio_data = {
            'speech_rate': np.random.normal(0.45 + 0.25 * time_factor, 0.18, n_frames),
            'pitch_stability': np.random.normal(0.40 + 0.3 * time_factor, 0.20, n_frames),
            'volume_consistency': np.random.normal(0.50 + 0.25 * time_factor, 0.15, n_frames),
            'prosody': np.random.normal(0.40 + 0.25 * time_factor, 0.18, n_frames),
            'clarity': np.random.normal(0.50 + 0.25 * time_factor, 0.15, n_frames),
            'energy': np.random.normal(0.45 + 0.25 * time_factor, 0.20, n_frames)
        }
    
    # Ensure values are between 0 and 1
    for key in video_data:
        video_data[key] = np.clip(video_data[key], 0, 1)
    
    for key in audio_data:
        audio_data[key] = np.clip(audio_data[key], 0, 1)
    
    return video_data, audio_data

def simulate_analysis(classifier: EmotionClassifier, video_data: Dict, audio_data: Dict) -> Dict:
    """Simulate analysis using the classifier."""
    
    # Initialize results storage
    video_results = []
    audio_results = []
    confidence_results = []
    
    # Simulate frame-by-frame analysis
    n_frames = len(next(iter(video_data.values())))
    
    for i in range(n_frames):
        # Get current frame data
        video_indicators = {key: video_data[key][i] for key in video_data}
        audio_indicators = {key: audio_data[key][i] for key in audio_data}
        
        # Store results
        video_results.append(video_indicators)
        audio_results.append(audio_indicators)
        
        # Assess confidence
        confidence_assessment = classifier.confidence_assessor.assess_confidence(
            video_indicators, audio_indicators
        )
        confidence_results.append(confidence_assessment)
    
    # Generate final report
    final_report = {
        'video_results': video_results,
        'audio_results': audio_results,
        'confidence_results': confidence_results,
        'summary': calculate_summary_stats(confidence_results),
        'modality_analysis': calculate_modality_analysis(video_results, audio_results)
    }
    
    return final_report

def calculate_summary_stats(confidence_results: List[Dict]) -> Dict:
    """Calculate summary statistics from confidence results."""
    
    overall_confidences = [r.get('overall_confidence', 0.0) for r in confidence_results]
    
    return {
        'total_frames': len(confidence_results),
        'average_confidence': np.mean(overall_confidences),
        'max_confidence': np.max(overall_confidences),
        'min_confidence': np.min(overall_confidences),
        'confidence_std': np.std(overall_confidences),
        'final_confidence': overall_confidences[-1] if overall_confidences else 0.0,
        'confidence_level': get_confidence_level(overall_confidences[-1] if overall_confidences else 0.0)
    }

def calculate_modality_analysis(video_results: List[Dict], audio_results: List[Dict]) -> Dict:
    """Calculate modality-specific analysis."""
    
    # Calculate video confidence over time
    video_confidences = []
    for result in video_results:
        video_conf = classifier.confidence_assessor._calculate_video_confidence(result)
        video_confidences.append(video_conf)
    
    # Calculate audio confidence over time
    audio_confidences = []
    for result in audio_results:
        audio_conf = classifier.confidence_assessor._calculate_audio_confidence(result)
        audio_confidences.append(audio_conf)
    
    return {
        'video': {
            'average': np.mean(video_confidences),
            'std': np.std(video_confidences),
            'final': video_confidences[-1] if video_confidences else 0.0
        },
        'audio': {
            'average': np.mean(audio_confidences),
            'std': np.std(audio_confidences),
            'final': audio_confidences[-1] if audio_confidences else 0.0
        }
    }

def get_confidence_level(confidence_score: float) -> str:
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

def display_scenario_results(scenario: str, results: Dict):
    """Display results for a scenario."""
    
    summary = results['summary']
    modality_analysis = results['modality_analysis']
    
    print(f"\n📊 {scenario.replace('_', ' ').title()} Results:")
    print(f"   Overall Confidence: {summary['final_confidence']:.1%} ({summary['confidence_level']})")
    print(f"   Average Confidence: {summary['average_confidence']:.1%}")
    print(f"   Confidence Range: {summary['min_confidence']:.1%} - {summary['max_confidence']:.1%}")
    print(f"   Video Analysis: {modality_analysis['video']['final']:.1%} (avg: {modality_analysis['video']['average']:.1%})")
    print(f"   Audio Analysis: {modality_analysis['audio']['final']:.1%} (avg: {modality_analysis['audio']['average']:.1%})")

def create_scenario_visualizations(scenario: str, results: Dict):
    """Create visualizations for the scenario."""
    
    # Set up the plot style
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(f'{scenario.replace("_", " ").title()} Analysis', fontsize=16, fontweight='bold')
    
    # Extract data
    confidence_results = results['confidence_results']
    video_results = results['video_results']
    audio_results = results['audio_results']
    
    # 1. Overall confidence over time
    overall_confidences = [r.get('overall_confidence', 0.0) for r in confidence_results]
    axes[0, 0].plot(overall_confidences, color='#1f77b4', linewidth=2)
    axes[0, 0].set_title('Overall Confidence Over Time')
    axes[0, 0].set_xlabel('Frame')
    axes[0, 0].set_ylabel('Confidence Score')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Video vs Audio confidence
    video_confidences = [classifier.confidence_assessor._calculate_video_confidence(r) for r in video_results]
    audio_confidences = [classifier.confidence_assessor._calculate_audio_confidence(r) for r in audio_results]
    
    axes[0, 1].plot(video_confidences, label='Video', color='#ff7f0e', linewidth=2)
    axes[0, 1].plot(audio_confidences, label='Audio', color='#2ca02c', linewidth=2)
    axes[0, 1].set_title('Video vs Audio Confidence')
    axes[0, 1].set_xlabel('Frame')
    axes[0, 1].set_ylabel('Confidence Score')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Video indicators breakdown
    video_indicators = ['eye_contact', 'facial_expression', 'head_movement', 'posture', 'smile_intensity']
    video_data = {indicator: [r[indicator] for r in video_results] for indicator in video_indicators}
    
    for indicator in video_indicators:
        axes[1, 0].plot(video_data[indicator], label=indicator.replace('_', ' ').title(), alpha=0.7)
    
    axes[1, 0].set_title('Video Indicators Breakdown')
    axes[1, 0].set_xlabel('Frame')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Audio indicators breakdown
    audio_indicators = ['speech_rate', 'pitch_stability', 'volume_consistency', 'prosody', 'clarity', 'energy']
    audio_data = {indicator: [r[indicator] for r in audio_results] for indicator in audio_indicators}
    
    for indicator in audio_indicators:
        axes[1, 1].plot(audio_data[indicator], label=indicator.replace('_', ' ').title(), alpha=0.7)
    
    axes[1, 1].set_title('Audio Indicators Breakdown')
    axes[1, 1].set_xlabel('Frame')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save the plot
    output_path = f"demo_{scenario}_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   📈 Visualization saved: {output_path}")
    
    plt.close()

def create_comparison_visualization():
    """Create a comparison visualization of all scenarios."""
    
    scenarios = ["confident_speaker", "nervous_speaker", "mixed_confidence", "improving_speaker"]
    scenario_results = {}
    
    # Run all scenarios
    classifier = EmotionClassifier()
    
    for scenario in scenarios:
        video_data, audio_data = generate_scenario_data(scenario)
        results = simulate_analysis(classifier, video_data, audio_data)
        scenario_results[scenario] = results
    
    # Create comparison plot
    plt.figure(figsize=(12, 8))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, scenario in enumerate(scenarios):
        confidence_results = scenario_results[scenario]['confidence_results']
        overall_confidences = [r.get('overall_confidence', 0.0) for r in confidence_results]
        
        plt.plot(overall_confidences, 
                label=scenario.replace('_', ' ').title(), 
                color=colors[i], 
                linewidth=2,
                alpha=0.8)
    
    plt.title('Confidence Comparison Across Scenarios', fontsize=16, fontweight='bold')
    plt.xlabel('Frame')
    plt.ylabel('Overall Confidence Score')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save comparison plot
    plt.savefig('demo_scenario_comparison.png', dpi=300, bbox_inches='tight')
    print("   📊 Comparison visualization saved: demo_scenario_comparison.png")
    
    plt.close()

if __name__ == "__main__":
    # Set random seed for reproducible results
    np.random.seed(42)
    
    print("🚀 Starting Emotion Classifier Demo...")
    
    # Run individual scenario demos
    run_demo()
    
    # Create comparison visualization
    print("\n📊 Creating comparison visualization...")
    create_comparison_visualization()
    
    print("\n🎉 Demo completed! Check the generated PNG files for visualizations.") 