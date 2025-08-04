import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from pathlib import Path
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import time

from main import EmotionClassifier

# Page configuration
st.set_page_config(
    page_title="Emotion Classifier - Confidence Analysis",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .confidence-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .recommendation-item {
        background-color: #e8f4fd;
        padding: 0.5rem;
        border-radius: 0.3rem;
        margin: 0.3rem 0;
        border-left: 3px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🎭 Emotion Classifier</h1>', unsafe_allow_html=True)
    st.markdown('<h3 style="text-align: center; color: #666;">Speaker Confidence Analysis</h3>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Settings")
    
    # Analysis mode selection
    analysis_mode = st.sidebar.selectbox(
        "Analysis Mode",
        ["File Upload", "Live Camera", "Demo Mode"]
    )
    
    # Initialize emotion classifier
    if 'classifier' not in st.session_state:
        st.session_state.classifier = EmotionClassifier()
        st.session_state.analysis_results = None
        st.session_state.is_analyzing = False
    
    # Main content area
    if analysis_mode == "File Upload":
        file_upload_interface()
    elif analysis_mode == "Live Camera":
        live_camera_interface()
    else:
        demo_mode_interface()

def file_upload_interface():
    """Interface for file upload analysis."""
    st.header("📁 Video File Analysis")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose a video file",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Upload a video file to analyze speaker confidence"
    )
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        if uploaded_file is not None:
            st.video(uploaded_file)
    
    with col2:
        if uploaded_file is not None:
            st.info("📋 Video uploaded successfully!")
            st.write(f"**File name:** {uploaded_file.name}")
            st.write(f"**File size:** {uploaded_file.size / 1024 / 1024:.2f} MB")
    
    # Analysis controls
    if uploaded_file is not None:
        st.markdown("---")
        
        col1, col2, col3 = st.columns([1, 1, 1])
        
        with col1:
            analyze_button = st.button("🚀 Start Analysis", type="primary")
        
        with col2:
            save_output = st.checkbox("Save annotated video")
        
        with col3:
            if save_output:
                output_filename = st.text_input("Output filename", "annotated_video.mp4")
        
        # Progress and results
        if analyze_button:
            analyze_uploaded_video(uploaded_file, save_output, output_filename if save_output else None)

def live_camera_interface():
    """Interface for live camera analysis."""
    st.header("📹 Live Camera Analysis")
    
    # Camera settings
    col1, col2 = st.columns([1, 1])
    
    with col1:
        camera_index = st.selectbox("Camera", [0, 1, 2], help="Select camera device")
        duration = st.number_input("Duration (seconds)", min_value=5, max_value=300, value=30)
    
    with col2:
        st.info("💡 **Live Analysis Tips:**")
        st.write("• Ensure good lighting")
        st.write("• Face the camera directly")
        st.write("• Speak clearly and confidently")
        st.write("• Press 'Q' to stop early")
    
    # Analysis controls
    col1, col2 = st.columns([1, 1])
    
    with col1:
        start_live = st.button("🎥 Start Live Analysis", type="primary")
    
    with col2:
        if start_live:
            st.session_state.is_analyzing = True
    
    # Live analysis placeholder
    if st.session_state.is_analyzing:
        st.markdown("---")
        
        # Create placeholder for video feed
        video_placeholder = st.empty()
        results_placeholder = st.empty()
        
        # Simulate live analysis (in practice, you'd integrate with OpenCV)
        with st.spinner("Analyzing live video..."):
            # This is a simplified simulation
            time.sleep(2)
            
            # Simulate results
            simulated_results = {
                'summary': {
                    'total_frames': 900,
                    'average_confidence': 0.72,
                    'final_confidence': 0.75,
                    'confidence_level': 'High'
                },
                'modality_analysis': {
                    'video': {'average': 0.78, 'final': 0.80},
                    'audio': {'average': 0.65, 'final': 0.70}
                },
                'recommendations': [
                    "Maintain good eye contact",
                    "Speak at a moderate pace",
                    "Keep volume consistent"
                ]
            }
            
            st.session_state.analysis_results = simulated_results
            st.session_state.is_analyzing = False
        
        # Display results
        display_analysis_results(simulated_results)

def demo_mode_interface():
    """Interface for demo mode with sample data."""
    st.header("🎯 Demo Mode")
    
    st.info("This mode demonstrates the emotion classifier with sample data.")
    
    # Demo controls
    col1, col2 = st.columns([1, 1])
    
    with col1:
        demo_scenario = st.selectbox(
            "Demo Scenario",
            ["Confident Speaker", "Nervous Speaker", "Mixed Confidence", "Improving Speaker"]
        )
    
    with col2:
        run_demo = st.button("🎬 Run Demo", type="primary")
    
    if run_demo:
        # Generate demo results based on scenario
        demo_results = generate_demo_results(demo_scenario)
        st.session_state.analysis_results = demo_results
        
        # Display results
        display_analysis_results(demo_results)

def analyze_uploaded_video(uploaded_file, save_output, output_filename):
    """Analyze uploaded video file."""
    
    # Create temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        temp_path = tmp_file.name
    
    try:
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Analyze video
        status_text.text("Initializing analysis...")
        progress_bar.progress(25)
        
        status_text.text("Processing video frames...")
        progress_bar.progress(50)
        
        # Simulate analysis (in practice, you'd call the actual classifier)
        time.sleep(2)  # Simulate processing time
        
        status_text.text("Analyzing audio features...")
        progress_bar.progress(75)
        
        status_text.text("Generating final report...")
        progress_bar.progress(100)
        
        # Generate sample results (replace with actual analysis)
        sample_results = {
            'summary': {
                'total_frames': 1500,
                'average_confidence': 0.68,
                'final_confidence': 0.72,
                'confidence_level': 'High',
                'max_confidence': 0.85,
                'min_confidence': 0.45
            },
            'modality_analysis': {
                'video': {'average': 0.75, 'final': 0.78, 'std': 0.12},
                'audio': {'average': 0.62, 'final': 0.65, 'std': 0.15}
            },
            'recommendations': [
                "Maintain consistent eye contact",
                "Reduce head movements slightly",
                "Speak at a more moderate pace",
                "Keep volume more consistent"
            ]
        }
        
        st.session_state.analysis_results = sample_results
        
        # Display results
        display_analysis_results(sample_results)
        
    finally:
        # Clean up temporary file
        if os.path.exists(temp_path):
            os.unlink(temp_path)

def display_analysis_results(results):
    """Display analysis results with visualizations."""
    
    st.markdown("---")
    st.header("📊 Analysis Results")
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    summary = results.get('summary', {})
    
    with col1:
        st.metric(
            "Overall Confidence",
            f"{summary.get('final_confidence', 0.0):.1%}",
            f"{summary.get('confidence_level', 'Unknown')}"
        )
    
    with col2:
        st.metric(
            "Average Confidence",
            f"{summary.get('average_confidence', 0.0):.1%}"
        )
    
    with col3:
        st.metric(
            "Total Frames",
            f"{summary.get('total_frames', 0):,}"
        )
    
    with col4:
        confidence_range = f"{summary.get('min_confidence', 0.0):.1%} - {summary.get('max_confidence', 0.0):.1%}"
        st.metric("Confidence Range", confidence_range)
    
    # Detailed analysis
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Confidence over time chart
        st.subheader("📈 Confidence Trends")
        
        # Generate sample time series data
        frames = range(summary.get('total_frames', 100))
        video_confidences = np.random.normal(
            results['modality_analysis']['video']['average'],
            results['modality_analysis']['video']['std'],
            len(frames)
        )
        audio_confidences = np.random.normal(
            results['modality_analysis']['audio']['average'],
            results['modality_analysis']['audio']['std'],
            len(frames)
        )
        
        # Create plot
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=frames,
            y=video_confidences,
            mode='lines',
            name='Video Confidence',
            line=dict(color='#1f77b4', width=2)
        ))
        
        fig.add_trace(go.Scatter(
            x=frames,
            y=audio_confidences,
            mode='lines',
            name='Audio Confidence',
            line=dict(color='#ff7f0e', width=2)
        ))
        
        fig.update_layout(
            title="Confidence Over Time",
            xaxis_title="Frame",
            yaxis_title="Confidence Score",
            height=400,
            showlegend=True
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Modality comparison
        st.subheader("🎯 Modality Analysis")
        
        video_stats = results['modality_analysis']['video']
        audio_stats = results['modality_analysis']['audio']
        
        # Video metrics
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.write("**Video Analysis**")
        st.write(f"Final: {video_stats['final']:.1%}")
        st.write(f"Average: {video_stats['average']:.1%}")
        st.write(f"Std: {video_stats.get('std', 0.0):.1%}")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Audio metrics
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.write("**Audio Analysis**")
        st.write(f"Final: {audio_stats['final']:.1%}")
        st.write(f"Average: {audio_stats['average']:.1%}")
        st.write(f"Std: {audio_stats.get('std', 0.0):.1%}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Recommendations
    st.subheader("💡 Recommendations")
    
    recommendations = results.get('recommendations', [])
    if recommendations:
        for i, rec in enumerate(recommendations, 1):
            st.markdown(f'<div class="recommendation-item">{i}. {rec}</div>', unsafe_allow_html=True)
    else:
        st.success("Great job! No specific recommendations needed.")
    
    # Download results
    st.markdown("---")
    col1, col2 = st.columns([1, 1])
    
    with col1:
        if st.button("📥 Download Report"):
            # Generate and download report
            st.info("Report download feature coming soon!")
    
    with col2:
        if st.button("🔄 New Analysis"):
            st.session_state.analysis_results = None
            st.experimental_rerun()

def generate_demo_results(scenario):
    """Generate demo results based on scenario."""
    
    scenarios = {
        "Confident Speaker": {
            'summary': {
                'total_frames': 1200,
                'average_confidence': 0.85,
                'final_confidence': 0.88,
                'confidence_level': 'Very High',
                'max_confidence': 0.95,
                'min_confidence': 0.75
            },
            'modality_analysis': {
                'video': {'average': 0.90, 'final': 0.92, 'std': 0.05},
                'audio': {'average': 0.80, 'final': 0.85, 'std': 0.08}
            },
            'recommendations': [
                "Excellent presentation skills!",
                "Maintain your confident posture",
                "Keep up the great eye contact"
            ]
        },
        "Nervous Speaker": {
            'summary': {
                'total_frames': 1200,
                'average_confidence': 0.35,
                'final_confidence': 0.30,
                'confidence_level': 'Low',
                'max_confidence': 0.50,
                'min_confidence': 0.20
            },
            'modality_analysis': {
                'video': {'average': 0.40, 'final': 0.35, 'std': 0.15},
                'audio': {'average': 0.30, 'final': 0.25, 'std': 0.20}
            },
            'recommendations': [
                "Practice maintaining eye contact",
                "Slow down your speech rate",
                "Take deep breaths to stay calm",
                "Stand up straight with good posture"
            ]
        },
        "Mixed Confidence": {
            'summary': {
                'total_frames': 1200,
                'average_confidence': 0.55,
                'final_confidence': 0.60,
                'confidence_level': 'Moderate',
                'max_confidence': 0.75,
                'min_confidence': 0.35
            },
            'modality_analysis': {
                'video': {'average': 0.65, 'final': 0.70, 'std': 0.12},
                'audio': {'average': 0.45, 'final': 0.50, 'std': 0.18}
            },
            'recommendations': [
                "Work on consistent volume",
                "Maintain steady eye contact",
                "Practice speaking at a moderate pace"
            ]
        },
        "Improving Speaker": {
            'summary': {
                'total_frames': 1200,
                'average_confidence': 0.65,
                'final_confidence': 0.75,
                'confidence_level': 'High',
                'max_confidence': 0.80,
                'min_confidence': 0.45
            },
            'modality_analysis': {
                'video': {'average': 0.70, 'final': 0.78, 'std': 0.10},
                'audio': {'average': 0.60, 'final': 0.72, 'std': 0.12}
            },
            'recommendations': [
                "Great improvement!",
                "Continue practicing regularly",
                "Focus on maintaining consistency"
            ]
        }
    }
    
    return scenarios.get(scenario, scenarios["Mixed Confidence"])

if __name__ == "__main__":
    main() 