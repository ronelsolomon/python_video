import os
import torch
from pathlib import Path
from video_stylizer import VideoStylizer

def main():
    # Configuration
    INPUT_VIDEO = "neard.mov"
    OUTPUT_VIDEO = "stylized_output.mp4"
    STYLE_IMAGE = "oil_painting_style.jpeg"
    
    # Set device (use CUDA if available)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create stylizer instance
    print("\n" + "="*60)
    print("🎨 INITIALIZING VIDEO STYLIZER")
    print("="*60)
    stylizer = VideoStylizer(style_image_path=STYLE_IMAGE, device=device)
    
    # Process video with optimized settings
    print("\n" + "="*60)
    print("🚀 STARTING VIDEO PROCESSING")
    print("="*60)
    
    stylizer.process_video(
        input_video=INPUT_VIDEO,
        output_video=OUTPUT_VIDEO,
        style_image=STYLE_IMAGE,
        work_dir="./work",
        fps=12,                 # Match original FPS
        max_frames=None,        # Process all frames
        max_width=512,          # Reduce resolution for faster processing
        max_height=512,         # Maintain aspect ratio
        num_steps=50,           # Fewer steps for faster processing
        content_weight=1,       # Standard content weight
        style_weight=1e5,       # Reduced style weight for more subtle effect
        batch_size=1            # Process one frame at a time to save memory
    )
    
    print("\n" + "="*60)
    print("✨ PROCESSING COMPLETE!")
    print("="*60)
    print(f"🎥 Output video saved to: {os.path.abspath(OUTPUT_VIDEO)}")

if __name__ == "__main__":
    main()
