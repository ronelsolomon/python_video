"""
Script to process videos with Disney style transfer
"""
from video_stylizer import VideoStylizer
import torch

def main():
    # Input and output paths
    INPUT_VIDEO = "neard.mov"  # Update this to your input video
    OUTPUT_VIDEO = "disney_style_output.mp4"
    
    # Path to Disney style image
    DISNEY_STYLE_IMAGE = "disney.png"
    
    # Initialize the stylizer with the Disney style image
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")
    
    print("🎨 Initializing Disney style transfer...")
    stylizer = VideoStylizer(style_image_path=DISNEY_STYLE_IMAGE, device=device)
    
    # Process video with Disney style
    print("✨ Starting video stylization...")
    stylizer.process_video(
        input_video=INPUT_VIDEO,
        output_video=OUTPUT_VIDEO,
        style_image=DISNEY_STYLE_IMAGE,
        work_dir="./disney_work",  # Separate working directory
        fps=12,                    # Lower FPS for faster processing
        max_frames=None,           # Process all frames
        max_width=1024,            # Adjust based on your needs
        max_height=1024,           # Adjust based on your needs
        num_steps=100,             # More steps = better quality but slower
        content_weight=1,          # Balance between content and style
        style_weight=1e6,          # Higher = more stylized
        batch_size=1               # Process one frame at a time to save memory
    )
    
    print(f"\n🎉 Disney style transfer complete! Check out: {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()
