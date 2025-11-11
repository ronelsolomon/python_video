"""
Enhanced Disney Style Transfer with optimized parameters for better cartoon/animation effects
"""
from video_stylizer import VideoStylizer
import torch

def main():
    # Input and output paths
    INPUT_VIDEO = "neard.mov"
    OUTPUT_VIDEO = "disney_style_enhanced.mp4"
    DISNEY_STYLE_IMAGE = "disney.png"
    
    # Initialize with GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")
    
    # Initialize the stylizer with the Disney style image
    print("🎨 Initializing enhanced Disney style transfer...")
    stylizer = VideoStylizer(style_image_path=DISNEY_STYLE_IMAGE, device=device)
    
    # Process video with enhanced Disney style settings
    print("✨ Starting enhanced video stylization...")
    stylizer.process_video(
        input_video=INPUT_VIDEO,
        output_video=OUTPUT_VIDEO,
        style_image=DISNEY_STYLE_IMAGE,
        work_dir="./disney_enhanced_work",  # Separate working directory
        fps=12,                    # Lower FPS for faster processing
        max_frames=None,           # Process all frames
        max_width=1024,            # Higher resolution for better detail
        max_height=1024,
        num_steps=200,             # More steps for better style application
        content_weight=1,          # Lower content weight to emphasize style more
        style_weight=2e6,          # Increased style weight for stronger effect
        batch_size=1
    )
    
    print(f"\n🎉 Enhanced Disney style transfer complete! Check out: {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()
