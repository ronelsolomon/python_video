"""
Comprehensive Style Transfer Options
Choose from various artistic styles with optimized parameters
"""
from video_stylizer import VideoStylizer
import torch
import os
from pathlib import Path

class StyleTransferOptions:
    """Predefined style transfer presets"""
    
    STYLES = {
        # Oil Painting Styles
        "van_gogh": {
            "style_image": "styles/van_gogh.jpg",
            "style_weight": 1e5,
            "content_weight": 1,
            "num_steps": 150,
            "description": "Van Gogh's expressive brushstrokes and vibrant colors"
        },
        "watercolor": {
            "style_image": "styles/watercolor.jpg",
            "style_weight": 8e4,
            "content_weight": 1.5,
            "num_steps": 100,
            "description": "Soft, flowing watercolor painting effect"
        },
        
        # Artist Styles
        "picasso": {
            "style_image": "styles/picasso.jpg",
            "style_weight": 1.2e5,
            "content_weight": 1,
            "num_steps": 120,
            "description": "Cubist style with geometric forms"
        },
        "monet": {
            "style_image": "styles/monet.jpg",
            "style_weight": 9e4,
            "content_weight": 1.2,
            "num_steps": 130,
            "description": "Impressionist brushwork with light effects"
        },
        
        # Drawing Styles
        "pencil_sketch": {
            "style_image": "styles/pencil.jpg",
            "style_weight": 5e4,
            "content_weight": 2,
            "num_steps": 80,
            "description": "Clean pencil sketch with visible strokes"
        },
        "ink_drawing": {
            "style_image": "styles/ink.jpg",
            "style_weight": 7e4,
            "content_weight": 1.8,
            "num_steps": 90,
            "description": "High-contrast ink drawing style"
        },
        
        # Modern Digital
        "pixel_art": {
            "style_image": "styles/pixel_art.jpg",
            "style_weight": 1e5,
            "content_weight": 1.5,
            "num_steps": 70,
            "description": "8-bit/16-bit pixel art style"
        },
        "low_poly": {
            "style_image": "styles/low_poly.jpg",
            "style_weight": 1.1e5,
            "content_weight": 1.3,
            "num_steps": 100,
            "description": "Geometric low-polygon style"
        },
        
        # Photographic
        "infrared": {
            "style_image": "styles/infrared.jpg",
            "style_weight": 6e4,
            "content_weight": 1.7,
            "num_steps": 60,
            "description": "Dreamy infrared photography effect"
        },
        "vintage": {
            "style_image": "styles/vintage.jpg",
            "style_weight": 5e4,
            "content_weight": 1.5,
            "num_steps": 80,
            "description": "Vintage photo with film grain"
        }
    }

def process_video_with_style(input_video, style_name, output_dir="output"):
    """Process video with selected style"""
    if style_name not in StyleTransferOptions.STYLES:
        print(f"❌ Style '{style_name}' not found. Available styles:")
        for style in StyleTransferOptions.STYLES:
            print(f"- {style}: {StyleTransferOptions.STYLES[style]['description']}")
        return
    
    style = StyleTransferOptions.STYLES[style_name]
    
    # Create output directory
    output_path = Path(output_dir) / f"{style_name}_output.mp4"
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Using device: {device}")
    
    # Initialize and process
    print(f"\n🎨 Applying {style_name} style...")
    print(f"📝 {style['description']}")
    
    try:
        stylizer = VideoStylizer(style_image_path=style['style_image'], device=device)
        stylizer.process_video(
            input_video=input_video,
            output_video=str(output_path),
            style_image=style['style_image'],
            work_dir=f"./work_{style_name}",
            fps=12,
            max_frames=None,  # Process all frames
            max_width=768,
            max_height=768,
            num_steps=style['num_steps'],
            content_weight=style['content_weight'],
            style_weight=style['style_weight']
        )
        print(f"\n✅ Style transfer complete! Output saved to: {output_path}")
    except Exception as e:
        print(f"\n❌ Error during processing: {str(e)}")
        print("💡 Make sure the style image exists at the specified path")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Apply artistic styles to videos')
    parser.add_argument('input_video', help='Path to input video file')
    parser.add_argument('--style', required=True, 
                      help='Style to apply (van_gogh, watercolor, picasso, etc.)')
    parser.add_argument('--output_dir', default='output', 
                      help='Directory to save output video')
    
    args = parser.parse_args()
    
    # List available styles if requested
    if args.style.lower() == 'list':
        print("\n🎨 Available styles:")
        for style_name, style_info in StyleTransferOptions.STYLES.items():
            print(f"\n{style_name.upper()}:")
            print(f"  {style_info['description']}")
            print(f"  Style weight: {style_info['style_weight']:.0e}")
            print(f"  Content weight: {style_info['content_weight']}")
            print(f"  Steps: {style_info['num_steps']}")
    else:
        process_video_with_style(args.input_video, args.style, args.output_dir)
