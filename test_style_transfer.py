import os
from pathlib import Path
from style_transfer import StyleTransfer
from PIL import Image
import torch

def main():
    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path("test_output")
    output_dir.mkdir(exist_ok=True)
    
    # Initialize style transfer
    style_transfer = StyleTransfer(device=device)
    
    # Test image (use first frame from video)
    test_frame = "work/frames/frame_000001.png"
    if not os.path.exists(test_frame):
        print(f"Test frame not found at {test_frame}")
        print("Please run the main script first to extract frames.")
        return
    
    # Style image
    style_image = "oil_painting_style.jpeg"
    if not os.path.exists(style_image):
        print(f"Style image not found at {style_image}")
        return
    
    # Output path
    output_path = output_dir / "test_stylized.png"
    
    print("\n" + "="*60)
    print("🖼️  TESTING STYLE TRANSFER ON SINGLE FRAME")
    print("="*60)
    print(f"Content: {test_frame}")
    print(f"Style: {style_image}")
    print(f"Output: {output_path}")
    print("="*60 + "\n")
    
    # Run style transfer
    try:
        print("Starting style transfer...")
        result_path = style_transfer.transfer_style(
            content_path=test_frame,
            style_path=style_image,
            output_path=str(output_path),
            num_steps=50,  # Reduced for testing
            content_weight=1,
            style_weight=1e5
        )
        print(f"\n✅ Style transfer complete!")
        print(f"Output saved to: {result_path}")
        
        # Show the result if running in an interactive environment
        try:
            img = Image.open(result_path)
            img.show()
        except Exception as e:
            print(f"Could not display image: {e}")
            
    except Exception as e:
        print(f"\n❌ Error during style transfer: {str(e)}")
        raise

if __name__ == "__main__":
    main()
