""
Advanced Style Transfer with CLIP guidance for better Disney-style results
Combines reference image and text prompt for enhanced style control
"""
import torch
from torchvision import transforms
from PIL import Image
import os
from tqdm import tqdm
import numpy as np

# Check if we need to install required packages
try:
    from clip_interrogator import Config, Interrogator
    import open_clip
    from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
    from diffusers.utils import load_image
    import torchvision.transforms as T
except ImportError:
    print("Installing required packages...")
    import subprocess
    subprocess.run(["pip", "install", "clip-interrogator", "diffusers", "transformers", "accelerate", "ftfy", "open_clip_torch"])
    from clip_interrogator import Config, Interrogator
    import open_clip
    from diffusers import StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler
    from diffusers.utils import load_image
    import torchvision.transforms as T

class AdvancedStyleTransfer:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 Initializing Advanced Style Transfer on {self.device}...")
        
        # Initialize CLIP Interrogator for style analysis
        self.ci = Interrogator(Config(clip_model_name="ViT-L-14/openai"))
        
        # Initialize Stable Diffusion for style transfer
        model_id = "stabilityai/stable-diffusion-2-1"
        self.pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if 'cuda' in self.device else torch.float32,
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(self.device)
        self.pipe.safety_checker = None  # Disable safety checker for more artistic freedom
        
        # Default style prompt (can be overridden)
        self.style_prompt = "Disney Pixar style animation, vibrant colors, soft lighting, cartoon style, high quality, 4k"
    
    def analyze_style_image(self, style_image_path):
        """Analyze the style image and generate a style prompt"""
        print("🎨 Analyzing style image...")
        image = Image.open(style_image_path).convert('RGB')
        
        # Generate prompt from the style image
        style_description = self.ci.interrogate(image)
        
        # Combine with our base style prompt
        enhanced_prompt = f"{self.style_prompt}, {style_description}"
        print(f"📝 Generated style prompt: {enhanced_prompt}")
        return enhanced_prompt
    
    def transfer_style(self, content_image_path, style_image_path, output_path, **kwargs):
        """
        Apply style transfer using both reference image and text prompt
        """
        # Load and preprocess content image
        content_image = Image.open(content_image_path).convert('RGB')
        
        # Analyze style image and get enhanced prompt
        style_prompt = self.analyze_style_image(style_image_path)
        
        # Style transfer parameters
        strength = kwargs.get('strength', 0.7)  # Lower = more faithful to original
        guidance_scale = kwargs.get('guidance_scale', 7.5)  # Higher = more style
        num_inference_steps = kwargs.get('num_inference_steps', 50)
        
        print("✨ Applying style transfer...")
        with torch.inference_mode():
            result = self.pipe(
                prompt=style_prompt,
                image=content_image,
                strength=strength,
                guidance_scale=guidance_scale,
                num_inference_steps=num_inference_steps,
                negative_prompt="low quality, blurry, distorted, ugly, duplicate, morbid, mutilated, extra fingers, mutated hands, poorly drawn face, mutation, deformed, bad anatomy, bad proportions, extra limbs, extra fingers, extra arms, extra legs, malformed limbs, fused fingers, too many fingers, long neck, cross-eye, body out of frame, cut off, low contrast, underexposed, overexposed, bad art, beginner, amateur, distorted face"
            ).images[0]
        
        # Save the result
        result.save(output_path)
        print(f"✅ Style transfer complete! Saved to {output_path}")
        return output_path

# Example usage
if __name__ == "__main__":
    # Initialize the advanced style transfer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stylizer = AdvancedStyleTransfer(device=device)
    
    # Example usage
    content_image = "input.jpg"  # Your input image
    style_image = "disney.png"   # Your Disney style reference
    output_path = "output_stylized.png"
    
    if os.path.exists(content_image) and os.path.exists(style_image):
        stylizer.transfer_style(content_image, style_image, output_path)
    else:
        print(f"❌ Missing files. Please ensure both {content_image} and {style_image} exist.")
        print("💡 Tip: Place your input image in the same directory and name it 'input.jpg' or update the script.")
