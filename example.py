"""
Complete End-to-End Example: Video Stylization for Curify
Demonstrates full pipeline from video input to stylized output
"""

import os
from pathlib import Path
from video_stylizer import VideoStylizer


# ============================================================================
# Example 1: Basic Usage - Single Video Stylization
# ============================================================================

def example_basic():
    """Simple single-video stylization"""
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Single Video Stylization")
    print("="*70 + "\n")
    
    # Initialize stylizer
    stylizer = VideoStylizer(
        model_id="runwayml/stable-diffusion-v1-5"
    )
    
    # Define style (matching your Halloween reference image)
    style_prompt = """
    illustrated cartoon Halloween style, warm orange and teal colors,
    friendly characters in costumes, clean vector art style,
    smooth shading, professional digital illustration
    """
    
    # Process video
    stylizer.process_video(
        input_video="family_halloween.mp4",
        output_video="stylized_halloween.mp4",
        style_prompt=style_prompt,
        fps=24,
        scene_based=True
    )
    
    print("\n✅ Done! Check stylized_halloween.mp4")


# ============================================================================
# Example 2: Batch Processing Multiple Videos
# ============================================================================

def example_batch():
    """Process multiple videos with different styles"""
    print("\n" + "="*70)
    print("EXAMPLE 2: Batch Processing Multiple Videos")
    print("="*70 + "\n")
    
    stylizer = VideoStylizer()
    
    # Define different styles
    styles = {
        "halloween": """illustrated Halloween cartoon, warm colors, 
                       friendly characters, digital art""",
        
        "ghibli": """Studio Ghibli anime style, hand-drawn animation,
                     soft colors, whimsical atmosphere""",
        
        "pixar": """Pixar 3D animation style, vibrant colors,
                   expressive characters, professional CG""",
        
        "comic": """comic book illustration style, bold lines,
                   dynamic composition, vibrant colors"""
    }
    
    videos = [
        ("input1.mp4", "halloween"),
        ("input2.mp4", "ghibli"),
        ("input3.mp4", "pixar")
    ]
    
    for input_video, style_name in videos:
        if not os.path.exists(input_video):
            print(f"⚠️  Skipping {input_video} (not found)")
            continue
            
        print(f"\n🎬 Processing {input_video} with {style_name} style...")
        
        output_video = f"output_{style_name}_{Path(input_video).stem}.mp4"
        
        stylizer.process_video(
            input_video=input_video,
            output_video=output_video,
            style_prompt=styles[style_name],
            fps=24,
            scene_based=True
        )
    
    print("\n✅ Batch processing complete!")


# ============================================================================
# Example 3: With Custom LoRA
# ============================================================================

def example_with_lora():
    """Use a custom-trained LoRA for specific style"""
    print("\n" + "="*70)
    print("EXAMPLE 3: Using Custom LoRA")
    print("="*70 + "\n")
    
    # Initialize with LoRA
    stylizer = VideoStylizer(
        model_id="runwayml/stable-diffusion-v1-5",
        lora_path="./loras/halloween_style_v1.safetensors"
    )
    
    # Simpler prompt when using LoRA (trigger word included)
    style_prompt = "illustrated_halloween_style, trick or treating scene"
    
    stylizer.process_video(
        input_video="raw_footage.mp4",
        output_video="lora_stylized.mp4",
        style_prompt=style_prompt,
        fps=24
    )


# ============================================================================
# Example 4: Scene-by-Scene with Different Styles
# ============================================================================

def example_multi_style():
    """Apply different styles to different scenes"""
    print("\n" + "="*70)
    print("EXAMPLE 4: Multi-Style Video (Scene-Based)")
    print("="*70 + "\n")
    
    stylizer = VideoStylizer()
    
    # Detect scenes first
    scenes = stylizer.detect_scenes("long_video.mp4")
    print(f"Detected {len(scenes)} scenes")
    
    # Define style per scene
    scene_styles = [
        "spooky dark atmosphere, Halloween night",
        "friendly cheerful style, trick or treating",
        "magical glowing style, fantasy atmosphere"
    ]
    
    work_dir = Path("./work_multistyle")
    work_dir.mkdir(exist_ok=True)
    
    all_stylized_frames = []
    
    for i, (start, end) in enumerate(scenes):
        style = scene_styles[i % len(scene_styles)]  # Cycle styles
        
        print(f"\n🎨 Scene {i+1}: {start:.1f}s-{end:.1f}s")
        print(f"   Style: {style}")
        
        # Extract scene frames
        scene_dir = work_dir / f"scene_{i:03d}"
        frames = stylizer.extract_frames(
            "long_video.mp4",
            str(scene_dir),
            fps=24,
            start_time=start,
            end_time=end
        )
        
        # Stylize with scene-specific style
        stylized_dir = work_dir / f"stylized_{i:03d}"
        stylized = stylizer.batch_stylize_scene(
            frames,
            str(stylized_dir),
            prompt=style
        )
        
        all_stylized_frames.extend(stylized)
    
    # Reassemble all scenes
    stylizer.reassemble_video(
        str(work_dir / "stylized_000"),  # Use first scene dir
        "multi_style_output.mp4",
        fps=24,
        audio_source="long_video.mp4"
    )
    
    print("\n✅ Multi-style video complete!")


# ============================================================================
# Example 5: REST API Client
# ============================================================================

def example_api_client():
    """Use the FastAPI server for processing"""
    print("\n" + "="*70)
    print("EXAMPLE 5: REST API Client")
    print("="*70 + "\n")
    
    import requests
    import time
    
    # API endpoint (assuming server is running)
    API_URL = "http://localhost:8000"
    
    # Upload video for processing
    print("📤 Uploading video...")
    
    with open("input.mp4", "rb") as f:
        response = requests.post(
            f"{API_URL}/stylize",
            files={"video": f},
            data={
                "style_prompt": "illustrated Halloween cartoon style",
                "fps": 24,
                "scene_based": True,
                "strength": 0.75
            }
        )
    
    job_data = response.json()
    job_id = job_data["job_id"]
    
    print(f"✅ Job created: {job_id}")
    print(f"   Status: {job_data['status']}")
    
    # Poll for completion
    print("\n⏳ Waiting for completion...")
    
    while True:
        response = requests.get(f"{API_URL}/status/{job_id}")
        status = response.json()
        
        print(f"   Progress: {status['progress']:.1f}% - {status['message']}")
        
        if status["status"] == "completed":
            print("\n✅ Processing complete!")
            break
        elif status["status"] == "failed":
            print(f"\n❌ Processing failed: {status['message']}")
            return
        
        time.sleep(5)  # Check every 5 seconds
    
    # Download result
    print("📥 Downloading result...")
    
    response = requests.get(f"{API_URL}/download/{job_id}")
    
    with open("api_stylized_output.mp4", "wb") as f:
        f.write(response.content)
    
    print("✅ Downloaded to api_stylized_output.mp4")


# ============================================================================
# Example 6: Integration with Existing Pipeline
# ============================================================================

def example_curify_integration():
    """
    Example integration for Curify's modular pipeline
    Shows how to integrate with existing video processing workflows
    """
    print("\n" + "="*70)
    print("EXAMPLE 6: Curify Pipeline Integration")
    print("="*70 + "\n")
    
    class CurifyVideoPipeline:
        """Mock Curify pipeline with stylization module"""
        
        def __init__(self):
            self.stylizer = VideoStylizer()
            
        def preprocess(self, video_path: str) -> str:
            """Pre-processing steps (trimming, stabilization, etc.)"""
            print("🔧 Pre-processing video...")
            # Your existing preprocessing code here
            return video_path
        
        def apply_style(self, video_path: str, style_name: str) -> str:
            """Apply artistic style"""
            print(f"🎨 Applying {style_name} style...")
            
            style_prompts = {
                "illustrated": """illustrated cartoon style, vibrant colors,
                                 clean lines, digital art""",
                "anime": """anime style, hand-drawn animation,
                           expressive characters""",
                "realistic": """photorealistic, high detail, natural lighting"""
            }
            
            output_path = f"styled_{Path(video_path).stem}.mp4"
            
            self.stylizer.process_video(
                input_video=video_path,
                output_video=output_path,
                style_prompt=style_prompts.get(style_name, style_prompts["illustrated"]),
                fps=24
            )
            
            return output_path
        
        def postprocess(self, video_path: str) -> str:
            """Post-processing (color grading, effects, etc.)"""
            print("✨ Post-processing...")
            # Your existing postprocessing code here
            return video_path
        
        def run_full_pipeline(self, input_video: str, style: str = "illustrated"):
            """Run complete pipeline"""
            print(f"\n🚀 Starting Curify pipeline for {input_video}")
            
            # Step 1: Preprocess
            processed = self.preprocess(input_video)
            
            # Step 2: Apply style
            styled = self.apply_style(processed, style)
            
            # Step 3: Postprocess
            final = self.postprocess(styled)
            
            print(f"\n✅ Pipeline complete! Output: {final}")
            return final
    
    # Use the pipeline
    pipeline = CurifyVideoPipeline()
    pipeline.run_full_pipeline("raw_video.mp4", style="illustrated")


# ============================================================================
# Example 7: Performance Optimization
# ============================================================================

def example_optimized():
    """Optimized settings for different use cases"""
    print("\n" + "="*70)
    print("EXAMPLE 7: Performance Optimization")
    print("="*70 + "\n")
    
    stylizer = VideoStylizer()
    
    # Configuration for different scenarios
    configs = {
        "preview": {
            "fps": 12,
            "max_frames_per_scene": 24,  # ~2 seconds per scene
            "strength": 0.6,
            "num_inference_steps": 15,
            "description": "Fast preview (lower quality)"
        },
        
        "balanced": {
            "fps": 24,
            "max_frames_per_scene": None,
            "strength": 0.75,
            "num_inference_steps": 20,
            "description": "Balanced quality/speed"
        },
        
        "high_quality": {
            "fps": 30,
            "max_frames_per_scene": None,
            "strength": 0.8,
            "num_inference_steps": 30,
            "description": "Maximum quality (slower)"
        }
    }
    
    # Choose configuration
    mode = "balanced"
    config = configs[mode]
    
    print(f"📊 Mode: {mode}")
    print(f"   {config['description']}")
    print(f"   FPS: {config['fps']}")
    print(f"   Steps: {config['num_inference_steps']}\n")
    
    stylizer.process_video(
        input_video="test.mp4",
        output_video=f"optimized_{mode}.mp4",
        style_prompt="illustrated cartoon style",
        fps=config["fps"],
        max_frames_per_scene=config["max_frames_per_scene"]
    )


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║         Video Stylization Pipeline - Complete Examples       ║
    ║              Production-Ready Implementation                  ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    print("\nChoose an example to run:")
    print("1. Basic single video stylization")
    print("2. Batch processing multiple videos")
    print("3. Using custom LoRA")
    print("4. Multi-style (different styles per scene)")
    print("5. REST API client usage")
    print("6. Curify pipeline integration")
    print("7. Performance optimization modes")
    
    choice = input("\nEnter choice (1-7) or 'all' for demos: ").strip()
    
    examples = {
        "1": example_basic,
        "2": example_batch,
        "3": example_with_lora,
        "4": example_multi_style,
        "5": example_api_client,
        "6": example_curify_integration,
        "7": example_optimized
    }
    
    if choice == "all":
        # Run all examples (demo mode - won't actually process)
        for example in examples.values():
            try:
                example()
            except Exception as e:
                print(f"⚠️  Demo mode: {e}")
    elif choice in examples:
        examples[choice]()
    else:
        print("Invalid choice!")
    
    print("\n" + "="*70)
    print("🎉 Examples complete!")
    print("="*70)
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Download models or use HuggingFace auto-download")
    print("3. Prepare your input videos")
    print("4. Train custom LoRAs for your specific styles")
    print("5. Deploy via Docker or run locally")
    print("\nFor production use:")
    print("- Use GPU-enabled environment")
    print("- Consider model quantization for speed")
    print("- Implement caching for repeated styles")
    print("- Add progress callbacks for UX")
    print("- Set up monitoring and logging")