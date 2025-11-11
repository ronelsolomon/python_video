"""
Production-Ready Video Stylization Pipeline
Converts videos to illustrated/animated style similar to the reference image
"""

import os
import subprocess
from pathlib import Path
from typing import List, Tuple, Optional
import json
import torch
from PIL import Image
import numpy as np
from tqdm import tqdm
from style_transfer import StyleTransfer

# Core dependencies
try:
    import cv2
    from scenedetect import detect, ContentDetector, AdaptiveDetector
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Install with: pip install opencv-python scenedetect[opencv]")


class VideoStylizer:
    """
    End-to-end video stylization pipeline with scene detection and batch processing
    """
    
    def __init__(self, style_image_path: str = None, device: str = None):
        """
        Initialize the video stylizer with a style transfer model.
        
        Args:
            style_image_path: Path to the style image
            device: Device to run the model on ('cuda' or 'cpu')
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 Initializing style transfer on {self.device}...")
        self.style_transfer = StyleTransfer(device=self.device)
        self.style_image_path = style_image_path
        
    def detect_scenes(self, video_path: str, threshold: float = 27.0) -> List[Tuple[float, float]]:
        """
        Detect scene boundaries in video
        
        Args:
            video_path: Path to input video
            threshold: Detection sensitivity (lower = more scenes)
            
        Returns:
            List of (start_time, end_time) tuples in seconds
        """
        print(f"🎬 Detecting scenes in {video_path}...")
        scene_list = detect(video_path, ContentDetector(threshold=threshold))
        
        scenes = [(scene[0].get_seconds(), scene[1].get_seconds()) 
                  for scene in scene_list]
        
        print(f"✅ Found {len(scenes)} scenes")
        return scenes
    
    def extract_frames(
        self,
        video_path: str,
        output_dir: str,
        fps: Optional[int] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
        max_width: Optional[int] = 1920,
        max_height: Optional[int] = 1080
    ) -> List[str]:
        """
        Extract frames from video using ffmpeg
        
        Args:
            video_path: Input video path
            output_dir: Directory to save frames
            fps: Target FPS (None = original)
            start_time: Start time in seconds
            end_time: End time in seconds
            
        Returns:
            List of extracted frame paths
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Build ffmpeg command
        cmd = ["ffmpeg", "-i", video_path]
        
        if start_time is not None:
            cmd.extend(["-ss", str(start_time)])
        if end_time is not None:
            cmd.extend(["-to", str(end_time)])
        # Build video filter chain
        vf = []
        if fps is not None:
            vf.append(f"fps={fps}")
            
        # Add resize if needed
        if max_width and max_height:
            vf.append(f"scale=w=min(iw\,{max_width}):h=min(ih\,{max_height}):force_original_aspect_ratio=decrease")
        
        if vf:
            cmd.extend(["-vf", ",".join(vf)])
            
        cmd.extend([
            "-qscale:v", "2",  # High quality
            f"{output_dir}/frame_%06d.png"
        ])
        
        print(f"📸 Extracting frames from {video_path}...")
        print(f"Running command: {' '.join(cmd)}")
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                print(f"❌ Error extracting frames (code {result.returncode}):")
                print(f"STDERR: {result.stderr}")
                print(f"STDOUT: {result.stdout}")
                raise RuntimeError(f"Failed to extract frames: {result.stderr}")
                
            frames = sorted(Path(output_dir).glob("frame_*.png"))
            print(f"✅ Extracted {len(frames)} frames to {output_dir}")
            
            if not frames:
                print("⚠️  No frames were extracted. Possible issues:")
                print("  1. The input video might be corrupted or in an unsupported format")
                print("  2. The specified time range might be invalid")
                print("  3. The video might be too short")
                
            return [str(f) for f in frames]
            
        except Exception as e:
            print(f"❌ Error during frame extraction: {str(e)}")
            # Check if any frames were partially extracted
            frames = sorted(Path(output_dir).glob("frame_*.png"))
            if frames:
                print(f"⚠️  Partial extraction: found {len(frames)} frames")
                return [str(f) for f in frames]
            raise
    
    def stylize_frame(
        self, 
        image_path: str, 
        style_path: str = None,
        output_path: str = None,
        num_steps: int = 100,
        content_weight: float = 1,
        style_weight: float = 1e6
    ) -> str:
        """
        Stylize a single frame using neural style transfer.
        
        Args:
            image_path: Path to the content image
            style_path: Path to the style image (uses self.style_image_path if None)
            output_path: Path to save the stylized image
            num_steps: Number of optimization steps
            content_weight: Weight for content preservation
            style_weight: Weight for style transfer
            
        Returns:
            Path to the saved stylized image
        """
        if style_path is None:
            if self.style_image_path is None:
                raise ValueError("No style image provided")
            style_path = self.style_image_path
            
        if output_path is None:
            output_path = image_path.replace('.png', '_stylized.png')
            
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        
        # Apply style transfer
        self.style_transfer.transfer_style(
            content_path=image_path,
            style_path=style_path,
            output_path=output_path,
            num_steps=num_steps,
            content_weight=content_weight,
            style_weight=style_weight
        )
        
        return output_path
    
    def batch_stylize_scene(
        self, 
        frame_paths: List[str], 
        output_dir: str, 
        style_path: str = None,
        max_frames: Optional[int] = None,
        **kwargs
    ) -> List[str]:
        """
        Stylize a batch of frames using style transfer.
        
        Args:
            frame_paths: List of input frame paths
            output_dir: Directory to save stylized frames
            style_path: Path to style image (uses self.style_image_path if None)
            max_frames: Maximum number of frames to process (None for all)
            
        Returns:
            List of paths to stylized frames
        """
        os.makedirs(output_dir, exist_ok=True)
        frame_paths = frame_paths[:max_frames] if max_frames else frame_paths
        stylized_paths = []
        
        print(f"🎨 Stylizing {len(frame_paths)} frames...")
        for i, frame_path in enumerate(tqdm(frame_paths, desc="Stylizing frames")):
            output_path = os.path.join(output_dir, f"stylized_{os.path.basename(frame_path)}")
            
            try:
                # Skip if already processed
                if os.path.exists(output_path):
                    stylized_paths.append(output_path)
                    continue
                    
                # Process frame
                self.stylize_frame(
                    image_path=frame_path,
                    style_path=style_path,
                    output_path=output_path,
                    **kwargs
                )
                stylized_paths.append(output_path)
                
            except Exception as e:
                print(f"⚠️  Error processing frame {frame_path}: {str(e)}")
                if os.path.exists(output_path):
                    os.remove(output_path)
                
        return stylized_paths
    
    def reassemble_video(
        self,
        frames_dir: str,
        output_path: str,
        fps: int = 30,
        audio_source: Optional[str] = None
    ) -> None:
        """
        Reassemble frames into video with optional audio
        
        Args:
            frames_dir: Directory containing frames
            output_path: Output video path
            fps: Frames per second
            audio_source: Optional audio source file
        """
        print(f"\n🎞️  Reassembling video from {frames_dir}...")
        
        # Get list of frame files
        frame_files = sorted(Path(frames_dir).glob("stylized_*.png"))
        if not frame_files:
            raise FileNotFoundError(f"No stylized frames found in {frames_dir}")
            
        print(f"Found {len(frame_files)} frames to process")
        
        # Create a temporary directory for ordered frames
        temp_dir = Path(frames_dir) / "ordered_frames"
        temp_dir.mkdir(exist_ok=True, parents=True)
        
        # Clear any existing files in the temp directory
        for f in temp_dir.glob("*"):
            try:
                f.unlink()
            except:
                pass
        
        # Create a file list for FFmpeg
        file_list = temp_dir / "file_list.txt"
        with open(file_list, 'w') as f:
            # Sort frames numerically by their frame number
            for i, frame in enumerate(sorted(frame_files, key=lambda x: int(x.stem.split('_')[-1]))):
                # Copy files instead of symlinks for better compatibility
                src = Path(frame).resolve()
                dst = temp_dir / f"frame_{i:06d}.png"
                
                # Copy the file
                import shutil
                shutil.copy2(src, dst)
                
                # Write the file path to the list
                f.write(f"file '{dst}'\n")
                
                # Print progress every 10 frames
                if i % 10 == 0:
                    print(f"Prepared {i+1}/{len(frame_files)} frames...")
        
        # Create ffmpeg command using concat demuxer
        cmd = [
            "ffmpeg",
            "-y",  # Overwrite output file if it exists
            "-f", "concat",
            "-safe", "0",
            "-r", str(fps),
            "-i", str(file_list),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "18"  # Lower is better quality, 18-28 is a good range
        ]
        
        # Add audio if specified
        if audio_source and os.path.exists(audio_source):
            cmd.extend([
                "-i", audio_source,
                "-c:a", "aac",
                "-map", "0:v:0",
                "-map", "1:a:0?",  # Optional audio stream
                "-shortest"
            ])
        
        cmd.append(output_path)
        
        # Print the command for debugging
        print("\nRunning command:")
        print(" ".join(f'"{arg}"' if ' ' in str(arg) else str(arg) for arg in cmd))
        
        # Run the command
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print("\n❌ FFmpeg error:")
                print(f"Exit code: {result.returncode}")
                print("Error output:")
                print(result.stderr)
                raise subprocess.CalledProcessError(result.returncode, cmd, result.stdout, result.stderr)
                
            print(f"\n✅ Video saved to {output_path}")
            
        except subprocess.CalledProcessError as e:
            print("\n❌ Error during video assembly:")
            print(f"Command: {e.cmd}")
            print(f"Exit code: {e.returncode}")
            if e.stdout:
                print("\nSTDOUT:")
                print(e.stdout)
            if e.stderr:
                print("\nSTDERR:")
                print(e.stderr)
            
            # Check if any frames were found
            frame_count = len(frame_files)
            print(f"\nFound {frame_count} stylized frames in {frames_dir}")
            if frame_count == 0:
                print("\nPossible issues:")
                print("1. Style transfer failed to process any frames")
                print("2. Frames are in a different directory")
                print("3. Frame naming pattern doesn't match 'stylized_*.png'")
                print("\nAvailable files in directory:")
                for f in Path(frames_dir).glob("*"):
                    print(f"- {f.name}")
            
            # Reraise the error to stop execution
            raise
    
    def process_video(
        self,
        input_video: str,
        output_video: str,
        style_image: str = None,
        work_dir: str = "./work",
        fps: int = 12,
        max_frames: Optional[int] = None,  # Process all frames by default
        max_width: int = 512,
        max_height: int = 512,
        num_steps: int = 50,
        content_weight: float = 1,
        style_weight: float = 1e5,
        batch_size: int = 1  # Process frames one at a time to save memory
    ) -> None:
        """
        Process video with style transfer
        
        Args:
            input_video: Path to input video file
            output_video: Path to save output video
            style_image: Path to style image
            work_dir: Working directory for temporary files
            fps: Frames per second for output video
            max_frames: Maximum number of frames to process (None for all)
            max_width: Maximum width of processed frames
            max_height: Maximum height of processed frames
            num_steps: Number of optimization steps per frame
            content_weight: Weight for content preservation
            style_weight: Weight for style transfer
            batch_size: Number of frames to process in each batch
        """
        work_path = Path(work_dir)
        work_path.mkdir(exist_ok=True)
        
        print("\n" + "="*60)
        print("🎬 VIDEO STYLIZATION PIPELINE")
        print("="*60 + "\n")
        
        all_stylized = []
        
        print("\n🔄 Processing video as a single scene...")
        frames_dir = work_path / "frames"
        stylized_dir = work_path / "stylized"
        
        # Extract frames
        print(f"\n📽️  Extracting frames from {input_video}...")
        frames = self.extract_frames(
            input_video, 
            str(frames_dir),
            fps=fps,
            max_width=max_width,
            max_height=max_height
        )
        
        if not frames:
            raise RuntimeError("No frames were extracted from the video. Please check the video file and try again.")
            
        print(f"✅ Extracted {len(frames)} frames")
        
        # Create output directory if it doesn't exist
        stylized_dir.mkdir(parents=True, exist_ok=True)
        
        # Process frames in batches to save memory
        print("\n🎨 Stylizing frames...")
        try:
            # Process frames in batches
            all_stylized = []
            total_frames = len(frames) if max_frames is None else min(len(frames), max_frames)
            
            for i in range(0, total_frames, batch_size):
                batch = frames[i:i + batch_size]
                print(f"\nProcessing batch {i//batch_size + 1}/{(total_frames + batch_size - 1) // batch_size}")
                
                # Process current batch
                batch_stylized = self.batch_stylize_scene(
                    batch,
                    str(stylized_dir),
                    style_path=str(Path(style_image or self.style_image_path).resolve()),
                    max_frames=len(batch),  # Process all frames in this batch
                    num_steps=num_steps,
                    content_weight=content_weight,
                    style_weight=style_weight
                )
                
                all_stylized.extend(batch_stylized)
                
                # Clear CUDA cache if using GPU
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            if not all_stylized:
                raise RuntimeError("No frames were stylized. Please check the error messages above for details.")
            
            # Reassemble with audio
            print("\n🎞️  All frames processed. Reassembling video...")
            self.reassemble_video(
                str(stylized_dir),
                output_video,
                fps=fps,
                audio_source=input_video
            )
            
        except Exception as e:
            print(f"\n❌ Error during video processing: {str(e)}")
            print("\nTroubleshooting tips:")
            print("1. Make sure the style image exists and is accessible")
            print("2. Check that you have enough disk space")
            print("3. Try reducing max_frames or image dimensions")
            print("4. Check the work directory for partial output")
            raise
        
        print("\n" + "="*60)
        print("✨ PIPELINE COMPLETE!")
        print("="*60)
        print(f"📹 Output: {output_video}")


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Example usage
    INPUT_VIDEO = "neard.mov"
    OUTPUT_VIDEO = "stylized_output.mp4"
    
    # Path to style image
    STYLE_IMAGE = "oil_painting_style.jpeg"  # Make sure to save your style image with this name
    
    # Initialize the stylizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Initialize with style image
    stylizer = VideoStylizer(style_image_path=STYLE_IMAGE, device=device)
    
    # Process video with style transfer
    stylizer.process_video(
        input_video=INPUT_VIDEO,
        output_video=OUTPUT_VIDEO,
        style_image=STYLE_IMAGE,
        fps=12,  # Lower FPS for faster processing
        max_frames=None,  # Start with 10 frames for testing
        num_steps=100,  # More steps = better quality but slower
        content_weight=1,
        style_weight=1e6
    )
    
    print("\n🎉 Done! Check your stylized video.")