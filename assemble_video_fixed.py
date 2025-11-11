import os
import shutil
import subprocess
from pathlib import Path

def main():
    # Configuration
    input_frames_dir = "work/stylized/ordered_frames"
    temp_dir = "temp_frames"
    output_video = "final_output.mp4"
    fps = 12
    
    # Create temp directory
    temp_path = Path(temp_dir)
    if temp_path.exists():
        shutil.rmtree(temp_path)
    temp_path.mkdir()
    
    print("Copying frames...")
    
    # Copy and rename frames to sequential numbers
    frame_files = sorted(Path(input_frames_dir).glob("frame_*.png"))
    for i, frame in enumerate(frame_files):
        dst = temp_path / f"frame_{i:06d}.png"
        shutil.copy2(frame, dst)
        if i % 10 == 0:
            print(f"Copied {i+1}/{len(frame_files)} frames...")
    
    print("\nAssembling video...")
    
    # FFmpeg command using image sequence pattern
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate", str(fps),
        "-i", f"{temp_dir}/frame_%06d.png",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-an",  # No audio for now
        output_video
    ]
    
    print("Running command:")
    print(" ".join(cmd))
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print("\n❌ FFmpeg error:")
            print(f"Exit code: {result.returncode}")
            if result.stderr:
                print("\nError output:")
                print(result.stderr)
        else:
            print(f"\n✅ Video saved to {output_video}")
            
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
    finally:
        # Clean up temp directory
        if temp_path.exists():
            shutil.rmtree(temp_path)
            print("Cleaned up temporary files.")

if __name__ == "__main__":
    print("Assembling video from frames...")
    main()
    print("Done!")
