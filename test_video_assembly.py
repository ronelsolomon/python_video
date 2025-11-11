import os
import subprocess
from pathlib import Path

def main():
    # Configuration
    frames_dir = "work/stylized"
    output_video = "test_output.mp4"
    fps = 12
    
    # Get list of frame files
    frame_files = sorted(Path(frames_dir).glob("stylized_*.png"))
    if not frame_files:
        print("❌ No stylized frames found!")
        return
        
    print(f"Found {len(frame_files)} frames to process")
    
    # Create output directory if it doesn't exist
    output_dir = Path("test_output")
    output_dir.mkdir(exist_ok=True)
    
    # Create a file list for FFmpeg
    file_list = output_dir / "file_list.txt"
    with open(file_list, 'w') as f:
        # Sort frames numerically by their frame number
        for i, frame in enumerate(sorted(frame_files, key=lambda x: int(x.stem.split('_')[-1]))):
            f.write(f"file '{frame.absolute()}'\n")
    
    # FFmpeg command
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "concat",
        "-safe", "0",
        "-r", str(fps),
        "-i", str(file_list),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-an",  # No audio for this test
        str(output_video)
    ]
    
    print("\nRunning FFmpeg command:")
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
            print(f"\n✅ Test video saved to {output_video}")
            
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")

if __name__ == "__main__":
    print("Testing video assembly...")
    main()
