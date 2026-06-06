import cv2
import os
from yt_dlp import YoutubeDL

def download_hd_clip():
    video_url = "https://www.youtube.com/watch?v=M9mKnmt0YaM"
    start_time = "00:20"
    end_time = "00:59"
    
    try:
        start_sec = int(start_time.split(':')[0]) * 60 + int(start_time.split(':')[1])
        end_sec = int(end_time.split(':')[0]) * 60 + int(end_time.split(':')[1])
    except Exception:
        print("❌ Error: Invalid time format!")
        return

    print("⏳ Fetching direct HD download links from YouTube...")
    
    # CHANGED: Requesting absolute best video + absolute best audio separately
    ydl_opts = {
        'format': 'bestvideo+bestaudio/best',  
        'quiet': True,
        'no_warnings': True
    }
    
    try:
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(video_url, download=False)
            
            # Extract video URL (and audio URL if they are split)
            if 'requested_formats' in info:
                video_url_direct = info['requested_formats'][0]['url']
            else:
                video_url_direct = info['url']
            
        print(f"🚀 Targeted HD clip duration: {start_sec}s to {end_sec}s.")
        print("📥 Streaming and cutting the video in high resolution...")
        
        cap = cv2.VideoCapture(video_url_direct)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"📺 Resolution Detected: {width}x{height} at {fps:.2f} FPS")
        
        start_frame = int(start_sec * fps)
        end_frame = int(end_sec * fps)
        
        output_filename = "test_video.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_filename, fourcc, fps, (width, height))
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        
        current_frame = start_frame
        while current_frame < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            
            out.write(frame)
            current_frame += 1
            
            progress = ((current_frame - start_frame) / (end_frame - start_frame)) * 100
            print(f"\r📥 Progress: {progress:.1f}%", end="")
            
        cap.release()
        out.release()
        print(f"\n\n✅ Success! HD Video saved as: '{output_filename}'")
        
    except Exception as e:
        print(f"\n❌ An error occurred during download: {e}")

if __name__ == "__main__":
    download_hd_clip()