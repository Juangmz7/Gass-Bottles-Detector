

# use short or long version of the video files
SHORT_VIDEO = True # For testing with shorter video segments

SKIP_FRAMES = 0  # Number of frames to skip for faster processing

















VIDEO_DIR = "long version"
if SHORT_VIDEO:
    VIDEO_DIR = "short version"

VIDEO_PATHS = [
    f"output_video/{VIDEO_DIR}/cam1.mp4",
    f"output_video/{VIDEO_DIR}/cam2.mp4",
    f"output_video/{VIDEO_DIR}/cam3.mp4",
]
