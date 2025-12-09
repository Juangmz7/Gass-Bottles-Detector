import sys
from scripts.settings import VIDEO_PATHS
from scripts.helpers import check_video_paths
from scripts.UI import MultiVideoPlayer, QApplication










def main():
    app = QApplication(sys.argv)
    check_video_paths(VIDEO_PATHS)
    player = MultiVideoPlayer(*VIDEO_PATHS)

    


    player.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
