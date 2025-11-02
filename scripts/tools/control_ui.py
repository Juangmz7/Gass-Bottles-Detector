# scripts/tools/control_ui.py
import sys
import os

# --- Project root (one level above scripts/) ---
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Now imports will work
from scripts.tools.sync_video import main as run_sync
from scripts.tools.interactive_labeler import main as run_labeler
from scripts.train.extract_rois_for_classification import main as crop_images
from scripts.train.test_model import main as test_model



def main_menu():
    print("\n=== PlagueTank Control Panel ===")
    print("1. Run Sync Video / Tracker")
    print("2. Launch Interactive Labeler")
    print("3. Crop Images for Classifier")
    print("4. Test Classifier Performance")
    print("5. Exit")
    choice = input("Select an option: ")
    return choice


def main():
    while True:
        choice = main_menu()
        if choice == "1":
            print("[INFO] Running Sync Video / Tracker...")
            run_sync()
        elif choice == "2":
            print("[INFO] Launching Interactive Labeler...")
            run_labeler()
        elif choice == "3":
            print("[INFO] Cropping Images for Classifier...")
            crop_images()
        elif choice == "4":
            print("[INFO] Testing Classifier Performance...")
            test_model()
        elif choice == "5":
            print("[INFO] Exiting Control Panel.")
            break
        else:
            print("[WARN] Invalid selection, please choose 1-5.")


if __name__ == "__main__":
    main()
