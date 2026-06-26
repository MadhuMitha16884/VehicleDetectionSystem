# Import OpenCV library for video processing
import cv2

# Import YOLO model from Ultralytics
from ultralytics import YOLO


# -------------------------------
# STEP 1 : Load the YOLOv8 Model
# -------------------------------

print("Loading YOLOv8 Model...")

# Load the pretrained YOLOv8 Nano model
model = YOLO("models/yolov8n.pt")


# -------------------------------
# STEP 2 : Open the Video
# -------------------------------

video_path = "videos/traffic.mp4"

cap = cv2.VideoCapture(video_path)

# Check whether the video opened successfully
if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()


# -------------------------------
# STEP 3 : Create Output Video
# -------------------------------

# Read video properties

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fps = cap.get(cv2.CAP_PROP_FPS)

# Save processed video

out = cv2.VideoWriter(
    "output/processed_video.mp4",
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

print("Processing Started...")
print("Press 'q' to Exit")


# -------------------------------
# STEP 4 : Read Each Frame
# -------------------------------

while True:

    success, frame = cap.read()

    # Stop if video ends

    if not success:
        break


    # -------------------------------
    # STEP 5 : Detect Vehicles
    # -------------------------------

    results = model.track(
        frame,
        persist=True,
        classes=[2,3,5,7],
        verbose=False
    )


    # -------------------------------
    # STEP 6 : Draw Bounding Boxes
    # -------------------------------

    frame = results[0].plot()


    # -------------------------------
    # STEP 7 : Count Vehicles
    # -------------------------------

    vehicle_count = 0

    if results[0].boxes is not None:
        vehicle_count = len(results[0].boxes)


    # -------------------------------
    # STEP 8 : Display Count
    # -------------------------------

    cv2.putText(
        frame,
        f"Vehicles : {vehicle_count}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )


    # -------------------------------
    # STEP 9 : Save Output Video
    # -------------------------------

    out.write(frame)


    # -------------------------------
    # STEP 10 : Show Window
    # -------------------------------

    cv2.imshow("Vehicle Detection and Counting System", frame)


    # -------------------------------
    # STEP 11 : Exit
    # -------------------------------

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# -------------------------------
# STEP 12 : Release Resources
# -------------------------------

cap.release()

out.release()

cv2.destroyAllWindows()

print("Processing Completed.")
print("Output saved in output/processed_video.mp4")