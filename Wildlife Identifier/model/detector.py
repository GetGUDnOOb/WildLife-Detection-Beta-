from ultralytics import YOLO
import cv2

# 🔥 Load YOLO model
model = YOLO("model/my_model.pt")


# 🖼 IMAGE detection + DRAW BOXES (FIXED)
def detect_image(image_path):
    try:
        results = model(image_path)

        img = cv2.imread(image_path)

        if img is None:
            return ["Error loading image"], image_path

        if not results or len(results[0].boxes) == 0:
            return ["No animal detected"], image_path

        names = model.names
        detected = set()

        # 🔥 Draw bounding boxes manually
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            detected.add(names[cls_id])

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Put label
            cv2.putText(
                img,
                names[cls_id],
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # Save detected image
        output_path = image_path.replace(".", "_detected.")
        cv2.imwrite(output_path, img)

        return list(detected), output_path

    except Exception as e:
        return [f"Error: {str(e)}"], image_path


# 🎥 VIDEO detection (FAST + NO FREEZE)
def detect_video(video_path):
    cap = cv2.VideoCapture(video_path)
    detected = set()

    frame_count = 0
    skip_frames = 10   # process every 10th frame
    max_frames = 300   # limit processing

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # stop early (performance)
            if frame_count > max_frames:
                break

            # skip frames for speed
            if frame_count % skip_frames != 0:
                continue

            results = model(frame)

            if results and len(results[0].boxes) > 0:
                names = model.names

                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    detected.add(names[cls_id])

    except Exception as e:
        return [f"Error: {str(e)}"], video_path

    finally:
        cap.release()

    if not detected:
        return ["No animal detected"], video_path

    return list(detected), video_path