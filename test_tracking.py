from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo26n.pt")

# Track objects
results = model.track(
    source="bus.jpg",
    tracker="botsort.yaml",
    persist=True,
    save=True,
    show=False
)

print("Object tracking completed!")

for result in results:
    if result.boxes is not None:
        print("\nDetected objects:")

        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            if box.id is not None:
                tracking_id = int(box.id[0])
            else:
                tracking_id = -1

            class_name = model.names[class_id]

            print(
                f"ID: {tracking_id} | "
                f"Object: {class_name} | "
                f"Confidence: {confidence:.2f}"
            )