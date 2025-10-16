import cv2
import os

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

print("1 - Live face detection from camera")
print("2 - Face detection from photo")
mode = input("Choose (1 or 2): ")

if mode == "1":
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Cannot open camera.")
        exit()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Cannot read camera frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        if len(faces) > 0:
            cv2.putText(frame, f"Face(s) detected! ({len(faces)})", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No face detected", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

        cv2.imshow("Live Face Detection (press q to quit)", frame)


        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

elif mode == "2":
    image_path = input("Enter full path of the photo (e.g., C:/Users/.../face.jpg): ")

    if not os.path.exists(image_path):
        print("File not found:", image_path)
        exit()

    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if len(faces) > 0:
        print(f"✅ {len(faces)} face(s) detected!")
    else:
        print("❌ No face detected.")

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Face Detection from Photo", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

else:
    print("Invalid selection.")
