from scipy.spatial import distance as dist
from imutils import face_utils
import imutils
import dlib
import cv2

# Function to calculate the Eye Aspect Ratio (EAR)
def eye_aspect_ratio(eye):
    # Calculate the vertical distances between eye landmarks
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])

    # Calculate the horizontal distance between eye landmarks
    C = dist.euclidean(eye[0], eye[3])

    # Calculate EAR
    ear = (A + B) / (2.0 * C)
    return ear

# Constants for EAR threshold and consecutive frame checks
THRESH = 0.25  # Threshold for EAR below which eyes are considered closed
FRAME_CHECK = 20  # Number of consecutive frames the eyes must be closed

# Load the face detector and landmark predictor from dlib
print("[INFO] Loading facial landmark predictor...")
detect = dlib.get_frontal_face_detector()
predict = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")  # Ensure this path is correct

# Get indexes of the left and right eyes from the dlib landmarks
(lStart, lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
(rStart, rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

# Initialize video capture (0 for default webcam, change if using an external camera)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] Could not open webcam.")
    exit()

# Initialize counter for drowsiness detection
flag = 0

print("[INFO] Starting video stream...")
while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] Failed to capture frame.")
        break

    # Resize frame for faster processing and convert to grayscale
    frame = imutils.resize(frame, width=450)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype('uint8')

    # Check and ensure the grayscale image is in the correct 8-bit format
    if gray.dtype != 'uint8':
        gray = gray.astype('uint8')

    # Print diagnostic information about the image format
    print(f"Frame data type: {frame.dtype}, shape: {frame.shape}")
    print(f"Grayscale data type: {gray.dtype}, shape: {gray.shape}")

    # Detect faces in the grayscale frame
    subjects = detect(gray, 0)

    # Loop through detected faces
    for subject in subjects:
        # Predict facial landmarks and convert them to a NumPy array
        shape = predict(gray, subject)
        shape = face_utils.shape_to_np(shape)

        # Extract coordinates of the left and right eyes
        leftEye = shape[lStart:lEnd]
        rightEye = shape[rStart:rEnd]

        # Calculate EAR for both eyes and average them
        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        # Draw contours around the eyes
        leftEyeHull = cv2.convexHull(leftEye)
        rightEyeHull = cv2.convexHull(rightEye)
        cv2.drawContours(frame, [leftEyeHull], -1, (0, 255, 0), 1)
        cv2.drawContours(frame, [rightEyeHull], -1, (0, 255, 0), 1)

        # Check if EAR is below the threshold
        if ear < THRESH:
            flag += 1
            print(f"EAR below threshold, frame count: {flag}")

            # Trigger alert if eyes have been closed for enough consecutive frames
            if flag >= FRAME_CHECK:
                cv2.putText(frame, "****************ALERT!****************", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "****************ALERT!****************", (10, 325),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                print("Drowsiness Detected!")
        else:
            flag = 0  # Reset counter if eyes are open

    # Display the video frame with overlays
    cv2.imshow("Drowsiness Detection", frame)

    # Exit loop when 'q' is pressed
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

# Release the video capture and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
