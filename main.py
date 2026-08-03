import cv2
import numpy as np
import math
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

TASK = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=TASK, num_hands=1)
mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54)  # vibrant green

vid = cv2.VideoCapture("mushrooms.mp4")

smoothed_landmarks = None
ALPHA = 0.6


def smooth_landmarks(raw_landmarks, alpha=ALPHA):
    global smoothed_landmarks
    raw = np.array([[lm.x, lm.y, lm.z] for lm in raw_landmarks])

    if smoothed_landmarks is None:
        smoothed_landmarks = raw
    else:
        smoothed_landmarks = smoothed_landmarks + alpha * (raw - smoothed_landmarks)

    return smoothed_landmarks


def draw_landmarks_on_image(rgb_image, detection_result):
    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = np.copy(rgb_image)
    dist48 = 0

    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        handedness = handedness_list[idx]

        smoothed = smooth_landmarks(hand_landmarks)

        pt1 = smoothed[4]
        pt2 = smoothed[8]
        dist48 = math.hypot(pt1[0] - pt2[0], pt1[1] - pt2[1])
        # print(f"distance: {dist48} for {handedness[0].display_name} hand")

        height, width, _ = annotated_image.shape
        for x, y, z in smoothed:
            px, py = int(x * width), int(y * height)
            cv2.circle(annotated_image, (px, py), 4, (0, 255, 0), -1)

    return annotated_image, dist48


detector = vision.HandLandmarker.create_from_options(options)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break

    RGB_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # NOTE: work on RGB_frame then push the stuff onto the bgr <frame> - or it will look blue!
    # NOTE: treat each <frame> as a static image with mp - less complicated

    detection_result = detector.detect(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=RGB_frame)
    )
    frame_annotated, dist_4_8 = draw_landmarks_on_image(frame, detection_result)

    if dist_4_8 != 0:
        n = (dist_4_8 - 0.05) * 1.25 * vid.get(cv2.CAP_PROP_FRAME_COUNT)
        if n < vid.get(cv2.CAP_PROP_FRAME_COUNT):
            vid.set(cv2.CAP_PROP_POS_FRAMES, int(n))
    else:
        vid.set(cv2.CAP_PROP_POS_FRAMES, 0)

    res, vframe = vid.read()
    if not res:
        print("no vid")
        break

    cv2.imshow("display", frame_annotated)
    cv2.imshow("vid", vframe)
    if cv2.waitKey(30) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
