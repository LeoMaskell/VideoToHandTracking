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
options = vision.HandLandmarkerOptions(base_options=TASK, num_hands=2)

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

MARGIN = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54)  # vibrant green


# NOTE:a .png is treated like a table, (0,0) is top left, and it goes (row, col) - like (y,x)
img = cv2.imread("image.png", cv2.IMREAD_UNCHANGED)
height, width, channels = img.shape
src_points = np.array(
    [[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32
)
print(src_points)


def draw_landmarks_on_image(rgb_image, detection_result):
    LHLM = None  # declare landmarks for the multihandedness thing - for warp
    RHLM = None

    hand_landmarks_list = detection_result.hand_landmarks
    handedness_list = detection_result.handedness
    annotated_image = np.copy(rgb_image)

    for idx in range(len(hand_landmarks_list)):
        hand_landmarks = hand_landmarks_list[idx]
        handedness = handedness_list[idx]

        pt1 = hand_landmarks[4]
        pt2 = hand_landmarks[8]

        hand_label = handedness[0].category_name
        if hand_label == "Left":
            LHLM = hand_landmarks
        elif hand_label == "Right":
            RHLM = hand_landmarks

        # print(f"LHLM = {LHLM}, RHLM = {RHLM}")

        dist_4_8 = math.hypot(pt1.x - pt2.x, pt1.y - pt2.y)
        print(f"distance: {dist_4_8} for {handedness[0].display_name} hand")
        # draw the hand landmarks
        mp_drawing.draw_landmarks(
            annotated_image,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing_styles.get_default_hand_landmarks_style(),
            mp_drawing_styles.get_default_hand_connections_style(),
        )

        # get the top left corner of the detected hands bounding box
        height, width, _ = annotated_image.shape
        x_coordinates = [landmark.x for landmark in hand_landmarks]
        y_coordinates = [landmark.y for landmark in hand_landmarks]
        text_x = int(min(x_coordinates) * width)
        text_y = int(min(y_coordinates) * height) - MARGIN

        # draw handedness LH or RH on the image
        cv2.putText(
            annotated_image,
            f"{handedness[0].category_name}",
            (text_x, text_y),
            cv2.FONT_HERSHEY_DUPLEX,
            FONT_SIZE,
            HANDEDNESS_TEXT_COLOR,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )

    return annotated_image, RHLM, LHLM


detector = vision.HandLandmarker.create_from_options(options)


while True:
    # get ist frame-by-frame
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
    frame_annotated, RHLM, LHLM = draw_landmarks_on_image(frame, detection_result)
    # print(type(LHLM))

    if LHLM and RHLM:
        display_frame = frame_annotated
        cv2.warpPerspective(
            display_frame,
            img,
        )

    else:
        display_frame = frame_annotated
        cv2.putText(
            display_frame,
            "place both hands\n in view...\n dumbass",
            (100, 100),
            cv2.FONT_HERSHEY_COMPLEX,
            2,
            (0, 0, 250),
            1,
            cv2.LINE_AA,
        )

    cv2.imshow("display", display_frame)
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
