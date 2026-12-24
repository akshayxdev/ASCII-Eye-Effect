
import cv2
import mediapipe as mp
import numpy as np
import math

# ==========================================
# SETTINGS
# ==========================================

VIDEO_PATH = "video.mp4"

ASCII_WIDTH = 140

SLOW_MOTION = 0.5
LOOP_VIDEO = True

# Stability settings
SMOOTHING = 0.15
ROTATION_SMOOTHING = 0.12

# Eye crop settings
HORIZONTAL_PADDING = 0.35
TOP_PADDING = 0.85
BOTTOM_PADDING = 0.55

# ASCII appearance
ASCII_CHARS = "@%#*+=-:,. "

# ==========================================

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)


def get_point(landmarks, index, width, height):

    p = landmarks[index]

    return np.array([
        p.x * width,
        p.y * height
    ], dtype=np.float32)


def smooth_value(previous, current, factor):

    if previous is None:
        return current

    return previous * (1 - factor) + current * factor


def make_ascii_image(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    gray = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    ).apply(gray)

    height, width = gray.shape

    columns = ASCII_WIDTH
    char_width = 9
    char_height = 15

    rows = max(
        1,
        int((height / width) * columns * 0.55)
    )

    small = cv2.resize(
        gray,
        (columns, rows),
        interpolation=cv2.INTER_AREA
    )

    output = np.zeros(
        (rows * char_height, columns * char_width, 3),
        dtype=np.uint8
    )

    max_index = len(ASCII_CHARS) - 1

    for y in range(rows):
        for x in range(columns):

            brightness = int(small[y, x])

            index = int(
                (255 - brightness) * max_index / 255
            )

            char = ASCII_CHARS[index]

            if char != " ":

                cv2.putText(
                    output,
                    char,
                    (x * char_width, y * char_height + 12),
                    cv2.FONT_HERSHEY_PLAIN,
                    0.75,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA
                )

    return output


def main():

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("ERROR: Cannot open video.mp4")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    delay = max(1, int(1000 / fps / SLOW_MOTION))

    previous_angle = None
    previous_box = None
    previous_center = None

    last_crop = None
    lost_frames = 0

    print("================================")
    print(" STABLE ASCII EYE EFFECT")
    print("================================")
    print("Slow motion:", SLOW_MOTION)
    print("Continuous loop:", LOOP_VIDEO)
    print("Press Q to exit")
    print("================================")

    while True:

        success, frame = cap.read()

        if not success:

            if LOOP_VIDEO:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                previous_angle = None
                previous_box = None
                previous_center = None

                last_crop = None
                lost_frames = 0

                continue

            break

        # Resize frame
        scale = min(1.0, 960 / frame.shape[1])

        if scale < 1:
            frame = cv2.resize(
                frame,
                None,
                fx=scale,
                fy=scale
            )

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = face_mesh.process(rgb)

        display_image = None

        if results.multi_face_landmarks:

            landmarks = results.multi_face_landmarks[0].landmark

            # Outer eye corners
            left_eye = get_point(landmarks, 33, w, h)
            right_eye = get_point(landmarks, 263, w, h)

            center = (left_eye + right_eye) / 2

            dx = right_eye[0] - left_eye[0]
            dy = right_eye[1] - left_eye[1]

            angle = math.degrees(
                math.atan2(dy, dx)
            )

            # Smooth eye centre
            previous_center = smooth_value(
                previous_center,
                center,
                SMOOTHING
            )

            # Smooth rotation
            if previous_angle is None:
                previous_angle = angle
            else:
                previous_angle = smooth_value(
                    previous_angle,
                    angle,
                    ROTATION_SMOOTHING
                )

            rotation_center = (
                int(previous_center[0]),
                int(previous_center[1])
            )

            # Rotation matrix
            matrix = cv2.getRotationMatrix2D(
                rotation_center,
                previous_angle,
                1.0
            )

            rotated = cv2.warpAffine(
                frame,
                matrix,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE
            )

            # Eye and eyebrow landmarks
            eye_indices = [
                33, 133, 159, 145,
                362, 263, 386, 374,
                70, 105, 107, 336,
                334, 300
            ]

            points = np.array([
                get_point(landmarks, i, w, h)
                for i in eye_indices
            ])

            # Transform landmarks
            transformed = cv2.transform(
                points.reshape(1, -1, 2),
                matrix
            )[0]

            # Calculate eye boundaries
            x1 = transformed[:, 0].min()
            x2 = transformed[:, 0].max()

            y1 = transformed[:, 1].min()
            y2 = transformed[:, 1].max()

            eye_width = max(1, x2 - x1)
            eye_height = max(1, y2 - y1)

            # Consistent crop
            box = np.array([
                x1 - eye_width * HORIZONTAL_PADDING,
                y1 - eye_height * TOP_PADDING,
                x2 + eye_width * HORIZONTAL_PADDING,
                y2 + eye_height * BOTTOM_PADDING
            ], dtype=np.float32)

            # Smooth crop boundaries
            previous_box = smooth_value(
                previous_box,
                box,
                SMOOTHING
            )

            bx1, by1, bx2, by2 = previous_box

            # Keep crop inside video
            bx1 = max(0, int(bx1))
            by1 = max(0, int(by1))

            bx2 = min(w, int(bx2))
            by2 = min(h, int(by2))

            if bx2 > bx1 and by2 > by1:

                eye_crop = rotated[
                    by1:by2,
                    bx1:bx2
                ]

                if eye_crop.size > 0:

                    last_crop = eye_crop.copy()
                    display_image = eye_crop
                    lost_frames = 0

        # Retain last eye crop briefly if detection fails
        if display_image is None:

            lost_frames += 1

            if last_crop is not None and lost_frames <= 12:
                display_image = last_crop
            else:
                display_image = np.zeros(
                    (180, 500, 3),
                    dtype=np.uint8
                )

        # ASCII conversion
        ascii_frame = make_ascii_image(display_image)

        cv2.imshow(
            "STABLE ASCII EYES",
            ascii_frame
        )

        key = cv2.waitKey(delay) & 0xFF

        if key == ord("q"):
            break

    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
