
import cv2
import mediapipe as mp
import time

# Model
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="pose_landmarker_lite.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_poses=1
)

# Thresholds (normalized image coordinates)
JUMP_OFFSET = 0.20
SQUAT_OFFSET = 0.20

LEFT_OFFSET = 0.15
RIGHT_OFFSET = 0.15

# Calibration
CALIBRATION_TIME = 3

cap = cv2.VideoCapture(0)

baseline_y = None
baseline_x = None

head_samples_y = []
head_samples_x = []

start_time = time.monotonic()

action = "CALIBRATING"

with PoseLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = time.monotonic_ns() // 1_000_000

        result = landmarker.detect_for_video(
            image, timestamp
        )

        if result.pose_landmarks:

            landmarks = result.pose_landmarks[0]

            nose = landmarks[0]

            if nose.visibility > 0.5:

                head_y = nose.y
                head_x = nose.x

                # Calibration
                if baseline_y is None:

                    head_samples_y.append(head_y)
                    head_samples_x.append(head_x)

                    if time.monotonic() - start_time >= CALIBRATION_TIME:

                        baseline_y = sum(head_samples_y) / len(head_samples_y)
                        baseline_x = sum(head_samples_x) / len(head_samples_x)

                        jump_line = baseline_y - JUMP_OFFSET
                        squat_line = baseline_y + SQUAT_OFFSET

                        left_line = baseline_x - LEFT_OFFSET
                        right_line = baseline_x + RIGHT_OFFSET

                else:

                    # Vertical Classification
                    if head_y < jump_line:
                        vertical_action = "JUMPING"

                    elif head_y > squat_line:
                        vertical_action = "SQUATTING"

                    else:
                        vertical_action = "STANDING"

                    # Horizontal Classification
                    if head_x < left_line:
                        horizontal_action = "LEFT"

                    elif head_x > right_line:
                        horizontal_action = "RIGHT"

                    else:
                        horizontal_action = "CENTER"

                    # Combined Actions
                    action = vertical_action + " | " + horizontal_action

                    # Draw head point
                    cv2.circle(
                        frame,
                        (int(nose.x * w), int(nose.y * h)),
                        8,
                        (0, 0, 255),
                        -1
                    )

                    # Vertical Thresholds
                    cv2.line(
                        frame,
                        (0, int(jump_line * h)),
                        (w, int(jump_line * h)),
                        (0, 255, 0),
                        2
                    )

                    cv2.line(
                        frame,
                        (0, int(squat_line * h)),
                        (w, int(squat_line * h)),
                        (0, 165, 255),
                        2
                    )

                    cv2.line(
                        frame,
                        (0, int(baseline_y * h)),
                        (w, int(baseline_y * h)),
                        (255, 255, 255),
                        1
                    )

                    # Horizontal Thresholds
                    cv2.line(
                        frame,
                        (int(left_line * w), 0),
                        (int(left_line * w), h),
                        (255, 0, 255),
                        2
                    )

                    cv2.line(
                        frame,
                        (int(right_line * w), 0),
                        (int(right_line * w), h),
                        (255, 0, 255),
                        2
                    )

                    cv2.line(
                        frame,
                        (int(baseline_x * w), 0),
                        (int(baseline_x * w), h),
                        (255, 255, 255),
                        1
                    )

        # Display
        if baseline_y is None:

            action = "STAND STILL - CALIBRATING"

        cv2.putText(
            frame,
            action,
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Head Movement Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

cap.release()
cv2.destroyAllWindows()
