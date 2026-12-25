import os
import math
import random
import threading
import time
from collections import deque
from statistics import median

import cv2
import mediapipe as mp
import pygame


# ============================================================
# CONFIGURATION
# ============================================================

WIDTH, HEIGHT = 1100, 700
FPS = 60

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(MODEL_DIR, "pose_landmarker_lite.task")
HAND_MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

CAMERA_INDEX = 0
CALIBRATION_SECONDS = 2.0
PALM_TRIGGER_HOLD = 0.35
PALM_RELEASE_TIME = 0.70
SELECT_OFFSET = 0.18
SELECT_HOLD_SECONDS = 0.50
PALM_FACING_THRESHOLD = 0.22

# Horizontal thresholds are normalized by shoulder width, not image width.
# Smaller values = more sensitive head movement.
LEFT_OFFSET = 0.14
RIGHT_OFFSET = 0.14
# Vertical thresholds. Increase offsets if accidental gestures occur.
JUMP_OFFSET = 0.130
JUMP_RELEASE_OFFSET = 0.060
SQUAT_OFFSET = 0.130
SQUAT_RELEASE_OFFSET = 0.060

# Game physics
START_SPEED = 25.0
MAX_SPEED = 43.0
ACCELERATION = 0.34
GRAVITY = 1850.0
JUMP_VELOCITY = 790.0
SLIDE_DURATION = 0.64
LANE_SPRING = 155.0
LANE_DAMPING = 24.9

# World / spawn settings
MAX_Z = 100.0
COLLISION_Z = 4.2
SPAWN_INTERVAL_MIN = 1.10
SPAWN_INTERVAL_MAX = 1.55

# Colors
SKY_TOP = (19, 30, 55)
SKY_BOTTOM = (83, 112, 132)
GROUND = (37, 43, 48)
RAIL = (174, 183, 190)
SLEEPER = (85, 91, 96)
WHITE = (245, 247, 250)
YELLOW = (255, 205, 55)
CYAN = (68, 220, 235)
RED = (225, 75, 70)
ORANGE = (255, 145, 55)
GREEN = (90, 220, 140)


# ============================================================
# WEBCAM + MEDIAPIPE CONTROLLER
# Runs independently from the game loop, so inference cannot
# freeze the rendering / physics.
# ============================================================

class PoseController:
    """Pose + hand controller. Two open palms start/restart calibration."""

    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

        self.latest_frame = None
        self.status = "SHOW BOTH OPEN PALMS"
        self.calibrated = False
        self.action_text = "WAITING FOR BOTH PALMS"
        self.jump_events = deque(maxlen=4)
        self.lane_target = 0
        self.squatting = False
        self.selection_candidate = None
        self.selection_commit = None
        self.restart_requested = False
        self.playing = False
        self.palms_visible = 0

        self.baseline_x = None
        self.baseline_y = None

    @staticmethod
    def _is_palm_facing_camera(hand_landmarks, handedness):
        """Check an open palm facing the camera using the palm plane normal.

        The camera frame is mirrored before inference. MediaPipe handedness is
        therefore mirrored too; the expected normal sign below accounts for it.
        """
        if len(hand_landmarks) < 21:
            return False

        wrist = hand_landmarks[0]
        index_mcp = hand_landmarks[5]
        pinky_mcp = hand_landmarks[17]

        ax = float(index_mcp.x - wrist.x)
        ay = float(index_mcp.y - wrist.y)
        bx = float(pinky_mcp.x - wrist.x)
        by = float(pinky_mcp.y - wrist.y)
        denom = math.hypot(ax, ay) * math.hypot(bx, by)
        if denom < 1e-6:
            return False

        # Signed z component of the palm-plane normal.
        normal_z = (ax * by - ay * bx) / denom
        label = str(handedness).lower()
        expected_sign = -1.0 if label == "left" else 1.0
        faces_camera = normal_z * expected_sign > PALM_FACING_THRESHOLD

        # Require an open hand: at least three fingers extended.
        extended = 0
        for tip_id, pip_id in ((8, 6), (12, 10), (16, 14), (20, 18)):
            tip = hand_landmarks[tip_id]
            pip = hand_landmarks[pip_id]
            d_tip = math.hypot(float(tip.x - wrist.x), float(tip.y - wrist.y))
            d_pip = math.hypot(float(pip.x - wrist.x), float(pip.y - wrist.y))
            if d_tip > d_pip * 1.08:
                extended += 1

        return faces_camera and extended >= 3

    def start(self):
        self.thread = threading.Thread(
            target=self._worker,
            name="PoseController",
            daemon=True
        )
        self.thread.start()

    def set_playing(self, value=True):
        with self.lock:
            self.playing = bool(value)
            if value:
                self.selection_commit = None
            else:
                self.lane_target = 0
                self.squatting = False
                self.jump_events.clear()

    def get_state(self):
        with self.lock:
            jump_count = sum(
                1 for stamp in self.jump_events
                if time.monotonic() - stamp <= 0.60
            )
            self.jump_events.clear()
            state = {
                "frame": self.latest_frame,
                "status": self.status,
                "calibrated": self.calibrated,
                "action": self.action_text,
                "lane_target": self.lane_target,
                "jump_count": jump_count,
                "squatting": self.squatting,
                "selection_candidate": self.selection_candidate,
                "selection_commit": self.selection_commit,
                "restart_requested": self.restart_requested,
                "palms_visible": self.palms_visible,
            }
            self.selection_commit = None
            self.restart_requested = False
            return state

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def _worker(self):
        cap = None
        try:
            # Open the webcam before checking model files. This guarantees
            # that the live preview remains available even when a model is missing.
            for camera_id in (CAMERA_INDEX, 1, 2, 3):
                candidate = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
                if not candidate.isOpened():
                    candidate.release()
                    candidate = cv2.VideoCapture(camera_id)
                if candidate.isOpened():
                    cap = candidate
                    break
                candidate.release()

            if cap is None or not cap.isOpened():
                raise RuntimeError(
                    "Could not open webcam. Close Camera/Zoom/Teams and check CAMERA_INDEX."
                )

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)

            missing_models = []
            if not os.path.exists(MODEL_PATH):
                missing_models.append("pose_landmarker_lite.task")
            if not os.path.exists(HAND_MODEL_PATH):
                missing_models.append("hand_landmarker.task")

            if missing_models:
                message = "MISSING MODEL: " + ", ".join(missing_models)
                with self.lock:
                    self.status = message
                    self.action_text = "Put model files beside game.py"
                while not self.stop_event.is_set():
                    ok, preview_frame = cap.read()
                    if not ok:
                        time.sleep(0.01)
                        continue
                    preview_frame = cv2.flip(preview_frame, 1)
                    cv2.putText(preview_frame, message, (12, 32),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 255), 2)
                    with self.lock:
                        self.latest_frame = preview_frame
                return

            BaseOptions = mp.tasks.BaseOptions
            vision = mp.tasks.vision
            RunningMode = vision.RunningMode

            pose_options = vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            hand_options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
                running_mode=RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )

            calibration_phase = "WAIT_HANDS"
            palms_since = None
            palms_absent_since = None
            recalibration_armed = False
            calibration_start = None
            samples_x, samples_y = [], []
            smooth_x = smooth_y = None
            last_valid_pose_time = 0.0
            last_timestamp_ms = 0
            vertical_state = "STANDING"
            lane_target = 0
            selection_since = None
            selection_candidate = None
            selection_committed = False
            baseline_x = baseline_y = None
            was_ever_calibrated = False

            with vision.PoseLandmarker.create_from_options(pose_options) as pose_landmarker, \
                 vision.HandLandmarker.create_from_options(hand_options) as hand_landmarker:
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.004)
                        continue

                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    timestamp_ms = max(
                        last_timestamp_ms + 1,
                        time.monotonic_ns() // 1_000_000
                    )
                    last_timestamp_ms = timestamp_ms

                    pose_result = pose_landmarker.detect_for_video(mp_image, timestamp_ms)
                    hand_result = hand_landmarker.detect_for_video(mp_image, timestamp_ms)
                    now = time.monotonic()

                    hand_sets = getattr(hand_result, "hand_landmarks", []) or []
                    handedness_sets = getattr(hand_result, "handedness", []) or []
                    palms_count = 0
                    for idx, hand in enumerate(hand_sets):
                        label = ""
                        if idx < len(handedness_sets) and handedness_sets[idx]:
                            label = getattr(handedness_sets[idx][0], "category_name", "")
                        if self._is_palm_facing_camera(hand, label):
                            palms_count += 1
                    both_palms = palms_count >= 2

                    pose_data = None
                    if pose_result.pose_landmarks:
                        landmarks = pose_result.pose_landmarks[0]
                        nose = landmarks[0]
                        left_shoulder = landmarks[11]
                        right_shoulder = landmarks[12]
                        if (nose.visibility > 0.42 and
                                left_shoulder.visibility > 0.35 and
                                right_shoulder.visibility > 0.35):
                            shoulder_width = abs(float(right_shoulder.x - left_shoulder.x))
                            if shoulder_width > 0.06:
                                shoulder_center_x = (left_shoulder.x + right_shoulder.x) / 2.0
                                shoulder_center_y = (left_shoulder.y + right_shoulder.y) / 2.0
                                # Body-relative coordinates compensate for camera
                                # distance, framing and different shoulder widths.
                                raw_x = (float(nose.x) - shoulder_center_x) / shoulder_width
                                raw_y = (float(nose.y) - shoulder_center_y) / shoulder_width
                                pose_data = (raw_x, raw_y)
                                last_valid_pose_time = now

                    if pose_data is not None:
                        raw_x, raw_y = pose_data
                        if smooth_x is None:
                            smooth_x, smooth_y = raw_x, raw_y
                        else:
                            motion = max(abs(raw_x - smooth_x), abs(raw_y - smooth_y))
                            alpha = min(0.92, max(0.68, 0.68 + motion * 0.12))
                            smooth_x += alpha * (raw_x - smooth_x)
                            smooth_y += alpha * (raw_y - smooth_y)

                    # Re-arm recalibration only after both palms have been lowered.
                    if both_palms:
                        palms_absent_since = None
                    elif palms_absent_since is None:
                        palms_absent_since = now
                    elif now - palms_absent_since >= PALM_RELEASE_TIME:
                        recalibration_armed = True

                    # Initial calibration or an intentional recalibration gesture.
                    if calibration_phase == "WAIT_HANDS":
                        if both_palms:
                            if palms_since is None:
                                palms_since = now
                            if now - palms_since >= PALM_TRIGGER_HOLD:
                                calibration_phase = "CALIBRATING"
                                calibration_start = now
                                samples_x.clear()
                                samples_y.clear()
                                smooth_x = smooth_y = None
                                selection_candidate = None
                                selection_since = None
                                lane_target = 0
                                with self.lock:
                                    self.calibrated = False
                                    self.baseline_x = None
                                    self.baseline_y = None
                                    self.status = "CALIBRATING - KEEP BOTH PALMS UP"
                                    self.action_text = "CALIBRATING"
                                    self.selection_candidate = None
                                    self.palms_visible = palms_count
                                    if was_ever_calibrated:
                                        self.playing = False
                                        self.restart_requested = True
                        else:
                            palms_since = None

                    elif calibration_phase == "CALIBRATING":
                        if not both_palms:
                            # Require a continuous two-palm hold so a partial
                            # gesture cannot accidentally establish a baseline.
                            calibration_phase = "WAIT_HANDS"
                            calibration_start = None
                            samples_x.clear()
                            samples_y.clear()
                            palms_since = None
                            with self.lock:
                                self.status = "SHOW BOTH OPEN PALMS"
                                self.action_text = "KEEP BOTH PALMS VISIBLE"
                        elif smooth_x is None or smooth_y is None:
                            with self.lock:
                                self.status = "KEEP HEAD AND SHOULDERS IN VIEW"
                                self.action_text = "CALIBRATION WAITING FOR POSE"
                        else:
                            samples_x.append(smooth_x)
                            samples_y.append(smooth_y)
                            elapsed = now - calibration_start
                            remaining = max(0.0, CALIBRATION_SECONDS - elapsed)
                            with self.lock:
                                self.status = f"CALIBRATING {remaining:.1f}s"
                                self.action_text = "KEEP BOTH PALMS UP AND FACE CAMERA"
                            if elapsed >= CALIBRATION_SECONDS and len(samples_x) >= 20:
                                baseline_x = median(samples_x[-90:])
                                baseline_y = median(samples_y[-90:])
                                calibration_phase = "SELECTING"
                                was_ever_calibrated = True
                                recalibration_armed = False
                                palms_absent_since = None
                                selection_candidate = None
                                selection_since = None
                                with self.lock:
                                    self.baseline_x = baseline_x
                                    self.baseline_y = baseline_y
                                    self.calibrated = True
                                    self.status = "MOVE HEAD LEFT OR RIGHT TO SELECT"
                                    self.action_text = "LEFT: BOY | RIGHT: GIRL"

                    elif calibration_phase in ("SELECTING", "PLAYING"):
                        # A fresh two-palm gesture after lowering both hands
                        # recalibrates and returns to character selection.
                        if both_palms and recalibration_armed:
                            calibration_phase = "CALIBRATING"
                            calibration_start = now
                            samples_x.clear()
                            samples_y.clear()
                            smooth_x = smooth_y = None
                            selection_candidate = None
                            selection_since = None
                            selection_committed = False
                            lane_target = 0
                            recalibration_armed = False
                            with self.lock:
                                self.calibrated = False
                                self.baseline_x = None
                                self.baseline_y = None
                                self.playing = False
                                self.lane_target = 0
                                self.squatting = False
                                self.jump_events.clear()
                                self.selection_candidate = None
                                self.status = "RECALIBRATING - KEEP BOTH PALMS UP"
                                self.action_text = "GAME RESET"
                                self.restart_requested = True
                        elif smooth_x is not None and baseline_x is not None:
                            dx = smooth_x - baseline_x
                            with self.lock:
                                is_playing = self.playing

                            if calibration_phase == "SELECTING" and not is_playing:
                                candidate = None
                                if dx <= -SELECT_OFFSET:
                                    candidate = "boy"
                                elif dx >= SELECT_OFFSET:
                                    candidate = "girl"

                                if candidate is None:
                                    selection_candidate = None
                                    selection_since = None
                                    status = "MOVE HEAD LEFT: BOY / RIGHT: GIRL"
                                    action_text = "CHOOSE WITH YOUR HEAD"
                                else:
                                    if candidate != selection_candidate:
                                        selection_candidate = candidate
                                        selection_since = now
                                    held = now - selection_since if selection_since else 0.0
                                    label = "BOY" if candidate == "boy" else "GIRL"
                                    status = f"HOLD {label} {max(0.0, SELECT_HOLD_SECONDS-held):.1f}s"
                                    action_text = f"SELECTING {label}"
                                    if held >= SELECT_HOLD_SECONDS and not selection_committed:
                                        selection_committed = True
                                        with self.lock:
                                            self.selection_commit = candidate
                                            self.status = f"STARTING {label}"
                                            self.action_text = f"{label} SELECTED"
                                with self.lock:
                                    self.selection_candidate = selection_candidate
                                    if not selection_committed:
                                        self.status = status
                                        self.action_text = action_text
                            elif is_playing:
                                calibration_phase = "PLAYING"
                                if dx <= -LEFT_OFFSET:
                                    lane_target = -1
                                elif dx >= RIGHT_OFFSET:
                                    lane_target = 1
                                else:
                                    lane_target = 0

                                dy = smooth_y - baseline_y
                                jump_event = False
                                if vertical_state == "STANDING":
                                    if dy <= -JUMP_OFFSET:
                                        vertical_state = "JUMPING"
                                        jump_event = True
                                    elif dy >= SQUAT_OFFSET:
                                        vertical_state = "SQUATTING"
                                elif vertical_state == "JUMPING":
                                    if dy >= -JUMP_RELEASE_OFFSET:
                                        vertical_state = "STANDING"
                                elif vertical_state == "SQUATTING":
                                    if dy <= SQUAT_RELEASE_OFFSET:
                                        vertical_state = "STANDING"

                                with self.lock:
                                    self.lane_target = lane_target
                                    self.squatting = vertical_state == "SQUATTING"
                                    self.status = "TRACKING"
                                    lane_label = {-1: "LEFT LANE", 0: "CENTER LANE", 1: "RIGHT LANE"}[lane_target]
                                    self.action_text = f"{vertical_state} | {lane_label}"
                                    if jump_event:
                                        self.jump_events.append(now)

                    if now - last_valid_pose_time > 0.25:
                        lane_target = 0
                        vertical_state = "STANDING"
                        with self.lock:
                            self.squatting = False
                            if calibration_phase == "PLAYING":
                                self.lane_target = 0

                    # Preview diagnostics: hand count and calibration guide.
                    cv2.putText(
                        frame, f"PALMS: {palms_count}/2", (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                        (80, 240, 120) if both_palms else (0, 210, 255), 2
                    )
                    if calibration_phase == "WAIT_HANDS":
                        cv2.putText(
                            frame, "SHOW BOTH OPEN PALMS", (12, 58),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 210, 255), 2
                        )

                    with self.lock:
                        self.latest_frame = frame
                        self.palms_visible = palms_count
                        if calibration_phase == "WAIT_HANDS" and not both_palms:
                            self.status = "SHOW BOTH OPEN PALMS"
                            self.action_text = f"PALMS DETECTED: {palms_count}/2"
                        elif calibration_phase == "SELECTING" and selection_committed:
                            pass

        except Exception as exc:
            with self.lock:
                self.status = f"CAMERA ERROR: {exc}"
                self.action_text = "CHECK MODEL FILES / CAMERA"
                self.squatting = False
        finally:
            if cap is not None:
                cap.release()


# ============================================================
# GAME OBJECTS AND PHYSICS
# ============================================================

class WorldObject:
    def __init__(self, kind, lane, z):
        self.kind = kind
        self.lane = lane
        self.z = z
        self.checked = False
        self.collected = False


class RunnerGame:
    def __init__(self):
        self.selected_character = None
        self.started = False
        self.reset()

    def reset(self):
        self.lane = 0
        self.player_x = float(self.lane)
        self.lane_velocity = 0.0

        self.jump_y = 0.0
        self.jump_velocity = 0.0
        self.sliding_time = 0.0

        self.objects = []
        self.speed = START_SPEED
        self.distance = 0.0
        self.score = 0
        self.coins = 0

        self.spawn_timer = 0.8
        self.running = True
        self.game_over = False
        self.started_at = time.monotonic()

        self.flash_timer = 0.0
        self.message = ""

    def change_lane(self, direction):
        if self.game_over or direction not in (-1, 1):
            return False

        previous_lane = self.lane
        self.lane = max(-1, min(1, self.lane + direction))
        return self.lane != previous_lane

    def set_lane(self, target_lane):
        """Set an absolute lane target from the webcam's head position."""
        if self.game_over or target_lane not in (-1, 0, 1):
            return False

        changed = self.lane != target_lane
        self.lane = target_lane
        return changed

    def jump(self):
        if self.game_over:
            return

        if self.jump_y <= 0.1 and self.sliding_time <= 0:
            self.jump_y = 0.0
            self.jump_velocity = JUMP_VELOCITY

    def slide(self):
        if self.game_over:
            return

        if self.jump_y <= 3:
            self.sliding_time = max(self.sliding_time, SLIDE_DURATION)

    def spawn_object(self):
        lane = random.choice([-1, 0, 1])
        roll = random.random()

        if roll < 0.34:
            kind = "train"
        elif roll < 0.67:
            kind = "hurdle"
        else:
            kind = "overhead"

        self.objects.append(WorldObject(kind, lane, MAX_Z))

        # Coin line in another lane or sometimes the same lane.
        if random.random() < 0.72:
            coin_lane = random.choice([-1, 0, 1])
            for i in range(4):
                self.objects.append(
                    WorldObject("coin", coin_lane, MAX_Z + 7 + i * 5)
                )

    def update(self, dt):
        if not self.started or self.game_over:
            return

        dt = min(dt, 0.033)

        self.speed = min(MAX_SPEED, self.speed + ACCELERATION * dt)
        self.distance += self.speed * dt
        self.score = int(self.distance * 2) + self.coins * 25

        # Spring-damper lane movement: quick response without abrupt snapping.
        lateral_error = self.lane - self.player_x
        lateral_acceleration = (
            LANE_SPRING * lateral_error
            - LANE_DAMPING * self.lane_velocity
        )
        self.lane_velocity += lateral_acceleration * dt
        self.lane_velocity = max(-7.0, min(7.0, self.lane_velocity))
        self.player_x += self.lane_velocity * dt
        self.player_x = max(-1.08, min(1.08, self.player_x))
        if abs(lateral_error) < 0.004 and abs(self.lane_velocity) < 0.025:
            self.player_x = float(self.lane)
            self.lane_velocity = 0.0

        # Jump physics in pixels.
        if self.jump_y > 0 or self.jump_velocity > 0:
            self.jump_y += self.jump_velocity * dt
            self.jump_velocity -= GRAVITY * dt

            if self.jump_y <= 0:
                self.jump_y = 0
                self.jump_velocity = 0

        if self.sliding_time > 0:
            self.sliding_time = max(0.0, self.sliding_time - dt)

        self.flash_timer = max(0.0, self.flash_timer - dt)

        self.spawn_timer -= dt
        if self.spawn_timer <= 0:
            self.spawn_object()
            interval = random.uniform(SPAWN_INTERVAL_MIN, SPAWN_INTERVAL_MAX)
            # Spawn intervals tighten slightly as speed increases.
            self.spawn_timer = interval * (START_SPEED / self.speed) ** 0.25

        for obj in self.objects:
            # Perspective acceleration: objects travel faster through the
            # foreground than they do near the horizon.
            depth = max(0.0, min(1.0, 1.0 - obj.z / MAX_Z))
            perspective_speed = 0.72 + 1.38 * (depth ** 1.35)
            obj.z -= self.speed * perspective_speed * dt

            if obj.kind == "coin" and not obj.collected:
                if obj.z < 5.0 and obj.z > -1.0:
                    if abs(self.player_x - obj.lane) < 0.42:
                        obj.collected = True
                        self.coins += 1
                        self.score += 25

            if (
                obj.kind != "coin"
                and not obj.checked
                and obj.z <= COLLISION_Z
            ):
                obj.checked = True

                if abs(self.player_x - obj.lane) < 0.48:
                    hit = False

                    if obj.kind == "train":
                        hit = True
                    elif obj.kind == "hurdle":
                        hit = self.jump_y < 78
                    elif obj.kind == "overhead":
                        hit = self.sliding_time <= 0

                    if hit:
                        self.game_over = True
                        self.flash_timer = 0.35
                        self.message = "CRASH!"

        self.objects = [
            obj for obj in self.objects
            if obj.z > 0.0 and not obj.collected
        ]


# ============================================================
# PSEUDO-3D RENDERER
# ============================================================

class GameRenderer:
    def __init__(self, screen):
        self.screen = screen
        self.font = pygame.font.SysFont("arial", 25, bold=True)
        self.small_font = pygame.font.SysFont("arial", 17)
        self.big_font = pygame.font.SysFont("arial", 62, bold=True)
        self.title_font = pygame.font.SysFont("arial", 30, bold=True)

    def text(self, value, x, y, color=WHITE, font=None, center=False):
        font = font or self.font
        surface = font.render(str(value), True, color)
        rect = surface.get_rect()
        if center:
            rect.center = (int(x), int(y))
        else:
            rect.topleft = (int(x), int(y))
        self.screen.blit(surface, rect)

    def project(self, lane, z):
        # z=MAX_Z is near the horizon; z=0 is at the player.
        depth = max(0.0, min(1.0, 1.0 - z / MAX_Z))
        curve = depth ** 1.55

        horizon_y = 175
        y = horizon_y + curve * 500

        track_half = 38 + curve * 330
        lane_x = WIDTH / 2 + lane * track_half * 0.57

        scale = 0.18 + curve * 1.12
        return lane_x, y, scale, curve

    def draw_background(self, game):
        # Vertical sky gradient.
        for y in range(HEIGHT):
            t = y / HEIGHT
            color = tuple(
                int(SKY_TOP[i] * (1 - t) + SKY_BOTTOM[i] * t)
                for i in range(3)
            )
            pygame.draw.line(self.screen, color, (0, y), (WIDTH, y))

        horizon = 175
        pygame.draw.rect(
            self.screen, GROUND,
            (0, horizon, WIDTH, HEIGHT - horizon)
        )

        # Distant skyline / industrial silhouettes.
        skyline_rng = random.Random(8)
        x = 0
        while x < WIDTH:
            bw = skyline_rng.randint(35, 85)
            bh = skyline_rng.randint(35, 115)
            color = skyline_rng.choice([
                (45, 59, 70), (51, 65, 75), (59, 71, 79)
            ])
            pygame.draw.rect(
                self.screen, color,
                (x, horizon - bh, bw, bh)
            )
            x += bw + skyline_rng.randint(4, 12)

        # Track bed trapezoid.
        pygame.draw.polygon(
            self.screen, (48, 52, 55),
            [(WIDTH // 2 - 42, horizon),
             (WIDTH // 2 + 42, horizon),
             (WIDTH // 2 + 365, HEIGHT),
             (WIDTH // 2 - 365, HEIGHT)]
        )

        # Track outer edges and lane separators.
        for offset in [-1.0, -0.333, 0.333, 1.0]:
            top_x = WIDTH / 2 + offset * 42
            bottom_x = WIDTH / 2 + offset * 365
            pygame.draw.line(
                self.screen, (112, 119, 124),
                (int(top_x), horizon),
                (int(bottom_x), HEIGHT), 3
            )

        # Rails: six rails, two per lane.
        for lane_center in [-0.66, 0, 0.66]:
            for rail_offset in [-0.16, 0.16]:
                top_x = WIDTH / 2 + (lane_center + rail_offset) * 42
                bottom_x = WIDTH / 2 + (lane_center + rail_offset) * 365
                pygame.draw.line(
                    self.screen, RAIL,
                    (int(top_x), horizon),
                    (int(bottom_x), HEIGHT), 4
                )
                pygame.draw.line(
                    self.screen, (70, 76, 80),
                    (int(top_x + 3), horizon),
                    (int(bottom_x + 3), HEIGHT), 1
                )

        # Moving sleepers, projected from world distance.
        offset = (game.distance * 1.25) % 8
        z = offset
        while z < MAX_Z:
            depth = 1.0 - z / MAX_Z
            curve = depth ** 1.55
            y = horizon + curve * 500
            half = 40 + curve * 330
            thickness = max(1, int(1 + curve * 7))
            pygame.draw.line(
                self.screen, SLEEPER,
                (int(WIDTH / 2 - half), int(y)),
                (int(WIDTH / 2 + half), int(y)),
                thickness
            )
            z += 8

        # Side poles / overhead cables for speed and depth.
        for z in range(8, 101, 12):
            _, y, scale, curve = self.project(0, z)
            if y < horizon + 4:
                continue
            left_x = WIDTH / 2 - (48 + curve * 390)
            right_x = WIDTH / 2 + (48 + curve * 390)
            pole_h = 90 * scale
            pole_w = max(2, int(5 * scale))
            color = (72, 81, 87)
            pygame.draw.rect(
                self.screen, color,
                (int(left_x), int(y - pole_h), pole_w, int(pole_h))
            )
            pygame.draw.rect(
                self.screen, color,
                (int(right_x), int(y - pole_h), pole_w, int(pole_h))
            )

    def draw_train(self, lane, z):
        x, y, scale, curve = self.project(lane, z)
        width = int(100 * scale)
        height = int(175 * scale)
        rect = pygame.Rect(
            int(x - width / 2),
            int(y - height),
            max(2, width),
            max(2, height)
        )

        pygame.draw.rect(self.screen, (24, 34, 48), rect, border_radius=max(2, int(8 * scale)))
        pygame.draw.rect(
            self.screen, (65, 117, 153),
            (rect.x + int(7 * scale), rect.y + int(9 * scale),
             max(1, rect.width - int(14 * scale)),
             max(1, int(48 * scale))),
            border_radius=max(1, int(5 * scale))
        )

        # Front windows.
        window_w = max(1, int(25 * scale))
        window_h = max(1, int(32 * scale))
        pygame.draw.rect(
            self.screen, (139, 205, 224),
            (int(x - 31 * scale), int(y - height + 16 * scale),
             window_w, window_h),
            border_radius=max(1, int(3 * scale))
        )
        pygame.draw.rect(
            self.screen, (139, 205, 224),
            (int(x + 6 * scale), int(y - height + 16 * scale),
             window_w, window_h),
            border_radius=max(1, int(3 * scale))
        )

        pygame.draw.rect(
            self.screen, (205, 213, 218),
            (rect.x, rect.bottom - max(2, int(13 * scale)),
             rect.width, max(2, int(13 * scale)))
        )
        pygame.draw.rect(
            self.screen, (12, 17, 24), rect, max(1, int(3 * scale)),
            border_radius=max(2, int(8 * scale))
        )

    def draw_hurdle(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        width = int(84 * scale)
        height = int(42 * scale)
        rect = pygame.Rect(
            int(x - width / 2),
            int(y - height),
            max(2, width),
            max(2, height)
        )
        pygame.draw.rect(self.screen, (183, 91, 43), rect, border_radius=max(2, int(5 * scale)))
        pygame.draw.rect(
            self.screen, (255, 178, 73),
            (rect.x, rect.y, rect.width, max(2, int(8 * scale)))
        )
        pygame.draw.rect(self.screen, (55, 42, 34), rect, max(1, int(2 * scale)), border_radius=max(2, int(5 * scale)))

    def draw_overhead(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        width = int(104 * scale)
        post_h = int(105 * scale)
        bar_h = max(3, int(17 * scale))
        top_y = int(y - post_h)

        pygame.draw.rect(
            self.screen, (205, 68, 57),
            (int(x - width / 2), top_y, max(2, width), bar_h),
            border_radius=max(1, int(4 * scale))
        )
        post_w = max(2, int(9 * scale))
        pygame.draw.rect(
            self.screen, (126, 54, 49),
            (int(x - width / 2), top_y, post_w, post_h)
        )
        pygame.draw.rect(
            self.screen, (126, 54, 49),
            (int(x + width / 2 - post_w), top_y, post_w, post_h)
        )
        pygame.draw.rect(
            self.screen, (245, 195, 91),
            (int(x - width / 2), top_y, max(2, width), bar_h),
            max(1, int(2 * scale))
        )

    def draw_coin(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        radius = max(2, int(12 * scale))
        center = (int(x), int(y - 35 * scale))
        pygame.draw.circle(self.screen, (130, 88, 17), center, radius + 2)
        pygame.draw.circle(self.screen, YELLOW, center, radius)
        pygame.draw.circle(
            self.screen, (255, 239, 151),
            center, max(1, int(radius * 0.55)), 2
        )

    def _draw_avatar(self, x, ground_y, scale, character, phase=0.0,
                     jumping=0.0, sliding=False):
        """Draw a clean, readable cartoon runner with character-specific details."""
        x = int(x)
        ground_y = int(ground_y)
        skin = (238, 185, 145)
        skin_shadow = (205, 143, 111)
        hair = (24, 22, 27)
        shoe = (28, 32, 42)

        if character == "girl":
            outfit = (244, 91, 157)
            outfit_light = (255, 160, 197)
            pants = (54, 57, 91)
        else:
            outfit = (44, 112, 184)
            outfit_light = (90, 190, 225)
            pants = (39, 48, 68)

        def pt(px, py):
            return (int(x + px * scale), int(ground_y + py * scale))

        if sliding:
            # Low, forward-leaning slide pose.
            pygame.draw.ellipse(
                self.screen, (18, 22, 28),
                (int(x - 43 * scale), int(ground_y - 9 * scale),
                 int(88 * scale), int(17 * scale))
            )
            pygame.draw.line(self.screen, pants, pt(-28, -13), pt(10, -12),
                             max(5, int(16 * scale)))
            pygame.draw.line(self.screen, outfit, pt(-15, -20), pt(22, -24),
                             max(7, int(22 * scale)))
            pygame.draw.circle(self.screen, skin, pt(31, -27), max(5, int(14 * scale)))
            pygame.draw.arc(
                self.screen, hair,
                (int(x + 18 * scale), int(ground_y - 43 * scale),
                 int(29 * scale), int(28 * scale)),
                math.pi, math.tau, max(2, int(7 * scale))
            )
            if character == "boy":
                pygame.draw.circle(self.screen, shoe, pt(39, -28), max(2, int(2.4 * scale)))
                pygame.draw.circle(self.screen, shoe, pt(47, -28), max(2, int(2.4 * scale)))
            return

        bob = math.sin(phase * 2.0) * 2.2 * scale
        jump_lift = jumping * scale
        gy = ground_y - jump_lift
        # Ground shadow remains on the track while the character jumps.
        shadow_w = max(12, int((31 - min(jumping * 0.07, 15)) * scale * 2))
        pygame.draw.ellipse(
            self.screen, (18, 22, 28),
            (x - shadow_w // 2, ground_y - int(3 * scale),
             shadow_w, max(3, int(8 * scale)))
        )

        stride = math.sin(phase) * 13 * scale
        arm = math.sin(phase + math.pi) * 10 * scale
        hip = (x, int(gy - 34 * scale + bob))
        left_foot = (int(x - 10 * scale + stride), int(gy - 2 * scale))
        right_foot = (int(x + 10 * scale - stride), int(gy - 2 * scale))

        # Legs and shoes
        pygame.draw.line(self.screen, pants, hip, left_foot, max(5, int(11 * scale)))
        pygame.draw.line(self.screen, pants, hip, right_foot, max(5, int(11 * scale)))
        pygame.draw.ellipse(
            self.screen, shoe,
            (left_foot[0] - int(7 * scale), left_foot[1] - int(3 * scale),
             max(8, int(17 * scale)), max(5, int(8 * scale)))
        )
        pygame.draw.ellipse(
            self.screen, shoe,
            (right_foot[0] - int(7 * scale), right_foot[1] - int(3 * scale),
             max(8, int(17 * scale)), max(5, int(8 * scale)))
        )

        # Torso, neck and arms
        torso = pygame.Rect(
            int(x - 14 * scale), int(gy - 79 * scale + bob),
            max(12, int(28 * scale)), max(20, int(47 * scale))
        )
        pygame.draw.rect(self.screen, outfit, torso,
                         border_radius=max(4, int(9 * scale)))
        pygame.draw.line(
            self.screen, outfit_light,
            pt(-5, -72), pt(-5, -47), max(2, int(4 * scale))
        )
        shoulder_y = gy - 70 * scale + bob
        pygame.draw.line(
            self.screen, outfit, (x - int(11 * scale), int(shoulder_y)),
            (int(x - 26 * scale - arm), int(gy - 44 * scale)),
            max(4, int(8 * scale))
        )
        pygame.draw.line(
            self.screen, outfit, (x + int(11 * scale), int(shoulder_y)),
            (int(x + 26 * scale + arm), int(gy - 44 * scale)),
            max(4, int(8 * scale))
        )
        pygame.draw.circle(self.screen, skin, pt(-26 - arm / scale, -43),
                           max(3, int(5 * scale)))
        pygame.draw.circle(self.screen, skin, pt(26 + arm / scale, -43),
                           max(3, int(5 * scale)))

        # Head and hair
        head_center = (x, int(gy - 98 * scale + bob))
        head_r = max(7, int(16 * scale))
        pygame.draw.circle(self.screen, skin, head_center, head_r)
        pygame.draw.arc(
            self.screen, hair,
            (head_center[0] - head_r, head_center[1] - head_r - int(3 * scale),
             head_r * 2, head_r * 2),
            math.pi, math.tau, max(3, int(7 * scale))
        )
        pygame.draw.ellipse(
            self.screen, hair,
            (head_center[0] - head_r, head_center[1] - head_r,
             head_r * 2, max(5, int(11 * scale)))
        )

        if character == "girl":
            # Long black hair and a small pink hair tie.
            pygame.draw.ellipse(
                self.screen, hair,
                (head_center[0] + int(8 * scale),
                 head_center[1] - int(2 * scale),
                 max(5, int(10 * scale)), int(27 * scale))
            )
            pygame.draw.circle(
                self.screen, (255, 190, 215),
                (head_center[0] + int(13 * scale),
                 head_center[1] + int(17 * scale)),
                max(2, int(3 * scale))
            )
        else:
            # Round glasses are the boy's signature detail.
            lens_r = max(2, int(5.2 * scale))
            eye_y = head_center[1] + int(1 * scale)
            eye_dx = int(6 * scale)
            pygame.draw.circle(self.screen, (25, 30, 38),
                               (x - eye_dx, eye_y), lens_r, max(1, int(1.5 * scale)))
            pygame.draw.circle(self.screen, (25, 30, 38),
                               (x + eye_dx, eye_y), lens_r, max(1, int(1.5 * scale)))
            pygame.draw.line(self.screen, (25, 30, 38),
                             (x - int(1 * scale), eye_y),
                             (x + int(1 * scale), eye_y), max(1, int(1.5 * scale)))

    def draw_player(self, game):
        x = WIDTH / 2 + game.player_x * 205
        ground_y = HEIGHT - 88
        phase = time.monotonic() * (10.5 + game.speed * 0.20)
        self._draw_avatar(
            x, ground_y, 1.0, game.selected_character or "boy",
            phase=phase, jumping=game.jump_y,
            sliding=game.sliding_time > 0
        )

    def draw_camera_preview(self, controller_state, position, size):
        frame = controller_state.get("frame")
        x, y = position
        width, height = size
        if frame is not None:
            preview = cv2.resize(frame, (width, height))
            preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            preview_surface = pygame.surfarray.make_surface(preview.swapaxes(0, 1))
            self.screen.blit(preview_surface, (x, y))
        else:
            pygame.draw.rect(self.screen, (12, 18, 28),
                             (x, y, width, height), border_radius=6)
            self.text("WAITING FOR CAMERA", x + width // 2, y + height // 2,
                      YELLOW, self.small_font, center=True)
        pygame.draw.rect(self.screen, WHITE, (x, y, width, height), 2)

    def draw_selection_screen(self, game, controller_state):
        self.draw_background(game)
        shade = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        shade.fill((5, 10, 22, 175))
        self.screen.blit(shade, (0, 0))

        self.text("TRACK RUNNER", WIDTH / 2, 92, CYAN,
                  self.big_font, center=True)
        self.text("CHOOSE YOUR RUNNER", WIDTH / 2, 160, WHITE,
                  self.title_font, center=True)
        if not controller_state["calibrated"]:
            instruction = "SHOW BOTH OPEN PALMS TO CAMERA AND HOLD"
        else:
            instruction = "MOVE HEAD LEFT FOR BOY  |  RIGHT FOR GIRL"
        self.text(instruction, WIDTH / 2, 198,
                  (190, 205, 220), self.small_font, center=True)

        cards = [
            (pygame.Rect(190, 255, 320, 330), "boy", "BOY", (44, 112, 184)),
            (pygame.Rect(590, 255, 320, 330), "girl", "GIRL", (244, 91, 157)),
        ]
        candidate = controller_state.get("selection_candidate")
        for rect, key, label, accent in cards:
            selected = candidate == key
            border = GREEN if selected else accent
            pygame.draw.rect(self.screen, (18, 28, 44), rect, border_radius=22)
            pygame.draw.rect(self.screen, border, rect, 3, border_radius=22)
            self.text(label, rect.centerx, rect.y + 38, accent,
                      self.title_font, center=True)
            self._draw_avatar(rect.centerx, rect.y + 265, 1.55, key,
                              phase=time.monotonic() * 2.5)
            hint = "HOLD HEAD POSITION" if selected else "HEAD LEFT / RIGHT"
            self.text(hint, rect.centerx, rect.y + 310,
                      GREEN if selected else (180, 195, 210),
                      self.small_font, center=True)

        status = controller_state["status"]
        self.text(f"WEBCAM: {status[:30]}", WIDTH / 2, 630,
                  GREEN if status == "TRACKING" else YELLOW,
                  self.small_font, center=True)
        self.text(controller_state["action"], WIDTH / 2, 656,
                  WHITE, self.small_font, center=True)
        self.draw_camera_preview(controller_state, (18, 18), (192, 144))

    def draw_hud(self, game, controller_state):
        # Top translucent panels.
        panel = pygame.Surface((WIDTH, 78), pygame.SRCALPHA)
        panel.fill((8, 13, 23, 185))
        self.screen.blit(panel, (0, 0))

        self.text("TRACK RUNNER", 24, 12, CYAN, self.title_font)
        self.text(f"SCORE  {game.score:06d}", 360, 12, WHITE)
        self.text(f"COINS  {game.coins}", 590, 12, YELLOW)
        self.text(f"SPEED  {game.speed:04.1f}", 760, 12, WHITE)

        lane_names = {-1: "LEFT", 0: "CENTER", 1: "RIGHT"}
        self.text(
            f"LANE: {lane_names[game.lane]}",
            930, 15, GREEN, self.small_font
        )

        # Webcam preview (also shown on the character-selection screen).
        self.draw_camera_preview(controller_state, (18, 535), (192, 144))

        status = controller_state["status"]
        self.text(status[:27], 225, 550, GREEN if status == "TRACKING" else YELLOW, self.small_font)
        self.text(controller_state["action"], 225, 575, WHITE, self.small_font)
        self.text("A/D or LEFT/RIGHT: lane", 225, 610, WHITE, self.small_font)
        self.text("W/UP: jump     S/DOWN: slide", 225, 633, WHITE, self.small_font)

    def draw(self, game, controller_state):
        if not game.started:
            self.draw_selection_screen(game, controller_state)
            return

        self.draw_background(game)

        # Objects farther away are drawn first.
        for obj in sorted(game.objects, key=lambda item: item.z, reverse=True):
            if obj.z > MAX_Z + 20:
                continue

            if obj.kind == "train":
                self.draw_train(obj.lane, obj.z)
            elif obj.kind == "hurdle":
                self.draw_hurdle(obj.lane, obj.z)
            elif obj.kind == "overhead":
                self.draw_overhead(obj.lane, obj.z)
            elif obj.kind == "coin":
                self.draw_coin(obj.lane, obj.z)

        self.draw_player(game)
        self.draw_hud(game, controller_state)

        if not controller_state["calibrated"]:
            self.draw_center_panel(
                "STAND STILL",
                "Calibrating your normal head position...",
                YELLOW
            )

        if game.game_over:
            self.draw_center_panel(
                "GAME OVER",
                f"Score: {game.score}    Coins: {game.coins}    Press R to restart",
                RED
            )

    def draw_center_panel(self, title, subtitle, color):
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 115))
        self.screen.blit(overlay, (0, 0))

        panel = pygame.Rect(190, 245, WIDTH - 380, 190)
        pygame.draw.rect(
            self.screen, (13, 21, 33), panel, border_radius=18
        )
        pygame.draw.rect(
            self.screen, color, panel, 3, border_radius=18
        )

        self.text(title, WIDTH / 2, 300, color, self.big_font, center=True)
        self.text(
            subtitle, WIDTH / 2, 365, WHITE,
            self.small_font, center=True
        )


# ============================================================
# MAIN
# ============================================================

def main():
    pygame.init()
    pygame.display.set_caption("Track Runner - Hand Calibration")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()

    controller = PoseController()
    controller.start()

    game = RunnerGame()
    renderer = GameRenderer(screen)

    last_time = time.perf_counter()
    last_controller_state = {
        "frame": None,
        "status": "STARTING CAMERA",
        "calibrated": False,
        "action": "CALIBRATING",
        "lane_target": 0,
        "jump_count": 0,
        "squatting": False,
        "selection_candidate": None,
        "selection_commit": None,
        "restart_requested": False,
        "palms_visible": 0,
    }

    try:
        while True:
            now = time.perf_counter()
            dt = now - last_time
            last_time = now

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return

                    if event.key == pygame.K_r and game.game_over:
                        game.reset()

                    # Keyboard controls are kept for testing without webcam.
                    if game.started and event.key in (pygame.K_LEFT, pygame.K_a):
                        game.change_lane(-1)
                    elif game.started and event.key in (pygame.K_RIGHT, pygame.K_d):
                        game.change_lane(1)
                    elif game.started and event.key in (pygame.K_UP, pygame.K_w, pygame.K_SPACE):
                        game.jump()
                    elif game.started and event.key in (pygame.K_DOWN, pygame.K_s):
                        game.slide()

            last_controller_state = controller.get_state()

            if last_controller_state["restart_requested"]:
                game.reset()
                game.started = False
                game.selected_character = None
                controller.set_playing(False)

            selected_character = last_controller_state.get("selection_commit")
            if selected_character and not game.started:
                game.reset()
                game.selected_character = selected_character
                game.started = True
                controller.set_playing(True)

            if game.started and last_controller_state["calibrated"] and not game.game_over:
                # The webcam continuously selects the lane from the current
                # nose position; returning the head to center returns the runner
                # to the center lane as well.
                game.set_lane(last_controller_state["lane_target"])

                for _ in range(last_controller_state["jump_count"]):
                    game.jump()

                if last_controller_state["squatting"]:
                    game.slide()

            if game.started and last_controller_state["calibrated"]:
                game.update(dt)

            renderer.draw(game, last_controller_state)
            pygame.display.flip()
            clock.tick(FPS)

    finally:
        controller.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
