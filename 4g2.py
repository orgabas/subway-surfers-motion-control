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

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "pose_landmarker_lite.task"
)

CAMERA_INDEX = 0
CALIBRATION_SECONDS = 2.0

# Gesture thresholds: normalized MediaPipe image coordinates.
# Smaller horizontal values = easier lane changes.
LEFT_OFFSET = 0.090
RIGHT_OFFSET = 0.090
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
    """Low-latency nose-gesture controller running outside the game loop."""

    def __init__(self):
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

        self.latest_frame = None
        self.status = "STARTING CAMERA"
        self.calibrated = False
        self.action_text = "CALIBRATING"

        # Timestamped event queues bridge the camera thread and game loop.
        # A slightly longer lifetime prevents valid commands being dropped
        # during a brief frame-rate or inference spike.
        self.jump_events = deque(maxlen=4)
        self.lane_target = 0  # -1 = left, 0 = center, 1 = right
        self.squatting = False

        self.baseline_x = None
        self.baseline_y = None

    def start(self):
        self.thread = threading.Thread(
            target=self._worker,
            name="PoseController",
            daemon=True
        )
        self.thread.start()

    def get_state(self):
        with self.lock:
            jump_count = sum(
                1 for stamp in self.jump_events
                if time.monotonic() - stamp <= 0.60
            )
            self.jump_events.clear()

            return {
                "frame": self.latest_frame,
                "status": self.status,
                "calibrated": self.calibrated,
                "action": self.action_text,
                "lane_target": self.lane_target,
                "jump_count": jump_count,
                "squatting": self.squatting,
            }

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def _worker(self):
        cap = None
        try:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(
                    "pose_landmarker_lite.task was not found beside game.py"
                )

            # Request a small, fresh frame to keep inference latency low.
            cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(CAMERA_INDEX)
            if not cap.isOpened():
                raise RuntimeError("Could not open webcam")

            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)

            BaseOptions = mp.tasks.BaseOptions
            PoseLandmarker = mp.tasks.vision.PoseLandmarker
            PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode

            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.45,
                min_pose_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )

            samples_x, samples_y = [], []
            calibration_start = None
            smooth_x = smooth_y = None
            last_valid_pose_time = 0.0
            lane_target = 0

            vertical_state = "STANDING"
            last_timestamp_ms = 0

            with PoseLandmarker.create_from_options(options) as landmarker:
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.004)
                        continue

                    frame = cv2.flip(frame, 1)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb
                    )

                    timestamp_ms = max(
                        last_timestamp_ms + 1,
                        time.monotonic_ns() // 1_000_000
                    )
                    last_timestamp_ms = timestamp_ms
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)

                    now = time.monotonic()
                    status = "NO PERSON"
                    action_text = "NO PERSON"
                    jump_event = False
                    squatting = False
                    nose_point = None

                    if result.pose_landmarks:
                        nose = result.pose_landmarks[0][0]
                        if nose.visibility > 0.42:
                            raw_x = float(nose.x)
                            raw_y = float(nose.y)
                            last_valid_pose_time = now

                            if smooth_x is None:
                                smooth_x, smooth_y = raw_x, raw_y
                            else:
                                # Fast adaptive EMA: responsive during movement,
                                # but still dampens small camera/landmark jitter.
                                dx_raw = abs(raw_x - smooth_x)
                                dy_raw = abs(raw_y - smooth_y)
                                motion = max(dx_raw, dy_raw)
                                alpha = min(0.92, max(0.68, 0.68 + motion * 4.5))
                                smooth_x += alpha * (raw_x - smooth_x)
                                smooth_y += alpha * (raw_y - smooth_y)

                            nose_point = (int(smooth_x * frame.shape[1]),
                                          int(smooth_y * frame.shape[0]))

                            if self.baseline_x is None:
                                if calibration_start is None:
                                    calibration_start = now
                                samples_x.append(smooth_x)
                                samples_y.append(smooth_y)
                                elapsed = now - calibration_start
                                status = (
                                    f"CALIBRATING "
                                    f"{max(0.0, CALIBRATION_SECONDS - elapsed):.1f}s"
                                )

                                if elapsed >= CALIBRATION_SECONDS and len(samples_x) >= 15:
                                    baseline_x = median(samples_x[-90:])
                                    baseline_y = median(samples_y[-90:])
                                    with self.lock:
                                        self.baseline_x = baseline_x
                                        self.baseline_y = baseline_y
                                        self.calibrated = True
                            else:
                                dx = smooth_x - self.baseline_x
                                dy = smooth_y - self.baseline_y

                                # Absolute-position lane control:
                                # head left  -> left lane (-1)
                                # head center -> center lane (0)
                                # head right -> right lane (+1)
                                # No edge detection, lock, re-arm or event queue.
                                if dx <= -LEFT_OFFSET:
                                    lane_target = -1
                                elif dx >= RIGHT_OFFSET:
                                    lane_target = 1
                                else:
                                    lane_target = 0

                                # Nose up = jump; nose down = slide.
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

                                squatting = vertical_state == "SQUATTING"
                                status = "TRACKING"
                                horizontal_label = {
                                    -1: "LEFT LANE",
                                    0: "CENTER LANE",
                                    1: "RIGHT LANE",
                                }[lane_target]
                                action_text = f"{vertical_state} | {horizontal_label}"

                    # If the player leaves the camera, release held actions
                    # and return the horizontal target to the center lane.
                    if now - last_valid_pose_time > 0.25:
                        squatting = False
                        vertical_state = "STANDING"
                        lane_target = 0

                    baseline_x = self.baseline_x
                    baseline_y = self.baseline_y
                    if baseline_x is not None and baseline_y is not None:
                        h, w = frame.shape[:2]

                        # Four gesture boundaries around the calibrated nose position:
                        # left/right = lane changes, up/down = jump/slide.
                        left_line = int((baseline_x - LEFT_OFFSET) * w)
                        right_line = int((baseline_x + RIGHT_OFFSET) * w)
                        top_line = int((baseline_y - JUMP_OFFSET) * h)
                        bottom_line = int((baseline_y + SQUAT_OFFSET) * h)

                        # Horizontal movement boundaries.
                        cv2.line(frame, (left_line, 0), (left_line, h),
                                 (255, 0, 255), 2)
                        cv2.line(frame, (right_line, 0), (right_line, h),
                                 (255, 0, 255), 2)

                        # Vertical movement boundaries.
                        cv2.line(frame, (0, top_line), (w, top_line),
                                 (0, 200, 255), 2)
                        cv2.line(frame, (0, bottom_line), (w, bottom_line),
                                 (0, 200, 255), 2)

                    # Live nose marker (smoothed coordinates used by the controller).
                    if nose_point is not None:
                        cv2.circle(frame, nose_point, 7, (0, 255, 0), -1)
                        cv2.circle(frame, nose_point, 11, (255, 255, 255), 2)

                    with self.lock:
                        self.latest_frame = frame
                        self.status = status
                        self.action_text = action_text
                        self.squatting = squatting
                        self.lane_target = lane_target
                        if jump_event:
                            self.jump_events.append(now)

        except Exception as exc:
            with self.lock:
                self.status = f"CAMERA ERROR: {exc}"
                self.action_text = "KEYBOARD MODE"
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
        self.huge_font = pygame.font.SysFont("arial", 76, bold=True)
        self.label_font = pygame.font.SysFont("arial", 13, bold=True)
        self._background = pygame.Surface((WIDTH, HEIGHT))
        self._make_background()

    def _make_background(self):
        """Build the static neon dusk skyline once; only the track animates."""
        horizon = 180
        for y in range(HEIGHT):
            t = min(1.0, y / float(HEIGHT))
            if y < horizon:
                c1, c2 = (8, 15, 34), (32, 48, 77)
                q = y / float(horizon)
            else:
                c1, c2 = (27, 39, 61), (13, 19, 31)
                q = (y - horizon) / float(HEIGHT - horizon)
            color = tuple(int(c1[i] * (1-q) + c2[i] * q) for i in range(3))
            pygame.draw.line(self._background, color, (0, y), (WIDTH, y))

        # Distant atmospheric glow.
        glow = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.ellipse(glow, (32, 177, 205, 28), (WIDTH//2-310, 92, 620, 180))
        pygame.draw.ellipse(glow, (112, 67, 181, 24), (WIDTH//2-520, 105, 1040, 170))
        self._background.blit(glow, (0, 0))

        # Moon / distant light source.
        pygame.draw.circle(self._background, (83, 133, 163), (WIDTH//2, 112), 34)
        pygame.draw.circle(self._background, (143, 207, 220), (WIDTH//2, 112), 25)
        pygame.draw.circle(self._background, (206, 237, 232), (WIDTH//2-7, 104), 5)

        rng = random.Random(21)
        x = -8
        while x < WIDTH + 8:
            bw = rng.randint(34, 82)
            bh = rng.randint(45, 145)
            base = rng.choice([(15, 27, 46), (18, 31, 51), (22, 35, 55)])
            building = pygame.Rect(x, horizon-bh, bw, bh)
            pygame.draw.rect(self._background, base, building)
            pygame.draw.line(self._background, (40, 66, 88), building.topleft,
                             (building.right, building.top), 2)
            # Sparse illuminated windows, fixed for a stable background.
            for wy in range(building.top+10, building.bottom-5, 14):
                for wx in range(building.left+7, building.right-4, 12):
                    if rng.random() < 0.30:
                        wc = rng.choice([(47, 126, 151), (177, 128, 75), (73, 91, 145)])
                        pygame.draw.rect(self._background, wc, (wx, wy, 4, 6), border_radius=1)
            x += bw + rng.randint(3, 10)

        # Horizon haze and distant city silhouettes.
        haze = pygame.Surface((WIDTH, 70), pygame.SRCALPHA)
        haze.fill((28, 115, 139, 34))
        self._background.blit(haze, (0, horizon-10))

    def _glow_line(self, surface, color, start, end, width=2, glow=7):
        layer = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.line(layer, (*color, 34), start, end, max(width+glow, 1))
        pygame.draw.line(layer, (*color, 75), start, end, max(width+2, 1))
        surface.blit(layer, (0, 0))
        pygame.draw.line(surface, color, start, end, width)

    def _rounded_panel(self, rect, fill=(8, 16, 31, 220), border=(76, 202, 220), radius=16, width=2):
        layer = pygame.Surface((rect.width+4, rect.height+4), pygame.SRCALPHA)
        pygame.draw.rect(layer, fill, (2, 2, rect.width, rect.height), border_radius=radius)
        pygame.draw.rect(layer, (*border, 210), (2, 2, rect.width, rect.height),
                         width, border_radius=radius)
        self.screen.blit(layer, (rect.x-2, rect.y-2))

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
        self.screen.blit(self._background, (0, 0))
        horizon = 180

        # Dark city-side ground with subtle perspective texture.
        pygame.draw.rect(self.screen, (12, 19, 30), (0, horizon, WIDTH, HEIGHT-horizon))
        for side in (-1, 1):
            edge_top = WIDTH//2 + side*45
            edge_bottom = WIDTH//2 + side*485
            pygame.draw.polygon(self.screen, (17, 29, 43), [
                (edge_top, horizon), (edge_top + side*30, horizon),
                (edge_bottom + side*80, HEIGHT), (edge_bottom, HEIGHT)
            ])
            # Repeating cyan guide lights on both sides of the track.
            for z in range(8, 101, 12):
                _, y, scale, curve = self.project(0, z)
                if y < horizon+5:
                    continue
                lx = WIDTH/2 - (52 + curve*405)
                rx = WIDTH/2 + (52 + curve*405)
                size = max(2, int(3*scale))
                for px in (lx, rx):
                    pygame.draw.circle(self.screen, (22, 116, 145),
                                       (int(px), int(y-14*scale)), size+2)
                    pygame.draw.circle(self.screen, (78, 224, 235),
                                       (int(px), int(y-14*scale)), size)

        # Main track bed with layered shoulders.
        track = [(WIDTH//2-48, horizon), (WIDTH//2+48, horizon),
                 (WIDTH//2+390, HEIGHT), (WIDTH//2-390, HEIGHT)]
        pygame.draw.polygon(self.screen, (20, 29, 43), track)
        pygame.draw.polygon(self.screen, (35, 47, 61), [
            (WIDTH//2-43, horizon), (WIDTH//2+43, horizon),
            (WIDTH//2+355, HEIGHT), (WIDTH//2-355, HEIGHT)
        ])
        pygame.draw.polygon(self.screen, (26, 34, 47), [
            (WIDTH//2-31, horizon), (WIDTH//2+31, horizon),
            (WIDTH//2+330, HEIGHT), (WIDTH//2-330, HEIGHT)
        ])

        # Lane boundaries and neon outer edges.
        for offset in (-1.0, -0.333, 0.333, 1.0):
            top_x = WIDTH/2 + offset*43
            bottom_x = WIDTH/2 + offset*355
            color = (47, 87, 105) if abs(offset) < 0.9 else (47, 194, 211)
            self._glow_line(self.screen, color, (int(top_x), horizon),
                            (int(bottom_x), HEIGHT), 2 if abs(offset)<0.9 else 3, 7)

        # Six polished rails with bright inner highlights.
        for lane_center in (-0.66, 0, 0.66):
            for rail_offset in (-0.16, 0.16):
                top_x = WIDTH/2 + (lane_center+rail_offset)*43
                bottom_x = WIDTH/2 + (lane_center+rail_offset)*355
                pygame.draw.line(self.screen, (8, 15, 25),
                                 (int(top_x+4), horizon), (int(bottom_x+4), HEIGHT), 8)
                pygame.draw.line(self.screen, (110, 142, 158),
                                 (int(top_x), horizon), (int(bottom_x), HEIGHT), 4)
                pygame.draw.line(self.screen, (207, 229, 232),
                                 (int(top_x-1), horizon), (int(bottom_x-1), HEIGHT), 1)

        # Animated sleepers, denser and brighter near the player.
        offset = (game.distance*1.35) % 7.5
        z = offset
        while z < MAX_Z:
            depth = 1.0-z/MAX_Z
            curve = depth**1.55
            y = horizon + curve*500
            half = 40 + curve*322
            thickness = max(1, int(1+curve*8))
            shade = int(47 + curve*35)
            pygame.draw.line(self.screen, (9, 15, 24),
                             (int(WIDTH/2-half), int(y+2)),
                             (int(WIDTH/2+half), int(y+2)), thickness+2)
            pygame.draw.line(self.screen, (shade, shade+8, shade+13),
                             (int(WIDTH/2-half), int(y)),
                             (int(WIDTH/2+half), int(y)), thickness)
            z += 7.5

        # Soft vignette keeps attention on the center lane.
        vignette = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.rect(vignette, (0, 0, 0, 34), (0, 0, WIDTH, HEIGHT), 18)
        self.screen.blit(vignette, (0, 0))

    def draw_train(self, lane, z):
        x, y, scale, curve = self.project(lane, z)
        width = max(5, int(108*scale))
        height = max(8, int(184*scale))
        radius = max(3, int(10*scale))
        rect = pygame.Rect(int(x-width/2), int(y-height), width, height)

        # Ground shadow and cyan underglow.
        shadow = pygame.Surface((max(8, width+34), max(8, int(20*scale)+12)), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, 100), shadow.get_rect())
        self.screen.blit(shadow, (int(x-shadow.get_width()/2), int(y-8*scale)))
        pygame.draw.ellipse(self.screen, (20, 116, 142),
                            (int(x-width*.43), int(y-8*scale), int(width*.86), max(3, int(7*scale))))

        pygame.draw.rect(self.screen, (5, 12, 23), rect.inflate(6, 5), border_radius=radius+2)
        pygame.draw.rect(self.screen, (26, 45, 64), rect, border_radius=radius)
        pygame.draw.rect(self.screen, (55, 107, 139),
                         (rect.x+max(2,int(5*scale)), rect.y+max(2,int(7*scale)),
                          max(2,rect.width-max(4,int(10*scale))), max(2,int(48*scale))),
                         border_radius=max(2,int(6*scale)))

        # Panoramic windshield with split reflections.
        win = pygame.Rect(int(x-width*.36), int(y-height+int(15*scale)),
                          max(2,int(width*.72)), max(2,int(42*scale)))
        pygame.draw.rect(self.screen, (8, 27, 43), win, border_radius=max(2,int(5*scale)))
        pygame.draw.rect(self.screen, (87, 185, 208), win, max(1,int(2*scale)),
                         border_radius=max(2,int(5*scale)))
        pygame.draw.line(self.screen, (169, 229, 235),
                         (win.centerx, win.y+2), (win.centerx, win.bottom-2), max(1,int(2*scale)))
        pygame.draw.line(self.screen, (128, 205, 219),
                         (win.x+3, win.y+int(7*scale)), (win.centerx-3, win.y+int(7*scale)), 1)

        # Front panel, headlights and bumper.
        panel_y = rect.y + int(height*.58)
        pygame.draw.rect(self.screen, (38, 63, 83),
                         (rect.x+2, panel_y, max(2,width-4), max(2,int(height*.25))),
                         border_radius=max(2,int(4*scale)))
        light_r = max(1,int(4*scale))
        for lx in (rect.x+int(width*.18), rect.right-int(width*.18)):
            pygame.draw.circle(self.screen, (255, 232, 166), (lx, panel_y+int(9*scale)), light_r+1)
            pygame.draw.circle(self.screen, (255, 255, 224), (lx, panel_y+int(9*scale)), light_r)
        pygame.draw.rect(self.screen, (119, 161, 177),
                         (rect.x, rect.bottom-max(2,int(13*scale)), rect.width, max(2,int(13*scale))),
                         border_radius=max(1,int(3*scale)))
        pygame.draw.rect(self.screen, (4, 10, 18), rect, max(1,int(2*scale)), border_radius=radius)

    def draw_hurdle(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        width = max(4, int(90*scale))
        height = max(4, int(48*scale))
        rect = pygame.Rect(int(x-width/2), int(y-height), width, height)
        pygame.draw.ellipse(self.screen, (7, 12, 20),
                            (int(x-width*.62), int(y-4*scale), int(width*1.24), max(3,int(12*scale))))
        pygame.draw.rect(self.screen, (79, 40, 30), rect.inflate(4, 3), border_radius=max(2,int(6*scale)))
        pygame.draw.rect(self.screen, (202, 91, 42), rect, border_radius=max(2,int(6*scale)))
        pygame.draw.rect(self.screen, (255, 177, 78),
                         (rect.x, rect.y, rect.width, max(2,int(9*scale))),
                         border_radius=max(1,int(3*scale)))
        # Reflective diagonal safety stripes.
        stripe_w = max(2,int(8*scale))
        for i in range(1, 6):
            sx = rect.x + i*rect.width//6
            pygame.draw.line(self.screen, (255, 218, 145),
                             (sx, rect.y+int(12*scale)),
                             (sx-stripe_w, rect.bottom-int(3*scale)), max(1,int(3*scale)))
        pygame.draw.rect(self.screen, (58, 31, 29), rect, max(1,int(2*scale)),
                         border_radius=max(2,int(6*scale)))

    def draw_overhead(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        width = max(5, int(110*scale))
        post_h = max(5, int(112*scale))
        bar_h = max(3, int(19*scale))
        top_y = int(y-post_h)
        left = int(x-width/2)
        post_w = max(2,int(10*scale))

        pygame.draw.ellipse(self.screen, (6, 12, 20),
                            (int(x-width*.60), int(y-4*scale), int(width*1.2), max(3,int(10*scale))))
        pygame.draw.rect(self.screen, (89, 34, 48), (left, top_y, post_w, post_h),
                         border_radius=max(1,int(2*scale)))
        pygame.draw.rect(self.screen, (89, 34, 48),
                         (left+width-post_w, top_y, post_w, post_h),
                         border_radius=max(1,int(2*scale)))
        bar = pygame.Rect(left, top_y, width, bar_h)
        pygame.draw.rect(self.screen, (111, 34, 54), bar.inflate(3, 3), border_radius=max(2,int(5*scale)))
        pygame.draw.rect(self.screen, (225, 65, 78), bar, border_radius=max(2,int(4*scale)))
        pygame.draw.rect(self.screen, (255, 191, 111),
                         (bar.x, bar.y, bar.width, max(2,int(4*scale))),
                         border_radius=max(1,int(2*scale)))
        # Small warning lights along the beam.
        for i in range(3):
            lx = bar.x + int((i+1)*bar.width/4)
            pygame.draw.circle(self.screen, (255, 226, 151),
                               (lx, bar.centery), max(1,int(2.5*scale)))

    def draw_coin(self, lane, z):
        x, y, scale, _ = self.project(lane, z)
        phase = time.monotonic()*7.0 + z*0.08
        radius = max(2, int(12*scale))
        center = (int(x), int(y-38*scale + math.sin(phase)*2.5*scale))
        width = max(2, int(radius*(0.30 + 0.70*abs(math.cos(phase)))))
        halo = pygame.Surface((radius*5+8, radius*5+8), pygame.SRCALPHA)
        pygame.draw.circle(halo, (255, 190, 45, 34), halo.get_rect().center, radius*2)
        self.screen.blit(halo, (center[0]-halo.get_width()//2, center[1]-halo.get_height()//2))
        pygame.draw.ellipse(self.screen, (113, 65, 13),
                            (center[0]-width-2, center[1]-radius-2, (width+2)*2, (radius+2)*2))
        pygame.draw.ellipse(self.screen, (255, 179, 35),
                            (center[0]-width, center[1]-radius, width*2, radius*2))
        pygame.draw.ellipse(self.screen, (255, 232, 133),
                            (center[0]-max(1,width//2), center[1]-int(radius*.72),
                             max(2,width), max(2,int(radius*1.44))), max(1,int(scale*1.5)))
        pygame.draw.line(self.screen, (255, 248, 197),
                         (center[0], center[1]-int(radius*.55)),
                         (center[0], center[1]+int(radius*.55)), max(1,int(scale*1.5)))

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

    def draw_selection_screen(self, game, controller_state):
        self.draw_background(game)
        shade = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        shade.fill((3, 8, 20, 135))
        self.screen.blit(shade, (0, 0))

        # Title with subtle offset glow.
        self.text("TRACK RUNNER", WIDTH/2+2, 83, (20, 128, 158), self.big_font, center=True)
        self.text("TRACK RUNNER", WIDTH/2, 78, (108, 239, 244), self.big_font, center=True)
        self.text("RUN • DODGE • SURVIVE", WIDTH/2, 132, (190, 213, 230), self.label_font, center=True)
        self.text("CHOOSE YOUR RUNNER", WIDTH/2, 183, WHITE, self.title_font, center=True)
        self.text("Select a character to enter the track", WIDTH/2, 216,
                  (157, 181, 204), self.small_font, center=True)

        cards = [
            (pygame.Rect(190, 270, 320, 320), "boy", "BOY",
             "ROUND GLASSES  •  BLUE GEAR", (51, 184, 224)),
            (pygame.Rect(590, 270, 320, 320), "girl", "GIRL",
             "PINK GEAR  •  LONG HAIR", (244, 105, 177)),
        ]
        mouse_pos = pygame.mouse.get_pos()
        for rect, key, label, subtitle, accent in cards:
            hovered = rect.collidepoint(mouse_pos)
            border = (220, 250, 255) if hovered else accent
            panel = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            pygame.draw.rect(panel, (7, 18, 34, 224), panel.get_rect(), border_radius=24)
            pygame.draw.rect(panel, (*border, 235), panel.get_rect(), 2 if not hovered else 3,
                             border_radius=24)
            pygame.draw.rect(panel, (*accent, 35), (12, 12, rect.width-24, 5), border_radius=3)
            self.screen.blit(panel, rect.topleft)
            self.text(label, rect.centerx, rect.y+43, accent, self.title_font, center=True)
            self._draw_avatar(rect.centerx, rect.y+238, 1.55, key,
                              phase=time.monotonic()*2.5)
            self.text(subtitle, rect.centerx, rect.y+278, WHITE, self.label_font, center=True)
            pill = pygame.Rect(rect.centerx-76, rect.y+294, 152, 27)
            pygame.draw.rect(self.screen, (*accent, 35), pill, border_radius=13)
            pygame.draw.rect(self.screen, accent, pill, 1, border_radius=13)
            self.text("CLICK TO PLAY", rect.centerx, pill.centery, accent, self.label_font, center=True)

        status = controller_state["status"]
        status_color = (87, 231, 160) if status == "TRACKING" else (255, 202, 93)
        status_panel = pygame.Rect(300, 625, 500, 42)
        self._rounded_panel(status_panel, fill=(6, 15, 29, 220), border=status_color, radius=14, width=1)
        self.text(f"WEBCAM  •  {status[:28]}", WIDTH/2, 646, status_color,
                  self.small_font, center=True)
        self.text("PRESS 1 / 2 TO SELECT     •     ESC TO EXIT", WIDTH/2, 686,
                  (148, 172, 194), self.label_font, center=True)

    def draw_hud(self, game, controller_state):
        # Compact glass-style top bar.
        top = pygame.Surface((WIDTH, 82), pygame.SRCALPHA)
        pygame.draw.rect(top, (4, 10, 23, 222), (0, 0, WIDTH, 82))
        pygame.draw.line(top, (52, 179, 198, 180), (0, 80), (WIDTH, 80), 2)
        self.screen.blit(top, (0, 0))

        self.text("TRACK", 22, 13, (112, 232, 239), self.title_font)
        self.text("RUNNER", 22, 43, (185, 205, 224), self.label_font)

        # Four data tiles.
        tiles = [
            (pygame.Rect(220, 13, 190, 55), "SCORE", f"{game.score:07d}", (235, 244, 250)),
            (pygame.Rect(425, 13, 145, 55), "COINS", f"{game.coins:03d}", (255, 207, 75)),
            (pygame.Rect(585, 13, 155, 55), "SPEED", f"{game.speed:04.1f}", (104, 224, 238)),
        ]
        for rect, label, value, color in tiles:
            self._rounded_panel(rect, fill=(10, 22, 39, 190), border=(47, 87, 111), radius=10, width=1)
            self.text(label, rect.x+12, rect.y+7, (132, 160, 184), self.label_font)
            self.text(value, rect.x+12, rect.y+25, color, self.font)

        lane_names = {-1: "LEFT", 0: "CENTER", 1: "RIGHT"}
        lane_rect = pygame.Rect(770, 13, 142, 55)
        self._rounded_panel(lane_rect, fill=(10, 22, 39, 190), border=(47, 87, 111), radius=10, width=1)
        self.text("CURRENT LANE", lane_rect.centerx, lane_rect.y+11,
                  (132, 160, 184), self.label_font, center=True)
        self.text(lane_names[game.lane], lane_rect.centerx, lane_rect.y+36,
                  (90, 231, 165), self.small_font, center=True)

        # Lane position indicator.
        for i, lane in enumerate((-1, 0, 1)):
            cx = 952 + i*42
            color = (90, 231, 165) if lane == game.lane else (53, 76, 94)
            pygame.draw.circle(self.screen, color, (cx, 40), 10 if lane == game.lane else 7)
            if lane == game.lane:
                pygame.draw.circle(self.screen, (220, 255, 240), (cx, 40), 3)

        # Camera card, including the controller's existing visual guides.
        cam_rect = pygame.Rect(18, 510, 204, 169)
        self._rounded_panel(cam_rect, fill=(5, 13, 25, 235), border=(63, 184, 203), radius=13, width=2)
        self.text("MOTION TRACKING", cam_rect.x+12, cam_rect.y+8,
                  (132, 222, 231), self.label_font)
        frame = controller_state["frame"]
        if frame is not None:
            preview = cv2.resize(frame, (180, 118))
            preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            preview_surface = pygame.surfarray.make_surface(preview.swapaxes(0, 1))
            self.screen.blit(preview_surface, (cam_rect.x+12, cam_rect.y+31))
            pygame.draw.rect(self.screen, (113, 188, 202),
                             (cam_rect.x+12, cam_rect.y+31, 180, 118), 1)
        else:
            self.text("WAITING FOR CAMERA", cam_rect.centerx, cam_rect.centery+10,
                      (163, 183, 199), self.label_font, center=True)

        status = controller_state["status"]
        status_color = (90, 231, 165) if status == "TRACKING" else (255, 199, 91)
        self._rounded_panel(pygame.Rect(240, 570, 300, 48), fill=(5, 13, 25, 220),
                            border=(48, 86, 108), radius=12, width=1)
        self.text("CAMERA STATUS", 255, 578, (130, 157, 181), self.label_font)
        self.text(status[:25], 255, 595, status_color, self.small_font)

        self._rounded_panel(pygame.Rect(240, 628, 420, 42), fill=(5, 13, 25, 210),
                            border=(48, 86, 108), radius=11, width=1)
        self.text(controller_state["action"][:38], 255, 641, WHITE, self.small_font)
        self.text("A/D  MOVE     W/SPACE  JUMP     S  SLIDE", 700, 641,
                  (172, 192, 209), self.label_font)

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
                f"SCORE  {game.score:07d}     •     COINS  {game.coins:03d}",
                RED
            )

    def draw_center_panel(self, title, subtitle, color):
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill((1, 5, 14, 172))
        self.screen.blit(overlay, (0, 0))

        panel = pygame.Rect(190, 238, WIDTH-380, 210)
        glow = pygame.Surface((panel.width+50, panel.height+50), pygame.SRCALPHA)
        pygame.draw.rect(glow, (*color, 30), glow.get_rect(), border_radius=28)
        self.screen.blit(glow, (panel.x-25, panel.y-25))
        self._rounded_panel(panel, fill=(7, 17, 32, 246), border=color, radius=22, width=3)
        pygame.draw.line(self.screen, (*color,), (panel.x+38, panel.y+18),
                         (panel.right-38, panel.y+18), 2)

        self.text(title, WIDTH/2+2, 306+2, (9, 20, 34), self.big_font, center=True)
        self.text(title, WIDTH/2, 306, color, self.big_font, center=True)
        self.text(subtitle, WIDTH/2, 376, (221, 233, 243), self.small_font, center=True)
        if title == "GAME OVER":
            self.text("PRESS  R  TO RUN AGAIN", WIDTH/2, 414,
                      (112, 228, 235), self.label_font, center=True)
        else:
            self.text("KEEP YOUR HEAD IN THE CAMERA FRAME", WIDTH/2, 414,
                      (112, 228, 235), self.label_font, center=True)

# ============================================================
# MAIN
# ============================================================

def main():
    pygame.init()
    pygame.display.set_caption("Track Runner - Choose Your Runner")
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
    }

    try:
        while True:
            now = time.perf_counter()
            dt = now - last_time
            last_time = now

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return

                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and not game.started:
                    mx, my = event.pos
                    if 190 <= mx <= 510 and 255 <= my <= 585:
                        game.selected_character = "boy"
                        game.started = True
                    elif 590 <= mx <= 910 and 255 <= my <= 585:
                        game.selected_character = "girl"
                        game.started = True

                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return

                    if not game.started:
                        if event.key == pygame.K_1:
                            game.selected_character = "boy"
                            game.started = True
                        elif event.key == pygame.K_2:
                            game.selected_character = "girl"
                            game.started = True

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
