import cv2
import mediapipe as mp
import time
import numpy as np
import threading


class EyeCareCaretaker:
    def __init__(self):
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        # Eye aspect ratio thresholds (adjusted for MediaPipe layout)
        self.EAR_THRESHOLD = 0.22
        self.CONSECUTIVE_FRAMES = 2

        # Counters
        self.blink_counter = 0
        self.total_blinks = 0
        self.start_time = time.time()

        # Posture references (Y-coordinates of nose vs shoulders)
        self.initial_nose_y = None
        self.POSTURE_THRESHOLD = 0.06  # Deviation limit

        # Alert flags
        self.last_alert_time = 0
        self.alert_cooldown = 10  # seconds

    def calculate_ear(self, landmarks, eye_points):
        """Calculate the Eye Aspect Ratio (EAR) using precise MediaPipe pairing."""
        # eye_points dictionary mapping: {p1, p2, p3, p4, p5, p6}
        # Vertical distances
        p2_p6 = np.linalg.norm(
            landmarks[eye_points['p2']] - landmarks[eye_points['p6']])
        p3_p5 = np.linalg.norm(
            landmarks[eye_points['p3']] - landmarks[eye_points['p5']])
        # Horizontal distance
        p1_p4 = np.linalg.norm(
            landmarks[eye_points['p1']] - landmarks[eye_points['p4']])

        # EAR formula
        ear = (p2_p6 + p3_p5) / (2.0 * p1_p4)
        return ear

    def trigger_voice_alert(self, text):
        """Asynchronously triggers a non-blocking voice alert."""
        current_time = time.time()
        if current_time - self.last_alert_time > self.alert_cooldown:
            self.last_alert_time = current_time
            # Non-blocking audio cue using system beep sequence

            def beep():
                import sys
                for _ in range(2):
                    sys.stdout.write('\a')
                    sys.stdout.flush()
                    time.sleep(0.2)
            threading.Thread(target=beep, daemon=True).start()

    def run(self):
        # Precise perimeter map for MediaPipe Face Mesh coordinates
        LEFT_EYE_MAP = {'p1': 362, 'p2': 385,
                        'p3': 387, 'p4': 263, 'p5': 373, 'p6': 380}
        RIGHT_EYE_MAP = {'p1': 33,  'p2': 160,
                         'p3': 158, 'p4': 133, 'p5': 153, 'p6': 144}

        # Aggregate lists for rendering the bounding circles on screen
        LEFT_EYE_IDXS = list(LEFT_EYE_MAP.values())
        RIGHT_EYE_IDXS = list(RIGHT_EYE_MAP.values())
        NOSE_TIP = 1

        cap = cv2.VideoCapture(0)
        print("Initializing Caretaker... Press 'q' to exit.")
        print("Sit straight and look at the camera to calibrate baseline posture.")

        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            # Optimize performance by making image write-locked
            frame.flags.writeable = False
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(frame)

            # Revert color space for rendering landmarks
            frame.flags.writeable = True
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            h, w, _ = frame.shape

            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    # Extract raw pixel coordinates
                    coords = np.array([(lm.x * w, lm.y * h)
                                      for lm in face_landmarks.landmark])

                    # Calculate EAR for both eyes with correct mapping dictionary
                    left_ear = self.calculate_ear(coords, LEFT_EYE_MAP)
                    right_ear = self.calculate_ear(coords, RIGHT_EYE_MAP)
                    avg_ear = (left_ear + right_ear) / 2.0

                    # Blink Detection Logic
                    if avg_ear < self.EAR_THRESHOLD:
                        self.blink_counter += 1
                    else:
                        if self.blink_counter >= self.CONSECUTIVE_FRAMES:
                            self.total_blinks += 1
                        self.blink_counter = 0

                    # Posture Monitoring Logic
                    nose_y = face_landmarks.landmark[NOSE_TIP].y
                    if self.initial_nose_y is None:
                        # Calibrate initial setup after 3 seconds of buffer stability
                        if time.time() - self.start_time > 3:
                            self.initial_nose_y = nose_y
                    else:
                        # If nose drops down significantly, user is slouching
                        if nose_y - self.initial_nose_y > self.POSTURE_THRESHOLD:
                            cv2.putText(frame, "POSTURE WARNING: Slouching Detected!", (30, 100),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                            self.trigger_voice_alert("Fix your posture")

                    # Draw Eye Contours visually on screen
                    for idx in LEFT_EYE_IDXS + RIGHT_EYE_IDXS:
                        cv2.circle(frame, (int(coords[idx][0]), int(
                            coords[idx][1])), 2, (0, 255, 0), -1)

            # Calculate session stats (Blinks per Minute)
            elapsed_minutes = (time.time() - self.start_time) / 60.0
            bpm = int(self.total_blinks /
                      elapsed_minutes) if elapsed_minutes > 0.1 else 0

            # Low Blink Rate Alert (Typical target is >12 BPM)
            if elapsed_minutes > 0.5 and bpm < 10:
                cv2.putText(frame, "HEALTH WARNING: Blink Rate Too Low!", (30, 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

            # HUD Display Elements
            cv2.putText(frame, f"Total Blinks: {self.total_blinks}", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(frame, f"Blink Rate: {bpm} BPM", (30, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            # Display UI window
            cv2.imshow('Smart Workspace Eye-Care Caretaker', frame)

            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    caretaker = EyeCareCaretaker()
    caretaker.run()
