import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

def _coords(lm):
    return np.array([lm.x, lm.y])

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle

LEVEL_TOLERANCE = {
    "beginner": 15,
    "intermediate": 10,
    "advanced": 5
}

def check_pose(results, level="beginner"):
    if not results or not getattr(results, "pose_landmarks", None):
        return ""

    tolerance = LEVEL_TOLERANCE.get(level, 15)
    lm = results.pose_landmarks.landmark

    # choose midpoint for front-facing logic
    hip = (_coords(lm[mp_pose.PoseLandmark.LEFT_HIP.value]) +
           _coords(lm[mp_pose.PoseLandmark.RIGHT_HIP.value])) / 2
    knee = (_coords(lm[mp_pose.PoseLandmark.LEFT_KNEE.value]) +
            _coords(lm[mp_pose.PoseLandmark.RIGHT_KNEE.value])) / 2
    ankle = (_coords(lm[mp_pose.PoseLandmark.LEFT_ANKLE.value]) +
             _coords(lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value])) / 2
    shoulder = (_coords(lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value]) +
                _coords(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value])) / 2
    wrist = (_coords(lm[mp_pose.PoseLandmark.LEFT_WRIST.value]) +
             _coords(lm[mp_pose.PoseLandmark.RIGHT_WRIST.value])) / 2

    spine_angle = calculate_angle(knee, hip, shoulder)
    torso_angle = calculate_angle(hip, shoulder, wrist)
    leg_angle = calculate_angle(hip, knee, ankle)

    feedback = []

    # lying down check
    if spine_angle > 150 and leg_angle > 150:
        return "Not in Boat Pose"

    spine_ok = (35 - tolerance) < spine_angle < (65 + tolerance)
    chest_ok = (35 - tolerance) < torso_angle < (65 + tolerance)
    legs_ok = (100 - tolerance) < leg_angle <= (180 + tolerance)

    if not spine_ok:
        feedback.append("keep back straight")
    if not chest_ok:
        feedback.append("open chest")
    if not legs_ok:
        feedback.append("engage or lift your legs")

    # arms (approx check distance wrist-knee)
    hand_knee_dist = np.linalg.norm(wrist - knee)
    if hand_knee_dist > 0.14:
        feedback.append("raise arms together")

    if not feedback:
        return "correct"

    return "; ".join(feedback)
