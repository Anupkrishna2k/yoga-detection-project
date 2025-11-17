import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

def _coords(lm):
    return np.array([lm.x, lm.y, lm.z])

def calculate_angle(a, b, c):
    a, b, c = np.array(a[:2]), np.array(b[:2]), np.array(c[:2])
    ba, bc = a - b, c - b
    n1, n2 = np.linalg.norm(ba), np.linalg.norm(bc)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos = np.dot(ba, bc) / (n1 * n2)
    cos = np.clip(cos, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))

LEVEL_TOLERANCE = {
    "beginner": 25,
    "intermediate": 15,
    "advanced": 8
}

def check_pose(results, level="beginner"):
    if not results or not getattr(results, "pose_landmarks", None):
        return ""

    tol = LEVEL_TOLERANCE.get(level, 25)
    lm = results.pose_landmarks.landmark

    # collect keypoints
    L_el = _coords(lm[mp_pose.PoseLandmark.LEFT_ELBOW.value])
    R_el = _coords(lm[mp_pose.PoseLandmark.RIGHT_ELBOW.value])
    L_sh = _coords(lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value])
    R_sh = _coords(lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value])
    L_wr = _coords(lm[mp_pose.PoseLandmark.LEFT_WRIST.value])
    R_wr = _coords(lm[mp_pose.PoseLandmark.RIGHT_WRIST.value])
    L_hip = _coords(lm[mp_pose.PoseLandmark.LEFT_HIP.value])
    R_hip = _coords(lm[mp_pose.PoseLandmark.RIGHT_HIP.value])
    L_knee = _coords(lm[mp_pose.PoseLandmark.LEFT_KNEE.value])
    R_knee = _coords(lm[mp_pose.PoseLandmark.RIGHT_KNEE.value])
    L_ankle = _coords(lm[mp_pose.PoseLandmark.LEFT_ANKLE.value])
    R_ankle = _coords(lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value])

    arm_wrapped = abs(L_el[2] - R_el[2]) > 0.03
    leg_wrapped = abs(L_ankle[0] - R_knee[0]) < 0.06 or abs(R_ankle[0] - L_knee[0]) < 0.06

    squat_angle_L = calculate_angle(L_sh, L_hip, L_knee)
    squat_angle_R = calculate_angle(R_sh, R_hip, R_knee)
    if squat_angle_L is None or squat_angle_R is None:
        return ""
    squat_angle = (squat_angle_L + squat_angle_R) / 2.0

    SQUAT_MIN, SQUAT_MAX = 110 - tol, 130 + tol

    feedback = []

    if not arm_wrapped:
        feedback.append("wrap arms fully")
    if not leg_wrapped:
        feedback.append("wrap legs fully")
    if not (SQUAT_MIN <= squat_angle <= SQUAT_MAX):
        feedback.append("adjust your squat depth")

    if not feedback:
        return "correct"

    return "; ".join(feedback)
