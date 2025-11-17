import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

def _coords(lm):
    return np.array([lm.x, lm.y])

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    n1, n2 = np.linalg.norm(ba), np.linalg.norm(bc)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos = np.dot(ba, bc) / (n1 * n2)
    cos = np.clip(cos, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))

LEVEL_TOL = {
    "beginner": {"elbow": 20, "hip": 18, "knee": 8},
    "intermediate": {"elbow": 12, "hip": 12, "knee": 5},
    "advanced": {"elbow": 8, "hip": 8, "knee": 3}
}

IDEAL = {
    "elbow": (100, 130),
    "hip":   (85, 110),
    "knee":  (160, 180)
}

def check_pose(results, level="intermediate"):
    if not results or not getattr(results, "pose_landmarks", None):
        return ""

    landmarks = results.pose_landmarks.landmark

    # choose side based on shoulder depth (smaller z => closer)
    try:
        left_sh_z = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].z
        right_sh_z = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].z
        use_left = left_sh_z < right_sh_z
    except Exception:
        use_left = True

    if use_left:
        shoulder = _coords(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value])
        elbow = _coords(landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value])
        wrist   = _coords(landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value])
        hip     = _coords(landmarks[mp_pose.PoseLandmark.LEFT_HIP.value])
        knee    = _coords(landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value])
        ankle   = _coords(landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value])
    else:
        shoulder = _coords(landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value])
        elbow = _coords(landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value])
        wrist   = _coords(landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value])
        hip     = _coords(landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value])
        knee    = _coords(landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value])
        ankle   = _coords(landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value])

    if any(v is None for v in (shoulder, elbow, wrist, hip, knee, ankle)):
        return ""

    elbow_angle = calculate_angle(shoulder, elbow, wrist)
    hip_angle   = calculate_angle(shoulder, hip, knee)
    knee_angle  = calculate_angle(hip, knee, ankle)

    if elbow_angle is None or hip_angle is None or knee_angle is None:
        return ""

    lvl = (level or "intermediate").lower()
    tol = LEVEL_TOL.get(lvl, LEVEL_TOL["intermediate"])

    corrections = []

    low, high = IDEAL["elbow"][0] - tol["elbow"], IDEAL["elbow"][1] + tol["elbow"]
    if not (low <= elbow_angle <= high):
        corrections.append("adjust elbow position")

    low, high = IDEAL["hip"][0] - tol["hip"], IDEAL["hip"][1] + tol["hip"]
    if not (low <= hip_angle <= high):
        corrections.append("adjust hip height")

    low, high = IDEAL["knee"][0] - tol["knee"], IDEAL["knee"][1] + tol["knee"]
    if not (low <= knee_angle <= high):
        corrections.append("keep legs straight")

    if not corrections:
        return "correct"

    return "; ".join(corrections)
