import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    norm_ba, norm_bc = np.linalg.norm(ba), np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return None
    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

def get_coords(landmarks, i):
    try:
        lm = landmarks[i]
        return np.array([lm.x, lm.y])
    except:
        return None

LEVEL_TOLERANCE = {
    "beginner": 12,
    "intermediate": 8,
    "advanced": 5
}

def check_pose(results, level="intermediate"):
    if not results or not getattr(results, "pose_landmarks", None):
        return ""

    landmarks = results.pose_landmarks.landmark

    # pick side by shoulder z
    try:
        use_left = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].z < landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].z
    except:
        use_left = True

    if use_left:
        shoulder = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_SHOULDER.value)
        elbow = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_ELBOW.value)
        wrist = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_WRIST.value)
        hip = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_HIP.value)
        knee = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_KNEE.value)
        ankle = get_coords(landmarks, mp_pose.PoseLandmark.LEFT_ANKLE.value)
    else:
        shoulder = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_SHOULDER.value)
        elbow = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_ELBOW.value)
        wrist = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_WRIST.value)
        hip = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_HIP.value)
        knee = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_KNEE.value)
        ankle = get_coords(landmarks, mp_pose.PoseLandmark.RIGHT_ANKLE.value)

    if any(v is None for v in [shoulder, elbow, wrist, hip, knee, ankle]):
        return ""

    elbow_angle = calculate_angle(shoulder, elbow, wrist)
    hip_angle = calculate_angle(shoulder, hip, knee)
    knee_angle = calculate_angle(hip, knee, ankle)

    if elbow_angle is None or hip_angle is None or knee_angle is None:
        return ""

    tol = LEVEL_TOLERANCE.get(level.lower(), 8)

    corrections = []

    low, high = (75 - tol, 125 + tol)
    if not (low <= elbow_angle <= high):
        corrections.append("align elbows under shoulders")

    low, high = (70 - tol, 115 + tol)
    if not (low <= hip_angle <= high):
        corrections.append("lift hips slightly")

    low, high = (160 - tol, 180 + tol)
    if not (low <= knee_angle <= high):
        corrections.append("soften knees or engage legs")

    if not corrections:
        return "correct"

    return "; ".join(corrections)
