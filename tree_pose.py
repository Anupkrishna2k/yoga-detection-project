import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

def calculate_angle(a, b, c):
    a, b, c = np.array(a[:2]), np.array(b[:2]), np.array(c[:2])
    ba, bc = a - b, c - b
    if np.linalg.norm(ba) < 1e-6 or np.linalg.norm(bc) < 1e-6:
        return None
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    cos = np.clip(cos, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))

def xy(landmarks, idx):
    try:
        p = landmarks[idx]
        return np.array([p.x, p.y])
    except:
        return None

LEVEL_TOL = {
    "beginner": 20,
    "intermediate": 12,
    "advanced": 7
}

IDEAL = {
    "torso": (85, 95),
    "standing_leg": (160, 180),
    "arm_raise": (70, 160),
}

def check_pose(results, level="beginner"):
    if not results or not getattr(results, "pose_landmarks", None):
        return ""

    lm = results.pose_landmarks.landmark
    level = (level or "beginner").lower()
    tol = LEVEL_TOL.get(level, 15)

    Lw = xy(lm, mp_pose.PoseLandmark.LEFT_WRIST.value)
    Rw = xy(lm, mp_pose.PoseLandmark.RIGHT_WRIST.value)
    Le = xy(lm, mp_pose.PoseLandmark.LEFT_ELBOW.value)
    Re = xy(lm, mp_pose.PoseLandmark.RIGHT_ELBOW.value)
    Ls = xy(lm, mp_pose.PoseLandmark.LEFT_SHOULDER.value)
    Rs = xy(lm, mp_pose.PoseLandmark.RIGHT_SHOULDER.value)
    Lh = xy(lm, mp_pose.PoseLandmark.LEFT_HIP.value)
    Rh = xy(lm, mp_pose.PoseLandmark.RIGHT_HIP.value)
    Lk = xy(lm, mp_pose.PoseLandmark.LEFT_KNEE.value)
    Rk = xy(lm, mp_pose.PoseLandmark.RIGHT_KNEE.value)
    La = xy(lm, mp_pose.PoseLandmark.LEFT_ANKLE.value)
    Ra = xy(lm, mp_pose.PoseLandmark.RIGHT_ANKLE.value)

    pts = [Lw, Rw, Le, Re, Ls, Rs, Lh, Rh, Lk, Rk, La, Ra]
    if any(p is None for p in pts):
        return ""

    corrections = []

    L_ank_y = Lh[1] - La[1]
    R_ank_y = Rh[1] - Ra[1]

    left_foot_lifted = L_ank_y > 0.05
    right_foot_lifted = R_ank_y > 0.05

    if not (left_foot_lifted or right_foot_lifted):
        corrections.append("lift one foot")

    if left_foot_lifted:
        standing_knee = Rk
        standing_hip = Rh
        lifted_ankle = La
    elif right_foot_lifted:
        standing_knee = Lk
        standing_hip = Lh
        lifted_ankle = Ra
    else:
        if corrections:
            return "; ".join(corrections)
        return ""

    foot_to_knee_dist = np.linalg.norm(lifted_ankle - standing_knee)
    if foot_to_knee_dist < 0.12:
        corrections.append("place foot higher on inner thigh")

    torso_angle = calculate_angle(Lh, Ls, Rs)
    if torso_angle is None:
        return ""

    low, high = IDEAL["torso"][0] - tol, IDEAL["torso"][1] + tol
    if not (low <= torso_angle <= high):
        corrections.append("keep torso upright")

    stand_leg_angle = calculate_angle(standing_hip, standing_knee, lifted_ankle)
    if stand_leg_angle is None:
        return ""
    low, high = IDEAL["standing_leg"][0] - tol, IDEAL["standing_leg"][1] + tol
    if not (low <= stand_leg_angle <= high):
        corrections.append("keep standing leg straight")

    wrists_dist = np.linalg.norm(Lw - Rw)
    avg_wrist_y = (Lw[1] + Rw[1]) / 2
    avg_sh_y = (Ls[1] + Rs[1]) / 2

    if not (wrists_dist < 0.1 and avg_wrist_y < avg_sh_y - 0.1):
        corrections.append("raise arms")

    if not corrections:
        return "correct"

    return "; ".join(corrections)
