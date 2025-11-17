from flask import Flask, render_template, request, jsonify
import base64, io, asyncio, threading, time
from queue import Queue
import numpy as np
import cv2
import mediapipe as mp
import edge_tts

# import your pose modules (these must exist in the repo)
import dolphin_pose
import downward_dog
import tree_pose
import boat_pose
import eagle_pose

app = Flask(__name__)
mp_pose = mp.solutions.pose
pose_detector = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# -----------------------
# Simple session state
# -----------------------
selected_pose = None
selected_level = "beginner"
feedback_log = set()
correct_hit = False
last_feedback = ""

# -----------------------
# TTS queue & shared audio
# -----------------------
tts_queue = Queue()
hold_audio_b64 = None
hold_audio_sent = False

async def generate_tts_base64(text: str) -> str:
    """Generate mp3 bytes (base64) using edge-tts."""
    voice = "en-GB-SoniaNeural"
    communicate = edge_tts.Communicate(text, voice)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")

def tts_worker():
    global hold_audio_b64, hold_audio_sent
    while True:
        text = tts_queue.get()
        if text is None:
            break
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            audio_b64 = loop.run_until_complete(generate_tts_base64(text))
            hold_audio_b64 = audio_b64
            hold_audio_sent = False
        except Exception as e:
            print("TTS worker error:", e)
            hold_audio_b64 = None
            hold_audio_sent = False
        finally:
            tts_queue.task_done()

threading.Thread(target=tts_worker, daemon=True).start()

# -----------------------
# Utilities
# -----------------------
def parse_feedback_items(text):
    if not text:
        return []
    parts = []
    raw = text.replace(";", ".").replace("/", ".")
    for chunk in raw.split("."):
        chunk = chunk.strip()
        if chunk:
            parts.append(chunk)
    return parts

def map_to_natural(items):
    """Optional mapping of short tokens -> natural sentences (keep simple)."""
    natural_map = {
        "correct": "You maintained good form!",
        "keep back straight": "Keep your back straight.",
        "open chest": "Open your chest.",
        "engage or lift your legs": "Lift or engage your legs.",
        "raise arms together": "Try synchronizing your arms.",
        "adjust elbow position": "Adjust your elbows for alignment.",
        "adjust hip height": "Lift or lower your hips a little.",
        "keep legs straight": "Straighten your legs.",
        "wrap arms fully": "Wrap your arms fully.",
        "wrap legs fully": "Wrap your legs completely.",
        "adjust your squat depth": "Adjust your squat depth slightly.",
        "lift one foot": "Lift one foot for Tree Pose.",
        "keep torso upright": "Keep your torso upright.",
    }
    good, bad = [], []
    for it in items:
        k = it.lower().strip()
        if k == "correct":
            good.append(natural_map.get("correct"))
        else:
            bad.append(natural_map.get(k, it))
    return good, bad

# -----------------------
# Routes
# -----------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/set_pose", methods=["POST"])
def set_pose():
    global selected_pose, selected_level, feedback_log, correct_hit, last_feedback, hold_audio_b64, hold_audio_sent
    selected_pose = request.form.get("pose")
    selected_level = request.form.get("level", "beginner").strip().lower()
    feedback_log.clear()
    correct_hit = False
    last_feedback = f"Selected {selected_pose}, {selected_level}"
    hold_audio_b64 = None
    hold_audio_sent = False
    # optional immediate TTS
    tts_queue.put(last_feedback)
    return "ok", 200

@app.route("/process_frame", methods=["POST"])
def process_frame():
    """
    Expect JSON: { "image": "data:image/jpeg;base64,..." }
    Returns: { "feedback": "...", "audio": "<base64 mp3>" (optional) }
    """
    global last_feedback, hold_audio_b64, hold_audio_sent, correct_hit

    data = request.get_json(force=True)
    if not data or "image" not in data:
        return jsonify({"error": "no image"}), 400

    img_b64 = data["image"]
    try:
        payload = img_b64.split(",")[1] if "," in img_b64 else img_b64
        img_bytes = base64.b64decode(payload)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("decoded frame is None")
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    except Exception as e:
        return jsonify({"error": "invalid image", "detail": str(e)}), 400

    feedback = ""
    if selected_pose:
        results = pose_detector.process(frame_rgb)
        if results and getattr(results, "pose_landmarks", None):
            pose_module = {
                "Dolphin Pose": dolphin_pose,
                "Downward Dog": downward_dog,
                "Tree Pose": tree_pose,
                "Boat Pose": boat_pose,
                "Eagle Pose": eagle_pose
            }.get(selected_pose)

            if pose_module:
                try:
                    feedback = pose_module.check_pose(results, selected_level)
                except TypeError:
                    feedback = pose_module.check_pose(results)

    # record feedback for summary (until correct)
    if feedback:
        if feedback.strip().lower() == "correct":
            correct_hit = True
            feedback_log.add("correct")
        else:
            for it in parse_feedback_items(feedback):
                feedback_log.add(it)

        last_feedback = feedback

    # include audio only if ready and not yet sent
    audio = None
    if hold_audio_b64 and not hold_audio_sent:
        audio = hold_audio_b64
        hold_audio_sent = True

    return jsonify({"feedback": feedback, "audio": audio})

@app.route("/stop_pose", methods=["POST"])
def stop_pose():
    global feedback_log, correct_hit
    if correct_hit:
        good = ["You maintained good form!"]
        bad = []
    else:
        good, bad = map_to_natural(list(feedback_log))
    feedback_log.clear()
    return jsonify({"correct": good, "wrong": bad})

@app.route("/tts", methods=["POST"])
def tts_api():
    data = request.get_json(force=True)
    text = data.get("text", "")
    if not text:
        return jsonify({"error": "no text"}), 400
    # synchronous TTS return (may block briefly)
    audio_b64 = asyncio.run(generate_tts_base64(text))
    return jsonify({"audio": audio_b64})

# -----------------------
# Shutdown / cleanup (optional)
# -----------------------
@app.route("/shutdown", methods=["POST"])
def shutdown():
    # stop TTS worker cleanly if desired
    tts_queue.put(None)
    return "shutting down", 200

if __name__ == "__main__":
    # note: for production use gunicorn; this file is fine for dev/testing
    app.run(host="0.0.0.0", port=5000, threaded=True)

