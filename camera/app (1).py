from flask import Flask, Response, render_template, request, jsonify
import cv2
import mediapipe as mp
import numpy as np
import smtplib
import threading
import time
from email.mime.text import MIMEText

app = Flask(__name__)

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

# ─────────────────────────────────────────────────────────
#  PUT YOUR GMAIL CREDENTIALS HERE (only thing to change!)
SENDER_EMAIL    = "shoppyvibesss@gmail.com"
SENDER_PASSWORD = "sfbt aueb yuzf sqco"   # Gmail App Password
# ─────────────────────────────────────────────────────────

# Global state
state = {
    "running":        False,
    "fall_detected":  False,
    "alert_email":    "",
    "email_sent":     False,
    "last_fall_time": 0,
    "fall_counter":   0,
    "status":         "idle",   # idle | running | fall | no_person
}
lock = threading.Lock()


# ── IMPROVED FALL DETECTION ───────────────────────────────────────────────────
def is_fall(lm):
    shoulder_y  = (lm[11].y + lm[12].y) / 2
    hip_y       = (lm[23].y + lm[24].y) / 2
    knee_y      = (lm[25].y + lm[26].y) / 2
    ankle_y     = (lm[27].y + lm[28].y) / 2

    body_height = abs(shoulder_y - hip_y)
    body_width  = abs(lm[11].x - lm[12].x)

    # Avoid division by zero
    if body_width < 0.01:
        body_width = 0.01

    angle = np.degrees(np.arctan2(body_height, body_width))

    # Condition 1: body is more horizontal than vertical (relaxed from 40 → 55)
    is_horizontal = angle < 55

    # Condition 2: hips are lower in frame (relaxed from 0.75 → 0.55)
    hips_low = hip_y > 0.55

    # Condition 3: hips and knees at similar height (person lying flat)
    hips_at_knee = abs(hip_y - knee_y) < 0.18

    # Condition 4: shoulders have dropped (person is not just bending forward)
    shoulders_low = shoulder_y > 0.45

    # Condition 5: hips and ankles at similar height (fully horizontal on ground)
    flat_on_ground = abs(hip_y - ankle_y) < 0.2

    return is_horizontal and (hips_low or hips_at_knee or flat_on_ground) and shoulders_low


def send_email_alert(to, timestamp):
    body = f"""FALL DETECTION ALERT
====================
A fall was detected via live webcam at {timestamp}.

Please check on the person immediately.

— Fall Detection System"""
    msg = MIMEText(body)
    msg['Subject'] = "⚠️ FALL DETECTED – Live Camera"
    msg['From']    = SENDER_EMAIL
    msg['To']      = to
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as s:
            s.login(SENDER_EMAIL, SENDER_PASSWORD)
            s.sendmail(SENDER_EMAIL, to, msg.as_string())
        return True
    except Exception as e:
        print(f"Email failed: {e}")
        return False


def generate_frames():
    # ── FIX: CAP_DSHOW is required for Windows webcams ──
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Fallback to index 1 if index 0 fails
    if not cap.isOpened():
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("ERROR: Could not open webcam. Make sure no other app is using it.")
            return

    pose = mp_pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    GREEN_LM   = mp_draw.DrawingSpec(color=(0, 255, 0),  thickness=3, circle_radius=3)
    GREEN_CONN = mp_draw.DrawingSpec(color=(0, 200, 0),  thickness=2)
    RED_LM     = mp_draw.DrawingSpec(color=(0, 0, 255),  thickness=4, circle_radius=4)
    RED_CONN   = mp_draw.DrawingSpec(color=(0, 0, 220),  thickness=3)

    EMAIL_COOLDOWN = 30  # seconds between repeated emails

    while True:
        with lock:
            if not state["running"]:
                break

        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        # Convert to RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False          # performance boost
        result = pose.process(rgb)
        rgb.flags.writeable = True

        currently_falling = False

        if result.pose_landmarks:
            lm = result.pose_landmarks.landmark

            # ── DEBUG: prints live angle values in terminal (remove when satisfied) ──
            shoulder_y  = (lm[11].y + lm[12].y) / 2
            hip_y       = (lm[23].y + lm[24].y) / 2
            bw          = max(abs(lm[11].x - lm[12].x), 0.01)
            bh          = abs(shoulder_y - hip_y)
            dbg_angle   = np.degrees(np.arctan2(bh, bw))
            print(f"angle={dbg_angle:.1f}  hip_y={hip_y:.2f}  "
                  f"shoulder_y={shoulder_y:.2f}  counter={state['fall_counter']}")
            # ── END DEBUG ──

            with lock:
                if is_fall(lm):
                    state["fall_counter"] += 1
                else:
                    state["fall_counter"] = 0

                # ── FIX: lowered threshold from > 10 to > 5 for faster detection ──
                currently_falling = state["fall_counter"] > 5

            if currently_falling:
                mp_draw.draw_landmarks(
                    frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=RED_LM,
                    connection_drawing_spec=RED_CONN
                )
                cv2.rectangle(frame, (0, 0), (w, 55), (0, 0, 180), -1)
                cv2.putText(frame, "FALL DETECTED!", (16, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)

                with lock:
                    state["status"] = "fall"
                    now = time.time()
                    if not state["email_sent"] or (now - state["last_fall_time"]) > EMAIL_COOLDOWN:
                        email = state["alert_email"]
                        state["last_fall_time"] = now
                        if email:
                            ts = time.strftime("%Y-%m-%d %H:%M:%S")
                            threading.Thread(
                                target=lambda: _send_and_flag(email, ts),
                                daemon=True
                            ).start()
            else:
                mp_draw.draw_landmarks(
                    frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=GREEN_LM,
                    connection_drawing_spec=GREEN_CONN
                )
                cv2.rectangle(frame, (0, 0), (w, 55), (0, 130, 0), -1)
                cv2.putText(frame, "Normal", (16, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
                with lock:
                    state["status"] = "running"

        else:
            # No person visible in frame
            cv2.rectangle(frame, (0, 0), (w, 55), (50, 50, 50), -1)
            cv2.putText(frame, "No person detected", (16, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 180, 180), 2)
            with lock:
                state["status"] = "no_person"

        # Encode frame as JPEG and stream it
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
               + buffer.tobytes() + b'\r\n')

    cap.release()
    pose.close()
    with lock:
        state["status"] = "idle"


def _send_and_flag(email, ts):
    ok = send_email_alert(email, ts)
    with lock:
        state["email_sent"] = ok


# ── ROUTES ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/start', methods=['POST'])
def start():
    data  = request.json
    email = (data.get('email') or '').strip()
    if not email:
        return jsonify({'error': 'Email is required'}), 400

    with lock:
        if state["running"]:
            return jsonify({'error': 'Already running'}), 400
        state.update({
            "running":        True,
            "fall_detected":  False,
            "email_sent":     False,
            "last_fall_time": 0,
            "fall_counter":   0,
            "alert_email":    email,
            "status":         "running",
        })
    return jsonify({'ok': True})


@app.route('/stop', methods=['POST'])
def stop():
    with lock:
        state["running"] = False
        state["status"]  = "idle"
    return jsonify({'ok': True})


@app.route('/status')
def status():
    with lock:
        return jsonify({
            'status':     state['status'],
            'email_sent': state['email_sent'],
            'email':      state['alert_email'],
        })


if __name__ == '__main__':
    app.run(debug=False, threaded=True)

