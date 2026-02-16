import cv2
import face_recognition
import psycopg2
import numpy as np
import os
from datetime import datetime, timedelta

# -------------------------
# Database connection
# -------------------------
def get_db_connection():
    return psycopg2.connect(
        dbname="SmartAttendance",
        user="postgres",           # change if different
        password="amin@123",       # change if different
        host="localhost",
        port="5432"
    )

# -------------------------
# Load employees and face encodings
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def load_employees():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT employeeid, employeename, employeepic FROM employeedetails")
    rows = cur.fetchall()
    conn.close()

    known_face_encodings = []
    known_face_ids = []
    known_face_names = []

    for emp_id, emp_name, pic_path in rows:
        if not pic_path:
            continue

        full_path = pic_path if os.path.isabs(pic_path) else os.path.join(BASE_DIR, pic_path)

        if os.path.exists(full_path):
            image = face_recognition.load_image_file(full_path)
            encodings = face_recognition.face_encodings(image)
            if encodings:
                known_face_encodings.append(encodings[0])
                known_face_ids.append(emp_id)
                known_face_names.append(emp_name)
                print(f"[INFO] Loaded {emp_name}")
            else:
                print(f"[WARN] No face found in image: {full_path}")
        else:
            print(f"[WARN] Image not found: {full_path}")

    return known_face_encodings, known_face_ids, known_face_names

# -------------------------
# Mark attendance
# -------------------------
def mark_attendance(employee_id):
    conn = get_db_connection()
    cur = conn.cursor()

    today = datetime.now().date()
    now_time = datetime.now().time()

    cur.execute("""
        SELECT attendanceid, attendancein, attendanceout
        FROM attendanceentry
        WHERE employeeid = %s AND attendancedate = %s
    """, (employee_id, today))
    row = cur.fetchone()

    if row:
        attendance_id, check_in, check_out = row
        if check_in and not check_out:
            # First checkout
            cur.execute("""
                UPDATE attendanceentry
                SET attendanceout = %s
                WHERE attendanceid = %s
            """, (now_time, attendance_id))
            print(f"[INFO] Checked OUT Employee {employee_id} at {now_time}")
        elif check_in and check_out:
            # Update checkout to latest time
            cur.execute("""
                UPDATE attendanceentry
                SET attendanceout = %s
                WHERE attendanceid = %s
            """, (now_time, attendance_id))
            print(f"[INFO] Updated OUT time for Employee {employee_id} to {now_time}")
    else:
        # First check-in
        cur.execute("""
            INSERT INTO attendanceentry (employeeid, attendancedate, attendancein)
            VALUES (%s, %s, %s)
        """, (employee_id, today, now_time))
        print(f"[INFO] Checked IN Employee {employee_id} at {now_time}")

    conn.commit()
    conn.close()

# -------------------------
# Detect available cameras
# -------------------------
def list_cameras(max_cameras=5):
    available = []
    for i in range(max_cameras):
        cap = cv2.VideoCapture(i)
        if cap is not None and cap.read()[0]:
            available.append(i)
        cap.release()
    return available

# -------------------------
# Run attendance system
# -------------------------
def run_attendance_system():
    print("[INFO] Loading employees...")
    known_face_encodings, known_face_ids, known_face_names = load_employees()
    print(f"[INFO] Loaded {len(known_face_ids)} employees")

    last_seen = {}  # cooldown tracker
    cooldown = timedelta(seconds=30)

    cameras = list_cameras()
    if len(cameras) > 1:
        print("[INFO] Multiple cameras detected:")
        for i in cameras:
            print(f"  Camera {i}")
        cam_index = int(input("Select camera index: "))
    else:
        cam_index = cameras[0] if cameras else 0

    video_capture = cv2.VideoCapture(cam_index)

    print("[INFO] Attendance system started. Press 'Q' to quit.")

    while True:
        ret, frame = video_capture.read()
        if not ret:
            print("[ERROR] Failed to grab frame")
            break

        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for face_encoding, face_location in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.5)
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    emp_id = known_face_ids[best_match_index]
                    emp_name = known_face_names[best_match_index]

                    now = datetime.now()
                    if emp_id not in last_seen or now - last_seen[emp_id] > cooldown:
                        mark_attendance(emp_id)
                        last_seen[emp_id] = now

                    # Draw rectangle and label
                    top, right, bottom, left = [v * 4 for v in face_location]
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                    cv2.putText(frame, emp_name, (left, top - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                else:
                    print("[INFO] Unknown face detected")

        cv2.imshow('Smart Attendance', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    run_attendance_system()
