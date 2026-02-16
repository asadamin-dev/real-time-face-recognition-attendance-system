# Smart Attendance System

A real-time AI-powered attendance system using Face Recognition, OpenCV, and PostgreSQL.  
The system automatically detects employees via webcam and records check-in/check-out timestamps in the database.

---

## 🚀 Features

- Real-time face detection and recognition
- Automatic check-in and check-out logic
- Cooldown mechanism to prevent duplicate entries
- PostgreSQL database integration
- Multi-camera detection support
- Secure database configuration using environment variables

---

## 🛠️ Technologies Used

- Python
- OpenCV
- face_recognition
- NumPy
- PostgreSQL
- psycopg2


## ⚙️ Setup Instructions

### 1️⃣ Clone the repository
```bash
git clone https://github.com/asadamin-dev/real-time-face-recognition-attendance-system.git

cd real-time-face-recognition-attendance-system
```
### 2️⃣ Create Virtual Environment
``` bash
python -m venv venv
source venv/bin/activate # Mac/Linux
venv\Scripts\activate # Windows
```
### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```
### 5️⃣ Run the Application
```bash
python attendance_face_rec.py
```

## 🎯 How It Works

1. Loads employee face encodings from database image paths
2. Detects faces in real time via webcam
3. Matches detected face with stored encodings
4. Marks check-in or check-out automatically
5. Prevents duplicate entries using cooldown logic