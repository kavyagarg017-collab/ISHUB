# IS Hub: Face Attendance + IT Asset & Helpdesk

Internship project, IS Department, IOCL Barauni Refinery.

One web app with two modules:

1. **Face Attendance**: employees check in/out by looking at a webcam (kiosk page). Admin sees daily attendance and exports CSV.
2. **IT Asset & Helpdesk**: register IT assets (laptops, printers, switches), track warranty, raise and resolve support tickets.

## Setup (Windows / Linux / Mac)

```
python -m venv venv
venv\Scripts\activate          (Windows)   |   source venv/bin/activate   (Linux/Mac)
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000** (use `127.0.0.1` or `localhost`; browsers block the camera on other plain-HTTP addresses).

Login: `admin` / `admin123` (change in the `admins` table or code before real use).

## How to use

1. Employees > add an employee > **Enroll face** > Start capture (25 photos, turn head slightly).
2. Open the **Kiosk** (top menu) on the gate/office PC. Choose Check IN or Check OUT and look at the camera.
3. Attendance tab shows Present/Absent per day; **Export CSV** for any date range.
4. IT Assets and Helpdesk tabs manage equipment and tickets.

## How the face recognition works

- Browser captures a webcam frame and sends it to Flask.
- OpenCV **Haar Cascade** finds the face; it is cropped, grayscaled, histogram-equalised and resized to 200x200.
- **LBPH** (Local Binary Pattern Histograms) is trained on the enrolled samples. At the kiosk a lower "confidence" number means a closer match; faces above `ISHUB_THRESHOLD` (default 70) are rejected as unknown.
- Check-in is stored once per day per employee in SQLite (`data/ishub.db`).

## Project structure

```
app.py            Flask app: routes, database, face engine
templates/        HTML pages (Jinja2)
data/             created at runtime: database, face samples, trained model
```

## Limitations and ideas for improvement (good for your report/viva)

- LBPH is lightweight but sensitive to lighting; upgrade path: deep-learning embeddings (dlib / InsightFace / FaceNet).
- Add **liveness detection** (blink check) so a printed photo cannot fool the kiosk.
- Add shift timings, late/early flags and monthly summary reports.
- Move SQLite to PostgreSQL/Oracle and run behind HTTPS (Waitress/Nginx) for multi-PC use.
- Role-based login (HR, IS engineer, employee ticket view) and email alerts for warranty expiry.
- Face images are personal data: store securely and get employee consent per company policy.
