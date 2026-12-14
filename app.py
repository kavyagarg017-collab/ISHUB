"""IS Hub - Face Attendance + IT Asset & Helpdesk Tracker
Built for the IS Department internship project.
Run:  python app.py   then open http://127.0.0.1:5000
"""
import base64
import csv
import io
import os
import sqlite3
from datetime import date, datetime
from functools import wraps

import cv2
import numpy as np
from flask import (Flask, Response, flash, g, jsonify, redirect,
                   render_template, request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
FACES = os.path.join(DATA, "faces")
DB_PATH = os.path.join(DATA, "ishub.db")
MODEL_PATH = os.path.join(DATA, "model.yml")
os.makedirs(FACES, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("ISHUB_SECRET", "change-this-secret-in-production")

# Lower LBPH confidence value = better match. Tune between 50 and 85.
MATCH_THRESHOLD = float(os.environ.get("ISHUB_THRESHOLD", 70))
FACE_SIZE = (200, 200)
detector = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS admins(
  id INTEGER PRIMARY KEY, username TEXT UNIQUE, pw_hash TEXT);
CREATE TABLE IF NOT EXISTS employees(
  id INTEGER PRIMARY KEY, emp_code TEXT UNIQUE, name TEXT, department TEXT,
  created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS attendance(
  id INTEGER PRIMARY KEY, emp_id INTEGER, day TEXT, check_in TEXT, check_out TEXT,
  UNIQUE(emp_id, day));
CREATE TABLE IF NOT EXISTS assets(
  id INTEGER PRIMARY KEY, tag TEXT UNIQUE, name TEXT, category TEXT,
  location TEXT, assigned_to TEXT, status TEXT DEFAULT 'In use', warranty_end TEXT);
CREATE TABLE IF NOT EXISTS tickets(
  id INTEGER PRIMARY KEY, title TEXT, description TEXT, priority TEXT,
  status TEXT DEFAULT 'Open', raised_by TEXT, asset_tag TEXT,
  created TEXT, resolved TEXT, resolution TEXT);
"""


# ---------------------------------------------------------------- database
def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_):
    d = g.pop("db", None)
    if d:
        d.close()


def init_db():
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    if not con.execute("SELECT 1 FROM admins").fetchone():
        con.execute("INSERT INTO admins(username,pw_hash) VALUES(?,?)",
                    ("admin", generate_password_hash("admin123")))
    con.commit()
    con.close()


def login_required(f):
    @wraps(f)
    def wrapper(*a, **kw):
        if not session.get("admin"):
            return redirect(url_for("login", next=request.path))
        return f(*a, **kw)
    return wrapper


# ---------------------------------------------------------------- face engine
def decode_image(data_url):
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def extract_face(img):
    """Return the largest face as a normalised grayscale crop, or None."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)


def train_model():
    """Train LBPH on all saved face samples. Returns number of people trained."""
    imgs, labels = [], []
    for emp_id in os.listdir(FACES):
        folder = os.path.join(FACES, emp_id)
        if not (emp_id.isdigit() and os.path.isdir(folder)):
            continue
        for fn in os.listdir(folder):
            im = cv2.imread(os.path.join(folder, fn), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                imgs.append(im)
                labels.append(int(emp_id))
    if not imgs:
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        return 0
    rec = cv2.face.LBPHFaceRecognizer_create()
    rec.train(imgs, np.array(labels))
    rec.write(MODEL_PATH)
    return len(set(labels))


def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    rec = cv2.face.LBPHFaceRecognizer_create()
    rec.read(MODEL_PATH)
    return rec


# ---------------------------------------------------------------- auth
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        row = db().execute("SELECT * FROM admins WHERE username=?",
                           (request.form["username"],)).fetchone()
        if row and check_password_hash(row["pw_hash"], request.form["password"]):
            session["admin"] = row["username"]
            return redirect(request.args.get("next") or url_for("dashboard"))
        flash("Invalid username or password", "error")
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------------------------------------------------------------- dashboard
@app.route("/")
@login_required
def dashboard():
    d = db()
    today = date.today().isoformat()
    stats = {
        "employees": d.execute("SELECT COUNT(*) FROM employees").fetchone()[0],
        "present": d.execute("SELECT COUNT(*) FROM attendance WHERE day=?", (today,)).fetchone()[0],
        "assets": d.execute("SELECT COUNT(*) FROM assets").fetchone()[0],
        "open_tickets": d.execute("SELECT COUNT(*) FROM tickets WHERE status!='Closed'").fetchone()[0],
        "expiring": d.execute(
            "SELECT COUNT(*) FROM assets WHERE warranty_end!='' AND warranty_end<=date('now','+30 day')"
        ).fetchone()[0],
    }
    recent = d.execute(
        "SELECT e.name,e.emp_code,a.check_in,a.check_out FROM attendance a "
        "JOIN employees e ON e.id=a.emp_id WHERE a.day=? ORDER BY a.check_in DESC LIMIT 8",
        (today,)).fetchall()
    tickets = d.execute(
        "SELECT * FROM tickets WHERE status!='Closed' ORDER BY "
        "CASE priority WHEN 'High' THEN 0 WHEN 'Medium' THEN 1 ELSE 2 END, id DESC LIMIT 6"
    ).fetchall()
    return render_template("dashboard.html", stats=stats, recent=recent, tickets=tickets)


# ---------------------------------------------------------------- employees + enrolment
@app.route("/employees", methods=["GET", "POST"])
@login_required
def employees():
    d = db()
    if request.method == "POST":
        try:
            d.execute("INSERT INTO employees(emp_code,name,department) VALUES(?,?,?)",
                      (request.form["emp_code"].strip(), request.form["name"].strip(),
                       request.form["department"].strip()))
            d.commit()
            flash("Employee added. Now enroll their face.", "ok")
        except sqlite3.IntegrityError:
            flash("Employee code already exists", "error")
        return redirect(url_for("employees"))
    rows = d.execute("SELECT * FROM employees ORDER BY name").fetchall()
    counts = {}
    for r in rows:
        folder = os.path.join(FACES, str(r["id"]))
        counts[r["id"]] = len(os.listdir(folder)) if os.path.isdir(folder) else 0
    return render_template("employees.html", rows=rows, counts=counts)


@app.route("/employees/<int:eid>/enroll")
@login_required
def enroll(eid):
    emp = db().execute("SELECT * FROM employees WHERE id=?", (eid,)).fetchone()
    if not emp:
        return redirect(url_for("employees"))
    return render_template("enroll.html", emp=emp)


@app.post("/api/enroll/<int:eid>")
@login_required
def api_enroll(eid):
    img = decode_image(request.json["image"])
    face = extract_face(img)
    if face is None:
        return jsonify(ok=False, msg="No face detected")
    folder = os.path.join(FACES, str(eid))
    os.makedirs(folder, exist_ok=True)
    n = len(os.listdir(folder)) + 1
    cv2.imwrite(os.path.join(folder, f"{n}.jpg"), face)
    return jsonify(ok=True, count=n)


@app.post("/api/train")
@login_required
def api_train():
    return jsonify(ok=True, people=train_model())


@app.post("/employees/<int:eid>/delete")
@login_required
def delete_employee(eid):
    import shutil
    d = db()
    d.execute("DELETE FROM employees WHERE id=?", (eid,))
    d.execute("DELETE FROM attendance WHERE emp_id=?", (eid,))
    d.commit()
    shutil.rmtree(os.path.join(FACES, str(eid)), ignore_errors=True)
    train_model()
    flash("Employee removed", "ok")
    return redirect(url_for("employees"))


# ---------------------------------------------------------------- attendance kiosk
@app.route("/kiosk")
def kiosk():
    return render_template("kiosk.html")


@app.post("/api/recognize")
def api_recognize():
    img = decode_image(request.json["image"])
    mode = request.json.get("mode", "in")  # 'in' or 'out'
    face = extract_face(img)
    if face is None:
        return jsonify(status="noface")
    rec = load_model()
    if rec is None:
        return jsonify(status="nomodel")
    label, conf = rec.predict(face)
    if conf > MATCH_THRESHOLD:
        return jsonify(status="unknown", confidence=round(conf, 1))
    d = db()
    emp = d.execute("SELECT * FROM employees WHERE id=?", (label,)).fetchone()
    if not emp:
        return jsonify(status="unknown")
    today, now = date.today().isoformat(), datetime.now().strftime("%H:%M:%S")
    row = d.execute("SELECT * FROM attendance WHERE emp_id=? AND day=?",
                    (emp["id"], today)).fetchone()
    info = dict(name=emp["name"], emp_code=emp["emp_code"], time=now,
                confidence=round(conf, 1))
    if mode == "in":
        if row:
            return jsonify(status="already", **info, check_in=row["check_in"])
        d.execute("INSERT INTO attendance(emp_id,day,check_in) VALUES(?,?,?)",
                  (emp["id"], today, now))
        d.commit()
        return jsonify(status="checkin", **info)
    if not row:
        return jsonify(status="noin", **info)
    d.execute("UPDATE attendance SET check_out=? WHERE id=?", (now, row["id"]))
    d.commit()
    return jsonify(status="checkout", **info)


@app.route("/attendance")
@login_required
def attendance():
    day = request.args.get("day", date.today().isoformat())
    rows = db().execute(
        "SELECT e.emp_code,e.name,e.department,a.day,a.check_in,a.check_out FROM employees e "
        "LEFT JOIN attendance a ON a.emp_id=e.id AND a.day=? ORDER BY e.name", (day,)).fetchall()
    return render_template("attendance.html", rows=rows, day=day)


@app.route("/attendance/export")
@login_required
def attendance_export():
    start = request.args.get("start", date.today().replace(day=1).isoformat())
    end = request.args.get("end", date.today().isoformat())
    rows = db().execute(
        "SELECT e.emp_code,e.name,e.department,a.day,a.check_in,a.check_out FROM attendance a "
        "JOIN employees e ON e.id=a.emp_id WHERE a.day BETWEEN ? AND ? ORDER BY a.day,e.name",
        (start, end)).fetchall()
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["Emp Code", "Name", "Department", "Date", "Check In", "Check Out"])
    for r in rows:
        w.writerow(list(r))
    return Response(out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=attendance_{start}_to_{end}.csv"})


# ---------------------------------------------------------------- assets
@app.route("/assets", methods=["GET", "POST"])
@login_required
def assets():
    d = db()
    if request.method == "POST":
        f = request.form
        try:
            d.execute("INSERT INTO assets(tag,name,category,location,assigned_to,status,warranty_end) "
                      "VALUES(?,?,?,?,?,?,?)",
                      (f["tag"].strip(), f["name"].strip(), f["category"], f["location"].strip(),
                       f["assigned_to"].strip(), f["status"], f["warranty_end"]))
            d.commit()
            flash("Asset added", "ok")
        except sqlite3.IntegrityError:
            flash("Asset tag already exists", "error")
        return redirect(url_for("assets"))
    q = request.args.get("q", "").strip()
    like = f"%{q}%"
    rows = d.execute("SELECT * FROM assets WHERE tag LIKE ? OR name LIKE ? OR assigned_to LIKE ? "
                     "OR location LIKE ? ORDER BY id DESC", (like,) * 4).fetchall()
    return render_template("assets.html", rows=rows, q=q, today=date.today().isoformat())


@app.post("/assets/<int:aid>/status")
@login_required
def asset_status(aid):
    d = db()
    d.execute("UPDATE assets SET status=? WHERE id=?", (request.form["status"], aid))
    d.commit()
    return redirect(url_for("assets"))


@app.post("/assets/<int:aid>/delete")
@login_required
def asset_delete(aid):
    d = db()
    d.execute("DELETE FROM assets WHERE id=?", (aid,))
    d.commit()
    return redirect(url_for("assets"))


# ---------------------------------------------------------------- tickets
@app.route("/tickets", methods=["GET", "POST"])
@login_required
def tickets():
    d = db()
    if request.method == "POST":
        f = request.form
        d.execute("INSERT INTO tickets(title,description,priority,raised_by,asset_tag,created) "
                  "VALUES(?,?,?,?,?,?)",
                  (f["title"].strip(), f["description"].strip(), f["priority"],
                   f["raised_by"].strip(), f["asset_tag"].strip(),
                   datetime.now().strftime("%Y-%m-%d %H:%M")))
        d.commit()
        flash("Ticket raised", "ok")
        return redirect(url_for("tickets"))
    status = request.args.get("status", "")
    sql = "SELECT * FROM tickets"
    args = ()
    if status:
        sql += " WHERE status=?"
        args = (status,)
    rows = d.execute(sql + " ORDER BY id DESC", args).fetchall()
    return render_template("tickets.html", rows=rows, status=status)


@app.post("/tickets/<int:tid>/update")
@login_required
def ticket_update(tid):
    d = db()
    status = request.form["status"]
    resolved = datetime.now().strftime("%Y-%m-%d %H:%M") if status in ("Resolved", "Closed") else None
    d.execute("UPDATE tickets SET status=?, resolution=?, resolved=? WHERE id=?",
              (status, request.form.get("resolution", ""), resolved, tid))
    d.commit()
    return redirect(url_for("tickets"))


if __name__ == "__main__":
    init_db()
    train_model()
    # Camera access in browsers only works on localhost or HTTPS.
    app.run(host="127.0.0.1", port=5000, debug=False)
