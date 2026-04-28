import cv2
import numpy as np
import easyocr
import sqlite3
import re
import os
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Railway-да PORT env автоматты беріледі
PORT = int(os.environ.get("PORT", 5000))

# EasyOCR — бір рет жүктеу
reader = easyocr.Reader(['en'], gpu=False)

# DB жолы — Railway volume немесе жергілікті
DB_PATH = os.environ.get("DB_PATH", "whitelist.db")


# =============================================
# ДЕРЕКТЕР БАЗАСЫ
# =============================================
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS vehicles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plate_number TEXT UNIQUE NOT NULL,
        owner_name TEXT NOT NULL,
        phone TEXT DEFAULT "")''')
    # Егер ескі база болса, phone бағанын қосу
    try:
        c.execute("ALTER TABLE vehicles ADD COLUMN phone TEXT DEFAULT ''")
    except:
        pass
    c.execute('''CREATE TABLE IF NOT EXISTS scan_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        plate_number TEXT,
        owner_name TEXT,
        allowed INTEGER,
        scanned_at DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

init_db()


def normalize_plate(text):
    return re.sub(r'[^A-Z0-9]', '', text.upper())


def levenshtein_similarity(s1, s2):
    if not s1 or not s2:
        return 0
    m, n = len(s1), len(s2)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1): dp[i][0] = i
    for j in range(n+1): dp[0][j] = j
    for i in range(1, m+1):
        for j in range(1, n+1):
            dp[i][j] = dp[i-1][j-1] if s1[i-1]==s2[j-1] else 1+min(dp[i-1][j],dp[i][j-1],dp[i-1][j-1])
    return 1 - dp[m][n] / max(m, n)


LETTER_TO_DIGIT = {'O':'0','I':'1','L':'1','Z':'2','S':'5','G':'6','B':'8','T':'7'}
DIGIT_TO_LETTER = {'0':'O','1':'I','2':'Z','5':'S','6':'G','8':'B','7':'T'}

KZ_PATTERNS = [
    r'^\d{3}[A-Z]{3}\d{2}$',
    r'^\d{3}[A-Z]{2}\d{2}$',
    r'^[A-Z]\d{3}[A-Z]{2,3}$',
]

def fix_ocr(text):
    if len(text) == 8:
        digit_pos, letter_pos = [0,1,2,6,7], [3,4,5]
    elif len(text) == 7:
        digit_pos, letter_pos = [0,1,2,5,6], [3,4]
    else:
        return text
    r = list(text)
    for i in digit_pos:
        if r[i] in LETTER_TO_DIGIT: r[i] = LETTER_TO_DIGIT[r[i]]
    for i in letter_pos:
        if r[i] in DIGIT_TO_LETTER: r[i] = DIGIT_TO_LETTER[r[i]]
    return ''.join(r)

def is_valid(text):
    return any(re.match(p, text) for p in KZ_PATTERNS)

def check_plate_in_db(text):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT plate_number, owner_name, phone FROM vehicles")
    rows = c.fetchall()
    conn.close()
    norm = normalize_plate(text)
    for (plate, owner, phone) in rows:
        np_ = normalize_plate(plate)
        if np_ == norm or np_ in norm or norm in np_:
            return True, plate, owner, phone or ""
        if levenshtein_similarity(np_, norm) >= 0.82:
            return True, plate, owner, phone or ""
    return False, None, None, ""

def log_scan(plate, owner, allowed):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO scan_log (plate_number, owner_name, allowed) VALUES (?,?,?)",
              (plate, owner or '', 1 if allowed else 0))
    conn.commit()
    conn.close()


# =============================================
# НӨМІР ТАНУ
# =============================================
def find_plate_regions(img):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 11, 17, 17)
    edges = cv2.Canny(blurred, 30, 200)
    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

    cands = []
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.018*peri, True)
        if len(approx) == 4:
            x, y, cw, ch = cv2.boundingRect(approx)
            ratio = cw/float(ch) if ch > 0 else 0
            area = cw*ch
            if 1.8 <= ratio <= 6.5 and 0.005*w*h <= area <= 0.25*w*h:
                cands.append((x, y, cw, ch, area))

    sobel = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel = np.uint8(np.absolute(sobel)/(np.absolute(sobel).max()+1e-5)*255)
    _, thresh = cv2.threshold(sobel, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours2, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours2:
        x, y, cw, ch = cv2.boundingRect(cnt)
        ratio = cw/float(ch) if ch > 0 else 0
        area = cw*ch
        if 2.0 <= ratio <= 6.5 and 0.005*w*h <= area <= 0.25*w*h:
            cands.append((x, y, cw, ch, area))

    cands.sort(key=lambda c: c[4], reverse=True)
    return cands[:5]


def preprocess_roi(roi):
    scale = max(2.0, 400.0/roi.shape[0])
    roi_big = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(roi_big, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)
    denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
    thresh1 = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    _, thresh2 = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    thresh3 = cv2.bitwise_not(thresh1)
    return [roi_big, enhanced, thresh1, thresh2, thresh3]


def read_plate(img):
    regions = find_plate_regions(img)
    if not regions:
        return "", []

    all_results = []
    for (x, y, w, h, _) in regions:
        px, py = int(w*0.06), int(h*0.12)
        x1,y1 = max(0,x-px), max(0,y-py)
        x2,y2 = min(img.shape[1],x+w+px), min(img.shape[0],y+h+py)
        roi = img[y1:y2, x1:x2]
        if roi.size == 0: continue
        for variant in preprocess_roi(roi):
            results = reader.readtext(
                variant,
                allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
                detail=1, paragraph=False,
                width_ths=0.9, height_ths=0.9, min_size=10
            )
            for (_, text, conf) in results:
                raw = normalize_plate(text)
                fixed = fix_ocr(raw)
                if len(fixed) >= 4 and conf >= 0.35:
                    all_results.append((fixed, conf))

    if not all_results:
        return "", []

    all_results.sort(key=lambda x: x[1], reverse=True)
    valid_first = [x for x in all_results if is_valid(x[0])]
    rest = [x for x in all_results if not is_valid(x[0])]
    all_results = valid_first + rest

    seen = {}
    for t, c in all_results:
        if t not in seen or c > seen[t]: seen[t] = c

    unique = sorted(seen.items(), key=lambda x: x[1], reverse=True)
    return unique[0][0], unique


# =============================================
# ВЕБ ИНТЕРФЕЙС (мобильді адаптив)
# =============================================
HTML = '''<!DOCTYPE html>
<html lang="kk">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta name="theme-color" content="#0a0c12">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<title>ANPR — Нөмір Тану</title>
<link rel="manifest" href="/manifest.json">
<link href="https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#0a0c12;--surface:#111420;--border:#1e2340;
  --accent:#00e5ff;--accent2:#7b5cfa;
  --success:#00e676;--danger:#ff1744;
  --text:#e8eaf6;--muted:#5c6489;
}
*{box-sizing:border-box;margin:0;padding:0;-webkit-tap-highlight-color:transparent;}
html{font-size:16px;}
body{font-family:'Inter',sans-serif;background:var(--bg);color:var(--text);min-height:100vh;min-height:100dvh;padding:16px;padding-bottom:calc(16px + env(safe-area-inset-bottom));}

header{text-align:center;margin-bottom:20px;padding-top:env(safe-area-inset-top);}
header h1{font-family:'Rajdhani',sans-serif;font-size:clamp(1.6rem,5vw,2.4rem);font-weight:700;letter-spacing:4px;
  background:linear-gradient(90deg,var(--accent),var(--accent2));-webkit-background-clip:text;-webkit-text-fill-color:transparent;}
header p{color:var(--muted);font-size:.75rem;margin-top:4px;letter-spacing:2px;text-transform:uppercase;}

/* Tabs */
.tabs{display:flex;gap:4px;background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:4px;margin-bottom:16px;max-width:600px;margin-left:auto;margin-right:auto;}
.tab{flex:1;padding:10px;border:none;background:none;color:var(--muted);font-family:'Rajdhani',sans-serif;font-size:.95rem;font-weight:700;letter-spacing:2px;border-radius:8px;cursor:pointer;transition:all .2s;}
.tab.active{background:linear-gradient(135deg,var(--accent),var(--accent2));color:#0a0c12;}

.page{display:none;max-width:600px;margin:0 auto;}
.page.active{display:block;}

.card{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:20px;margin-bottom:16px;}
.card h2{font-family:'Rajdhani',sans-serif;font-size:1.05rem;letter-spacing:2px;color:var(--accent);margin-bottom:16px;}

/* Upload zone */
.upload-zone{border:2px dashed var(--border);border-radius:12px;padding:32px 16px;text-align:center;cursor:pointer;transition:all .3s;position:relative;overflow:hidden;}
.upload-zone:active{transform:scale(0.98);}
.upload-zone.dragover{border-color:var(--accent);background:rgba(0,229,255,.04);}
.upload-zone input{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%;}
.upload-zone .icon{font-size:2.2rem;margin-bottom:8px;}
.upload-zone p{color:var(--muted);font-size:.85rem;}

/* Camera button */
.camera-btn{width:100%;padding:14px;border-radius:10px;border:none;margin-top:10px;
  background:rgba(123,92,250,.15);color:var(--accent2);border:1px solid rgba(123,92,250,.3);
  font-family:'Rajdhani',sans-serif;font-size:1rem;font-weight:700;letter-spacing:2px;cursor:pointer;}
.camera-btn:active{opacity:.7;}

#preview-img{width:100%;border-radius:10px;margin-top:12px;display:none;border:1px solid var(--border);}

.btn-scan{width:100%;padding:14px;border-radius:10px;border:none;font-family:'Rajdhani',sans-serif;
  font-size:1.1rem;font-weight:700;letter-spacing:3px;cursor:pointer;margin-top:12px;transition:all .25s;
  background:linear-gradient(135deg,var(--accent),var(--accent2));color:#0a0c12;}
.btn-scan:active{opacity:.8;transform:scale(0.98);}
.btn-scan:disabled{opacity:.4;cursor:not-allowed;transform:none;}

/* Result */
#result-box{margin-top:16px;border-radius:12px;padding:20px;display:none;animation:fadeIn .4s ease;}
@keyframes fadeIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}
.result-allowed{background:rgba(0,230,118,.08);border:1px solid rgba(0,230,118,.35);}
.result-denied{background:rgba(255,23,68,.08);border:1px solid rgba(255,23,68,.35);}
.plate-display{font-family:'Rajdhani',sans-serif;font-size:clamp(1.4rem,6vw,2rem);font-weight:700;
  letter-spacing:6px;background:var(--bg);border-radius:8px;padding:10px 20px;
  display:inline-block;margin:10px 0;border:2px solid currentColor;}
.result-allowed .plate-display{color:var(--success);border-color:var(--success);}
.result-denied .plate-display{color:var(--danger);border-color:var(--danger);}
.status-label{font-family:'Rajdhani',sans-serif;font-size:1.15rem;font-weight:700;letter-spacing:3px;}
.status-allowed{color:var(--success);} .status-denied{color:var(--danger);}

/* Input */
.input-field{width:100%;padding:12px 14px;background:var(--bg);border:1px solid var(--border);
  border-radius:10px;color:var(--text);font-size:1rem;margin-bottom:10px;font-family:'Inter',sans-serif;
  -webkit-appearance:none;}
.input-field:focus{outline:none;border-color:var(--accent);}
.btn-add{width:100%;padding:13px;border-radius:10px;border:1px solid rgba(0,230,118,.3);
  font-family:'Rajdhani',sans-serif;font-size:1rem;font-weight:700;letter-spacing:2px;cursor:pointer;
  background:rgba(0,230,118,.12);color:var(--success);}
.btn-add:active{opacity:.7;}

/* Table */
.db-table-wrap{margin-top:14px;overflow-x:auto;border-radius:10px;border:1px solid var(--border);}
table{width:100%;border-collapse:collapse;font-size:.85rem;}
thead{background:rgba(0,229,255,.06);}
th{padding:10px 12px;text-align:left;font-family:'Rajdhani',sans-serif;letter-spacing:2px;font-size:.75rem;color:var(--accent);border-bottom:1px solid var(--border);}
td{padding:10px 12px;border-bottom:1px solid rgba(30,35,64,.7);}
tr:last-child td{border-bottom:none;}
.plate-badge{font-family:'Rajdhani',sans-serif;font-size:.9rem;font-weight:700;letter-spacing:3px;color:var(--accent);}

/* Log */
.log-item{padding:10px 14px;border-bottom:1px solid rgba(30,35,64,.5);font-size:.85rem;display:flex;justify-content:space-between;align-items:center;gap:8px;}
.log-item:last-child{border-bottom:none;}
.log-plate{font-family:'Rajdhani',sans-serif;letter-spacing:2px;font-weight:700;}
.log-ok{color:var(--success);} .log-deny{color:var(--danger);}

.spinner{display:inline-block;width:16px;height:16px;border:2px solid rgba(0,229,255,.3);border-top-color:var(--accent);border-radius:50%;animation:spin .7s linear infinite;vertical-align:middle;margin-right:6px;}
@keyframes spin{to{transform:rotate(360deg)}}

/* Delete btn */
.btn-del{background:none;border:none;color:var(--danger);cursor:pointer;font-size:1rem;padding:2px 6px;opacity:.6;}
.btn-del:active{opacity:1;}
</style>
</head>
<body>
<header>
  <h1>⚡ ANPR PRO</h1>
  <p>Автоматты Нөмір Тану</p>
</header>

<div class="tabs">
  <button class="tab active" onclick="switchTab('scan')">🔍 ТАНУ</button>
  <button class="tab" onclick="switchTab('db')">📋 БАЗА</button>
  <button class="tab" onclick="switchTab('log')">📜 ТАРИХы</button>
</div>

<!-- СКАНЕРЛЕУ -->
<div class="page active" id="page-scan">
  <div class="card">
    <h2>🔍 НӨМІРДІ ТЕКСЕРУ</h2>
    <div class="upload-zone" id="dropZone">
      <input type="file" id="imageInput" accept="image/*" onchange="previewImage(event)">
      <div class="icon">🖼️</div>
      <p>Суретті таңдаңыз</p>
    </div>
    <!-- Телефон камерасы -->
    <button class="camera-btn" onclick="openCamera()">📷 КАМЕРАДАН ТҮСІРУ</button>
    <input type="file" id="cameraInput" accept="image/*" capture="environment" style="display:none" onchange="previewImage(event)">

    <img id="preview-img" alt="Preview">
    <button class="btn-scan" id="scanBtn" onclick="recognizePlate()" disabled>СКАНЕРЛЕУ</button>
    <div id="result-box"></div>
  </div>
</div>

<!-- БАЗА -->
<div class="page" id="page-db">
  <div class="card">
    <h2>➕ НӨМІР ҚОСУ</h2>
    <input class="input-field" type="text" id="newPlate" placeholder="Нөмір (329CVA03)" autocapitalize="characters">
    <input class="input-field" type="text" id="newOwner" placeholder="Иесінің аты-жөні">
    <input class="input-field" type="tel" id="newPhone" placeholder="Телефон (+7 777 123 45 67)">
    <button class="btn-add" onclick="addToDb()">+ БАЗАҒА ҚОСУ</button>
  </div>
  <div class="card">
    <h2>📋 РҰҚСАТ ЕТІЛГЕН КӨЛІКТЕР</h2>
    <div class="db-table-wrap">
      <table>
        <thead><tr><th>НӨМІР</th><th>ИЕСІ</th><th>ТЕЛЕФОН</th><th></th></tr></thead>
        <tbody id="plateTableBody"><tr><td colspan="4" style="text-align:center;color:var(--muted);padding:16px">Жүктелуде...</td></tr></tbody>
      </table>
    </div>
  </div>
</div>

<!-- ТАРИХ -->
<div class="page" id="page-log">
  <div class="card">
    <h2>📜 СКАНЕРЛЕУ ТАРИХЫ</h2>
    <div id="logList" style="border-radius:10px;border:1px solid var(--border);overflow:hidden;">
      <div style="text-align:center;color:var(--muted);padding:20px;font-size:.85rem">Жүктелуде...</div>
    </div>
  </div>
</div>

<script>
// ---- TAB ----
function switchTab(name) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('page-'+name).classList.add('active');
  event.target.classList.add('active');
  if (name === 'db') updateTable();
  if (name === 'log') updateLog();
}

// ---- СУРЕТ ----
function previewImage(event) {
  const file = event.target.files[0];
  if (!file) return;
  const img = document.getElementById('preview-img');
  img.src = URL.createObjectURL(file);
  img.style.display = 'block';
  document.getElementById('scanBtn').disabled = false;
  document.getElementById('result-box').style.display = 'none';
  // imageInput-қа да файлды қою (camera input үшін)
  if (event.target.id === 'cameraInput') {
    const dt = new DataTransfer();
    dt.items.add(file);
    document.getElementById('imageInput').files = dt.files;
  }
}

function openCamera() {
  document.getElementById('cameraInput').click();
}

// ---- СКАНЕРЛЕУ ----
async function recognizePlate() {
  const fileInput = document.getElementById('imageInput');
  const resultBox = document.getElementById('result-box');
  const scanBtn = document.getElementById('scanBtn');
  if (!fileInput.files[0]) return;

  scanBtn.disabled = true;
  scanBtn.innerHTML = '<span class="spinner"></span> ӨҢДЕЛУДЕ...';
  resultBox.style.display = 'none';

  const formData = new FormData();
  formData.append('image', fileInput.files[0]);

  try {
    const response = await fetch('/recognize', { method: 'POST', body: formData });
    const data = await response.json();
    resultBox.style.display = 'block';

    if (data.allowed) {
      resultBox.className = 'result-allowed';
      resultBox.innerHTML = `
        <div class="status-label status-allowed">✅ РҰҚСАТ ЕТІЛДІ</div>
        <div><span class="plate-display">${data.plate}</span></div>
        <div style="color:#aaa;margin-top:4px">Иесі: <strong style="color:var(--text)">${data.owner}</strong></div>
        ${data.phone ? `<div style="margin-top:4px"><a href="tel:${data.phone}" style="color:var(--accent);font-size:.95rem">📞 ${data.phone}</a></div>` : ''}`;
    } else {
      resultBox.className = 'result-denied';
      resultBox.innerHTML = `
        <div class="status-label status-denied">❌ РҰҚСАТ ЖОҚ</div>
        <div><span class="plate-display">${data.plate || '???'}</span></div>
        ${data.note ? `<div style="color:var(--muted);font-size:.83rem;margin-top:8px">${data.note}</div>` : ''}`;
    }
  } catch(e) {
    resultBox.style.display = 'block';
    resultBox.className = 'result-denied';
    resultBox.innerHTML = '<div class="status-label status-denied">⚠️ Қате орын алды</div>';
  }
  scanBtn.disabled = false;
  scanBtn.innerHTML = 'СКАНЕРЛЕУ';
}

// ---- БАЗА ----
async function updateTable() {
  const res = await fetch('/get_db');
  const data = await res.json();
  const tbody = document.getElementById('plateTableBody');
  if (!data.length) {
    tbody.innerHTML = '<tr><td colspan="3" style="text-align:center;color:var(--muted);padding:16px">База бос</td></tr>';
    return;
  }
  tbody.innerHTML = data.map(i => `
    <tr>
      <td><span class="plate-badge">${i[1]}</span></td>
      <td>${i[2]}</td>
      <td><a href="tel:${i[3]}" style="color:var(--accent);text-decoration:none">${i[3]||'—'}</a></td>
      <td><button class="btn-del" onclick="deleteFromDb(${i[0]})">✕</button></td>
    </tr>`).join('');
}

async function addToDb() {
  const plate = document.getElementById('newPlate').value.toUpperCase().replace(/[^A-Z0-9]/g,'');
  const owner = document.getElementById('newOwner').value.trim();
  const phone = document.getElementById('newPhone').value.trim();
  if (!plate||!owner) return alert("Нөмір мен иесінің атын толтырыңыз!");
  const res = await fetch('/add_to_db', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({plate, owner, phone})
  });
  const data = await res.json();
  if (data.status==='success') {
    document.getElementById('newPlate').value='';
    document.getElementById('newOwner').value='';
    document.getElementById('newPhone').value='';
    updateTable();
  } else alert(data.message||'Қате!');
}

async function deleteFromDb(id) {
  if (!confirm('Жою керек пе?')) return;
  await fetch('/delete_from_db/'+id, {method:'DELETE'});
  updateTable();
}

// ---- ТАРИХы ----
async function updateLog() {
  const res = await fetch('/scan_log');
  const data = await res.json();
  const wrap = document.getElementById('logList');
  if (!data.length) {
    wrap.innerHTML = '<div style="text-align:center;color:var(--muted);padding:20px;font-size:.85rem">Тарих жоқ</div>';
    return;
  }
  wrap.innerHTML = data.map(item => `
    <div class="log-item">
      <span class="log-plate ${item.allowed?'log-ok':'log-deny'}">${item.plate}</span>
      <span style="color:var(--muted);font-size:.8rem;flex:1;text-align:center">${item.owner||'—'}</span>
      <span style="color:var(--muted);font-size:.75rem">${item.time}</span>
    </div>`).join('');
}

// Drag & drop (десктоп)
const dz = document.getElementById('dropZone');
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('dragover'); });
dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('dragover');
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith('image/')) {
    const dt = new DataTransfer(); dt.items.add(file);
    document.getElementById('imageInput').files = dt.files;
    previewImage({target: {files:[file], id:'imageInput'}});
  }
});
</script>
</body>
</html>'''


# =============================================
# API
# =============================================
@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/recognize', methods=['POST'])
def recognize():
    file = request.files['image']
    img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"allowed": False, "plate": "Сурет оқылмады"})

    plate_text, candidates = read_plate(img)

    if not plate_text:
        return jsonify({
            "allowed": False, "plate": "—",
            "note": "Нөмір тақтасы табылмады. Суретті жақынырақ түсіріңіз."
        })

    allowed, plate, owner, phone = check_plate_in_db(plate_text)
    log_scan(plate or plate_text, owner, allowed)

    if allowed:
        return jsonify({"allowed": True, "plate": plate, "owner": owner, "phone": phone})
    return jsonify({"allowed": False, "plate": plate_text})


@app.route('/add_to_db', methods=['POST'])
def add_to_db():
    data = request.json
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    try:
        plate = normalize_plate(data['plate'])
        phone = data.get('phone', '')
        c.execute("INSERT INTO vehicles (plate_number, owner_name, phone) VALUES (?,?,?)", (plate, data['owner'], phone))
        conn.commit()
        return jsonify({"status": "success"})
    except:
        return jsonify({"status": "error", "message": "Бұл нөмір базада бар!"})
    finally:
        conn.close()


@app.route('/get_db')
def get_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, plate_number, owner_name, phone FROM vehicles ORDER BY id DESC")
    rows = c.fetchall()
    conn.close()
    return jsonify(rows)


@app.route('/delete_from_db/<int:id>', methods=['DELETE'])
def delete_from_db(id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM vehicles WHERE id=?", (id,))
    conn.commit()
    conn.close()
    return jsonify({"status": "ok"})


@app.route('/scan_log')
def scan_log():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT plate_number, owner_name, allowed, strftime('%d.%m %H:%M', scanned_at) FROM scan_log ORDER BY id DESC LIMIT 30")
    rows = c.fetchall()
    conn.close()
    return jsonify([{"plate":r[0],"owner":r[1],"allowed":bool(r[2]),"time":r[3]} for r in rows])


@app.route('/manifest.json')
def manifest():
    return jsonify({
        "name": "ANPR Pro",
        "short_name": "ANPR",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0a0c12",
        "theme_color": "#0a0c12",
        "icons": [{"src": "/static/icon.png", "sizes": "192x192", "type": "image/png"}]
    })


@app.route('/health')
def health():
    return jsonify({"status": "ok"})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=PORT, debug=False)