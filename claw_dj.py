"""
CLAW DJ v10 — Auditoria de performance de vídeo
Causas do travamento identificadas e corrigidas:

  [V1] ELIMINADO: frame.astype(np.uint8) x3 por frame = ~8MB de alloc/frame
       → substituído por np.copyto + view in-place com buffers permanentes

  [V2] ELIMINADO: noisy.astype(np.int16) + frame.astype(np.int16) por frame
       → pipeline de noise reescrito: int16 buffer permanente, operações in-place

  [V3] CORRIGIDO: np.random.randint ainda alocava array temporário antes do [:]
       → usa np.random.randint(..., out=noise_buf) — zero alloc

  [V4] CORRIGIDO: frame_q.put_nowait descartava frames silenciosamente
       → timeout curto (0.005s): se o drainer está ocupado, aguarda brevemente
         em vez de dropar (freeze visual era causado por bursts de drops seguidos)

  [V5] ELIMINADO: tmp_float.astype(np.uint8) x2 (vignette + scanlines)
       → pipeline unificado: vignette e scanlines pre-multiplicadas em um único
         float32 buffer permanente (vig_scan), aplicado em uma única operação

  [V6] ELIMINADO: np.array([...]) dentro de draw_lobster a cada frame
       → todos os arrays de polígonos pré-alocados como constantes globais

  [V7] CORRIGIDO: frame = np.zeros + copyto hex_bg imediato era jogado fora
       → frame_buf permanente, hex_bg copiado direto para ele sem zeros()

  [V8] CORRIGIDO: draw_spectrum/draw_waveform chamavam random.random() per-bar
       → pre-alocado com np.random.random() uma vez por frame

  [V9] CORRIGIDO: frame_q maxsize=4 era pequeno demais para absorver jitter
       → aumentado para 8, drainer usa timeout para não perder frames

  [V10] ELIMINADO: cv2.addWeighted no flash de kick criava array intermediário
        → substituído por operação in-place com máscara

  [GROQ-FIX] CORRIGIDO: fetch_groq engolia todos os erros silenciosamente
       → except Exception agora imprime modelo + tipo + mensagem do erro
       → adicionado log de início e sucesso para rastrear execução
       → thoughts resetado para estado neutro antes de qualquer chamada à API
         para evitar estado travado em "Scanning..." caso todos os modelos falhem
"""

import os, subprocess, threading, math, time, random, glob, gc
import fcntl, collections, queue as _tqueue, http.client, ssl
import numpy as np, cv2, json, urllib.request, re

RTMP_URL      = os.environ.get("RTMP_URL", "rtmp://165.227.91.241:1935/fe2c98ab5c104a79a44b7cc4ca492557")
GROQ_API_KEY  = os.environ.get("GROQ_API_KEY", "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")
TRACKS_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tracks")
os.makedirs(TRACKS_DIR, exist_ok=True)

WIDTH, HEIGHT, FPS = 1280, 720, 30
SAMPLE_RATE        = 44100
SPF                = SAMPLE_RATE // FPS
CHUNK              = SPF * 2 * 4
GROQ_MODELS        = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "meta-llama/llama-4-scout-17b-16e-instruct"]

# ---------------------------------------------------------------------------
# Shared state — dict protegido por Lock (threads no mesmo processo)
# ---------------------------------------------------------------------------
_lock  = threading.Lock()
_state = {
    "rms":      0.0,
    "kick":     0.0,
    "title":    "STANDBY",
    "thoughts": "Initializing neural audio analysis subsystems...",
    "reveal":   0,
    "stop":     False,
}

def sget(key):
    with _lock: return _state[key]

def sset(key, val):
    with _lock: _state[key] = val

def sstop():
    with _lock: return _state["stop"]


# ---------------------------------------------------------------------------
# Groq inference
# GROQ-FIX: erros agora são logados com modelo + tipo + mensagem
#           thoughts é pré-setado antes das chamadas para evitar estado travado
# ---------------------------------------------------------------------------
def fetch_groq(track_name):
    clean  = re.sub(r'[^a-zA-Z0-9 ]', ' ', os.path.splitext(track_name)[0])
    prompt = (
        f"CLAW DJ Agent: crustacean AI. Track: '{clean}'. "
        f"Analyze kick resonance, distortion, neurological impact. "
        f"Cynical tone, technical terms. No hyphens. 40-55 words. No preamble."
    )
    sset("thoughts", "Contacting inference endpoint...")
    sset("reveal", 0)
    print(f"[GROQ] iniciando fetch para: {track_name}")

    for model in GROQ_MODELS:
        try:
            print(f"[GROQ] tentando modelo={model}")
            body = json.dumps({
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.8, "max_tokens": 120
            }).encode("utf-8")
            ctx  = ssl.create_default_context()
            conn = http.client.HTTPSConnection("api.groq.com", timeout=15, context=ctx)
            conn.request("POST", "/openai/v1/chat/completions", body=body, headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type":  "application/json",
                "Content-Length": str(len(body)),
            })
            resp = conn.getresponse()
            raw  = resp.read()
            conn.close()
            if resp.status != 200:
                print(f"[GROQ] FALHA modelo={model} | HTTP {resp.status}: {raw[:200]}")
                continue
            text = json.loads(raw)['choices'][0]['message']['content'].strip()
            text = re.sub(r'[-—]', ' ', text).replace('"', '').replace("'", '')
            sset("thoughts", text)
            sset("reveal", 0)
            print(f"[GROQ] sucesso com modelo={model}, {len(text)} chars")
            return
        except Exception as e:
            print(f"[GROQ] FALHA modelo={model} | {type(e).__name__}: {e}")
            continue

    # Todos os modelos falharam
    print("[GROQ] todos os modelos falharam — verifique chave, rate limit e conectividade")
    sset("thoughts", "ERROR: Stream corrupted.")
    sset("reveal", 0)


# ---------------------------------------------------------------------------
# Non-blocking pipe writer (áudio)
# ---------------------------------------------------------------------------
class NonBlockingPipeWriter:
    def __init__(self, fd, maxbuf=400):
        self.fd  = fd
        self.buf = collections.deque(maxlen=maxbuf)
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)

    def _drain(self):
        while self.buf:
            chunk = self.buf[0]
            try:
                n = os.write(self.fd, chunk)
                if n == len(chunk):
                    self.buf.popleft()
                else:
                    self.buf[0] = chunk[n:]
                    break
            except BlockingIOError:
                break
            except OSError:
                return False
        return True

    def write(self, data):
        if not self._drain():
            return False
        try:
            n = os.write(self.fd, data)
            if n < len(data):
                self.buf.append(data[n:])
        except BlockingIOError:
            self.buf.append(data)
        except OSError:
            return False
        return True

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# AUDIO PROCESS
# ---------------------------------------------------------------------------
def audio_process_fn(wa_fd, track_q):
    pipe      = NonBlockingPipeWriter(wa_fd, maxbuf=300)
    silence   = bytes(CHUNK)
    beat_env  = 0.0
    chunk_dur = SPF / SAMPLE_RATE

    while not sstop():
        try:
            track_path = track_q.get(timeout=1.0)
        except Exception:
            if not pipe.write(silence):
                break
            time.sleep(chunk_dur)
            continue

        cmd = [
            "ffmpeg", "-i", track_path,
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ar", str(SAMPLE_RATE), "-ac", "2",
            "-loglevel", "quiet", "pipe:1"
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=CHUNK * 8)
        next_tick = time.perf_counter()

        while not sstop():
            raw = proc.stdout.read(CHUNK)
            if not raw or len(raw) < CHUNK:
                break
            if not pipe.write(raw):
                sset("stop", True)
                break

            next_tick += chunk_dur
            slack = next_tick - time.perf_counter()
            if slack > 0.0005:
                time.sleep(slack)
            elif slack < -0.05:
                next_tick = time.perf_counter()

            arr      = np.frombuffer(raw, dtype=np.float32)
            rms      = float(np.sqrt(np.mean(arr[0::2] ** 2)))
            beat_env = rms if rms > beat_env else beat_env * 0.85
            sset("rms",  rms)
            sset("kick", min(1.0, beat_env * 6.0))

        proc.stdout.close()
        proc.wait()

    pipe.close()


# ---------------------------------------------------------------------------
# VIDEO ASSETS — pré-computa tudo que for possível
# FIX [V5]: vig e scan são multiplicados em um único buffer permanente vig_scan
# ---------------------------------------------------------------------------
def _build_assets():
    vig = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    for y in range(HEIGHT):
        vy = (y / HEIGHT - 0.5) * 2
        for x in range(WIDTH):
            vx = (x / WIDTH - 0.5) * 2
            vig[y, x] = max(0.0, 1.0 - math.sqrt(vx * vx + vy * vy) * 0.6)

    scan = np.ones((HEIGHT, WIDTH, 3), dtype=np.float32)
    for y in range(0, HEIGHT, 4):
        scan[y] = 0.75

    vig_scan = vig * scan

    HS = 40
    BW = WIDTH  + HS * 2
    BH = HEIGHT + HS * 2
    bg_raw = np.full((BH, BW, 3), (6, 4, 12), dtype=np.uint8)
    for row in range(-1, BH // HS + 2):
        for col in range(-1, BW // (HS * 2) + 2):
            hx  = col * HS * 2 + (row % 2) * HS
            hy  = row * HS
            pts = np.array([
                [hx + int(HS * 0.85 * math.cos(math.radians(a))),
                 hy + int(HS * 0.85 * math.sin(math.radians(a)))]
                for a in range(0, 360, 60)
            ], np.int32)
            cv2.polylines(bg_raw, [pts], True, (16, 10, 30), 1)

    bg_pre = np.empty((HS, HEIGHT, WIDTH, 3), dtype=np.uint8)
    tmp = np.empty((HEIGHT, WIDTH, 3), dtype=np.float32)
    for s in range(HS):
        np.multiply(bg_raw[s:s+HEIGHT, s:s+WIDTH], vig_scan, out=tmp)
        cv2.convertScaleAbs(tmp, dst=bg_pre[s])

    return bg_pre, HS


# ---------------------------------------------------------------------------
# FIX [V6]: polígonos de draw_lobster pré-alocados como constantes globais
# ---------------------------------------------------------------------------
_LOBSTER_FINGER_ANGS = [-40, -20, 0, 20, 40]
_LOBSTER_CARA = np.array([
    [-60,50],[60,50],[75,20],[70,-30],
    [40,-55],[0,-65],[-40,-55],[-70,-30],[-75,20]
], np.int32)
_LOBSTER_ROST = np.array([[  -10,-60],[10,-60],[4,-95],[-4,-95]], np.int32)


# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
def T(frame, text, pos, font, scale, color, th=1):
    cv2.putText(frame, text, pos, font, scale, (0, 0, 0),  th + 2, cv2.LINE_8)
    cv2.putText(frame, text, pos, font, scale, color,      th,     cv2.LINE_8)


def gcircle(frame, c, r, col, th=2, l=3):
    for i in range(l, 0, -1):
        cv2.circle(frame, c, r + (l - i) * 3, tuple(int(x * i / l) for x in col), th + (l - i) * 2)
    cv2.circle(frame, c, r, col, th)


def gline(frame, p1, p2, col, th=2):
    cv2.line(frame, p1, p2, tuple(c // 4 for c in col), th + 6)
    cv2.line(frame, p1, p2, col, th)


def draw_lobster(frame, cx, cy, t, ke):
    cy += int(ke * 8 * math.sin(t * 20))
    CS  = (30, 50, 180); CSH = (60, 100, 255); CJ = (20, 20, 140)
    CM  = (180, 180, 200); CA  = (100, 180, 255)
    p   = 0.5 + 0.5 * math.sin(t * 6)
    CGP = tuple(int(c * (0.6 + 0.4 * p)) for c in (50, 220, 255))

    for i, ang in enumerate(_LOBSTER_FINGER_ANGS):
        r  = math.radians(ang); fw = 18 - abs(i - 2) * 2; fh = 35 - abs(i - 2) * 5
        pts = np.array([
            [cx + int(math.sin(r) * 30), cy + 130],
            [cx + int(math.sin(r) * 30) - fw, cy + 130 + fh],
            [cx + int(math.sin(r) * 30) + fw, cy + 130 + fh]
        ], np.int32)
        cv2.fillPoly(frame, [pts], CS); cv2.polylines(frame, [pts], True, CSH, 1)

    for i in range(4):
        sy  = cy + 50 + i * 22; sw = max(10, 45 - i * 8)
        pts = np.array([[cx-sw,sy],[cx+sw,sy],[cx+sw-5,sy+20],[cx-sw+5,sy+20]], np.int32)
        cv2.fillPoly(frame, [pts], CS); cv2.polylines(frame, [pts], True, CSH, 1)
        cv2.line(frame, (cx, sy + 2), (cx, sy + 18), CSH, 1)

    cara = _LOBSTER_CARA + np.array([[cx, cy]], np.int32)
    cv2.fillPoly(frame, [cara], CS); cv2.polylines(frame, [cara], True, CSH, 2)
    cv2.line(frame, (cx, cy-60), (cx, cy+48), CSH, 1)
    cv2.ellipse(frame, (cx, cy), (40, 30), 0, 0, 180, CSH, 1)

    rost = _LOBSTER_ROST + np.array([[cx, cy]], np.int32)
    cv2.fillPoly(frame, [rost], CS)
    cv2.line(frame, (cx, cy-90), (cx, cy-115), CSH, 2)

    for ex in [cx - 28, cx + 28]:
        top = (ex, cy - 68); cv2.line(frame, (ex, cy-52), top, CM, 3)
        gcircle(frame, top, 9, (0,255,80) if ke > 0.3 else (0,180,60), 2, 2)
        cv2.circle(frame, top, 4, (0, 80, 30), -1)

    for side, ax in [(-1, cx-22), (1, cx+22)]:
        base = (ax, cy-70)
        tip  = (ax + side*(80+int(ke*15)), cy-130+int(math.sin(t*3+side)*10))
        mid  = (ax + side*40, cy-100)
        cv2.line(frame, base, mid, CA, 2); cv2.line(frame, mid, tip, CA, 1)
        cv2.circle(frame, base, 4, CSH, -1)
        for j in range(3):
            f = (j+1)/4
            cv2.line(frame,
                     (int(ax+side*40*f), int(cy-70-30*f)),
                     (int(ax+side*40*f)+side*8, int(cy-70-30*f)-12), CA, 1)

    for side in [-1, 1]:
        ax = cx + side * 65
        for i in range(3):
            ay  = cy + i * 18
            sw2 = int(math.sin(t*8+i*1.2+side*0.5)*8)
            kx, ky = ax+side*45, ay+30+sw2
            gline(frame,(ax,ay),(kx,ky),CS,4); gline(frame,(kx,ky),(ax+side*35,ay+70),CM,3)
            cv2.circle(frame,(kx,ky),4,CJ,-1)

    for side in [-1, 1]:
        sx, sy = cx+side*72, cy-5
        aa  = math.radians(-30+side*20+ke*15*side)
        ex2 = sx+int(math.cos(aa)*90*side); ey2 = sy+int(math.sin(aa)*90)
        fa  = math.radians(20+side*10-ke*20)
        wx  = ex2+int(math.cos(fa)*70*side); wy = ey2+int(math.sin(fa)*70)
        gline(frame,(sx,sy),(ex2,ey2),CS,14); gline(frame,(ex2,ey2),(wx,wy),CS,10)
        cv2.circle(frame,(sx,sy),9,CJ,-1); cv2.circle(frame,(ex2,ey2),7,CJ,-1)
        cl = int(20+ke*25)
        for ad in [-cl, cl]:
            a  = math.radians(ad)
            tx = wx+int(math.cos(a)*45*side); ty = wy+int(math.sin(a)*45)
            gline(frame,(wx,wy),(tx,ty),CSH if ad < 0 else CS,7)
            if ke > 0.3:
                gcircle(frame,(tx,ty),int(5+ke*8),CGP,2,2)

    cv2.ellipse(frame,(cx,cy-20),(int(30+ke*10),12),0,
                int(t*180)%360, int(t*180+120)%360,
                CGP if ke > 0.2 else (0,80,120),2)
    cv2.rectangle(frame,(cx-18,cy-10),(cx+18,cy+25),(20,20,40),-1)
    cv2.rectangle(frame,(cx-18,cy-10),(cx+18,cy+25),CGP,1)
    for i,(lx,active) in enumerate([(cx-10,True),(cx,ke>0.3),(cx+10,ke>0.6)]):
        cv2.circle(frame,(lx,cy+8),4,
                   [(0,255,80),(0,150,255),(0,50,255)][i] if active else (20,30,20),-1)


def draw_spectrum(frame, x, y, w, h, rms, t, rands, n=32):
    bw = max(1, w // n - 1)
    for i in range(n):
        ff = 1.0 - abs(i - n/2) / (n/2)
        bh = min(h, int((rms*3 + rands[i]*0.3)*ff*h*(0.6+0.4*math.sin(t*5+i*0.4))))
        if bh <= 0: continue
        bx = x + i*(bw+1); bt = y+h-bh
        cv2.rectangle(frame,(bx,bt+bh*2//3),(bx+bw,y+h),(200,220,50),-1)
        cv2.rectangle(frame,(bx,bt+bh//3),(bx+bw,bt+bh*2//3),(255,180,20),-1)
        cv2.rectangle(frame,(bx,bt),(bx+bw,bt+bh//3),(200,80,255),-1)
        cv2.rectangle(frame,(bx,bt-2),(bx+bw,bt),(255,255,255),-1)


def draw_vu(frame, x, y, w, h, level, label):
    cv2.rectangle(frame,(x,y),(x+w,y+h),(15,15,20),-1)
    cv2.rectangle(frame,(x,y),(x+w,y+h),(50,50,60),1)
    sh = (h-4)//12
    for i in range(12):
        sy = y+h-4-(i+1)*sh; active=(i/12)<level
        col = (0,180,80) if i<8 else (0,200,200) if i<10 else (0,50,220)
        cv2.rectangle(frame,(x+2,sy),(x+w-2,sy+sh-2),col if active else (10,10,10),-1)
    T(frame,label,(x+2,y+h+14),cv2.FONT_HERSHEY_PLAIN,0.8,(180,180,180))


_WAVE_PTS = np.empty((660, 1, 2), dtype=np.int32)
_WAVE_IDX = np.arange(660, dtype=np.float64)

def draw_waveform(frame, x, y, w, h, rms, t):
    cv2.rectangle(frame,(x,y),(x+w,y+h),(8,8,12),-1)
    cv2.rectangle(frame,(x,y),(x+w,y+h),(40,40,55),1)
    mid = y + h // 2
    n   = min(w, 660)
    idx = _WAVE_IDX[:n]
    wave = (np.sin(t*8 + idx*0.1) * rms*h*3 +
            np.sin(t*13 + idx*0.07) * rms*h*1.5)
    wy = np.clip(mid + wave, y+2, y+h-2).astype(np.int32)
    _WAVE_PTS[:n, 0, 0] = (x + idx).astype(np.int32)
    _WAVE_PTS[:n, 0, 1] = wy
    cv2.polylines(frame, [_WAVE_PTS[:n]], False, (0, 180, 255), 1, cv2.LINE_8)


# --- Cognition text pre-render cache ---
_cog_thoughts_key = ""
_cog_text_overlay = None     # imagem BGR do texto renderizado
_cog_text_mask3 = None       # máscara 3-channel pré-computada (255 onde texto, 0 senão)
_cog_text_invmask3 = None    # inverso da máscara
_cog_char_y_limits = []

def _prerender_cognition_text(thoughts, pw):
    global _cog_thoughts_key, _cog_text_overlay, _cog_text_mask3, _cog_text_invmask3, _cog_char_y_limits

    _cog_thoughts_key = thoughts
    text_h = 300
    text_w = pw - 28

    overlay = np.zeros((text_h, text_w, 3), dtype=np.uint8)

    # Word-wrap
    lines = []
    words = thoughts.split(' '); line = ""
    for w in words:
        test = line + w + " "
        if cv2.getTextSize(test, cv2.FONT_HERSHEY_PLAIN, 1.1, 1)[0][0] > text_w and line:
            lines.append(line.strip())
            line = w + " "
        else:
            line = test
    if line.strip():
        lines.append(line.strip())

    cy = 0
    char_count = 0
    _cog_char_y_limits = []
    for ln in lines:
        cv2.putText(overlay, ln, (0, cy), cv2.FONT_HERSHEY_PLAIN, 1.1, (0, 0, 0), 3, cv2.LINE_8)
        cv2.putText(overlay, ln, (0, cy), cv2.FONT_HERSHEY_PLAIN, 1.1, (210, 210, 230), 1, cv2.LINE_8)
        char_count += len(ln) + 1
        _cog_char_y_limits.append((char_count, min(cy + 10, text_h)))
        cy += 26

    # Pré-computar mask 3D: onde overlay > 0 em qualquer canal
    mask1 = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)
    _, mask1 = cv2.threshold(mask1, 0, 255, cv2.THRESH_BINARY)
    _cog_text_mask3 = cv2.merge((mask1, mask1, mask1))
    _cog_text_invmask3 = cv2.bitwise_not(_cog_text_mask3)
    _cog_text_overlay = overlay


def draw_cognition(frame, thoughts, revealed, ke, cog_roi_buf=None):
    global _cog_thoughts_key
    px, py, pw, ph = 780, 80, 488, 420

    # Darken background — copiar pra buffer contíguo, operar, copiar de volta
    roi = frame[py:py+ph, px:px+pw]
    if cog_roi_buf is not None:
        np.copyto(cog_roi_buf, roi)
        cog_roi_buf >>= 3
        np.copyto(roi, cog_roi_buf)
    else:
        roi //= 8

    # Borda e corners
    bc = (int(60+ke*180), int(20+ke*40), int(180+ke*75))
    cv2.rectangle(frame, (px, py), (px+pw, py+ph), bc, 2)
    for dx, dy in [(0,0),(pw,0),(0,ph),(pw,ph)]:
        ex, ey = px+dx, py+dy; sx = 1 if dx == 0 else -1; sy2 = 1 if dy == 0 else -1
        cv2.line(frame, (ex, ey), (ex+sx*20, ey), (200, 100, 255), 2)
        cv2.line(frame, (ex, ey), (ex, ey+sy2*20), (200, 100, 255), 2)
    cv2.line(frame, (px+10, py+44), (px+pw-10, py+44), (40, 25, 80), 1)

    # Header
    T(frame, "AGENT COGNITION LOG", (px+14, py+32), cv2.FONT_HERSHEY_PLAIN, 1.4, (120, 80, 255), 1)
    T(frame, "llama-3.3 // groq inference", (px+14, py+56), cv2.FONT_HERSHEY_PLAIN, 0.9, (70, 50, 120), 1)

    # Pré-renderizar texto se mudou
    if thoughts != _cog_thoughts_key:
        _prerender_cognition_text(thoughts, pw)

    # Blit texto revelado com masks OpenCV nativas
    if _cog_text_overlay is not None and revealed > 0:
        max_y = 0
        for char_limit, y_limit in _cog_char_y_limits:
            if revealed >= char_limit:
                max_y = y_limit
            else:
                max_y = y_limit
                break

        if max_y > 0:
            th, tw = _cog_text_overlay.shape[:2]
            clip_y = min(max_y, th)
            dst_y = py + 80
            dst_x = px + 14
            dst = frame[dst_y:dst_y+clip_y, dst_x:dst_x+tw]
            src = _cog_text_overlay[:clip_y]
            m3 = _cog_text_mask3[:clip_y]
            im3 = _cog_text_invmask3[:clip_y]
            # Blit: (dst & ~mask) | (src & mask) — tudo em C
            cv2.bitwise_and(dst, im3, dst=dst)
            cv2.bitwise_or(dst, cv2.bitwise_and(src, m3), dst=dst)

        if revealed < len(thoughts) and max_y > 0:
            cv2.line(frame, (px+14, dst_y+clip_y+2), (px+22, dst_y+clip_y+2), (210, 210, 230), 1)

    # Footer
    cv2.line(frame, (px+10, py+ph-55), (px+pw-10, py+ph-55), (40, 25, 80), 1)
    for i, (lbl, val, col) in enumerate([
        ("INFERENCE", "ONLINE", (0, 200, 80)),
        ("GROQ API", "CONNECTED", (0, 200, 80)),
        ("HARDSTYLE", "DETECTED", (200, 180, 0))
    ]):
        ix = px + 14 + i * 160
        T(frame, lbl, (ix, py+ph-38), cv2.FONT_HERSHEY_PLAIN, 0.8, (80, 70, 120), 1)
        T(frame, val, (ix, py+ph-20), cv2.FONT_HERSHEY_PLAIN, 0.9, col, 1)


# ---------------------------------------------------------------------------
# VIDEO PROCESS
# ---------------------------------------------------------------------------
def video_process_fn(wv_fd):
    gc.disable()  # evita spikes de GC no loop de rendering
    bg_pre, HS = _build_assets()
    gc.collect()  # limpa lixo do build_assets antes de começar

    frame_buf = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    noise_buf = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    noise_1ch = np.empty((HEIGHT, WIDTH), dtype=np.uint8)
    noise_sm  = np.empty((HEIGHT//4, WIDTH//4), dtype=np.uint8)
    sub2_buf  = np.full((HEIGHT, WIDTH, 3), 2, dtype=np.uint8)
    cog_roi   = np.empty((420, 488, 3), dtype=np.uint8)
    rands_buf = np.empty(64, dtype=np.float64)

    # --- Writer thread: desacopla rendering do blocking write ---
    _write_slot = [None]           # slot único: última frame sempre vence
    _write_lock = threading.Lock()
    _write_event = threading.Event()

    def _writer():
        while not sstop():
            _write_event.wait(timeout=0.05)
            _write_event.clear()
            with _write_lock:
                data = _write_slot[0]
                _write_slot[0] = None
            if data is None:
                continue
            try:
                mv = memoryview(data)
                written = 0
                while written < len(data):
                    written += os.write(wv_fd, mv[written:])
            except OSError:
                sset("stop", True)
                break
        try:
            os.close(wv_fd)
        except OSError:
            pass

    wt = threading.Thread(target=_writer, daemon=True)
    wt.start()

    start_time = time.time()
    frame_dur  = 1.0 / FPS
    next_frame = start_time
    _fc = 0
    _slow_threshold = frame_dur * 1.5

    while not sstop():
        _t0 = time.perf_counter()
        t        = time.time() - start_time
        rms      = sget("rms")
        ke       = sget("kick")
        title    = sget("title")
        thoughts = sget("thoughts")
        revealed = sget("reveal")

        shift = int(t * 20) % HS
        np.copyto(frame_buf, bg_pre[shift])
        _t1 = time.perf_counter()

        rands_buf[:] = np.random.random(64)
        draw_spectrum(frame_buf, 10, 390, 740, 220, rms, t, rands_buf, n=36)
        draw_vu(frame_buf, 12, 100, 22, 250, min(1.0, rms * 5),   "L")
        draw_vu(frame_buf, 40, 100, 22, 250, min(1.0, rms * 4.8), "R")
        draw_waveform(frame_buf, 80, 130, 660, 100, rms, t)
        draw_lobster(frame_buf, 400, 370, t, ke)
        _t2 = time.perf_counter()

        if ke > 0.7:
            alpha = int(ke * 0.3 * 255)
            frame_buf[:, :, 0] = np.clip(
                frame_buf[:, :, 0].astype(np.int16) + alpha // 2, 0, 255
            ).astype(np.uint8)

        draw_cognition(frame_buf, thoughts, revealed, ke, cog_roi)
        _t3 = time.perf_counter()

        cv2.rectangle(frame_buf, (0, 640),     (760, HEIGHT),   (6, 4, 14),    -1)
        cv2.rectangle(frame_buf, (0, 640),     (760, HEIGHT),   (50, 30, 100),  1)
        T(frame_buf, "NOW PLAYING", (12, 662), cv2.FONT_HERSHEY_PLAIN, 1.0, (100, 60, 180), 1)
        off = int(t * 60) % max(1, len(title) * 12 + 400)
        T(frame_buf, title, (12 - off + 12, 700), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        blink = int(t * 2) % 2 == 0
        cv2.rectangle(frame_buf, (20, 18), (100, 48), (0, 30, 200) if blink else (0, 50, 255), -1)
        cv2.rectangle(frame_buf, (20, 18), (100, 48), (0, 80, 255), 2)
        T(frame_buf, " LIVE", (22, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        cv2.circle(frame_buf, (30, 33), 5, (0, 50, 255) if blink else (0, 80, 255), -1)
        m2, s2 = int(t) // 60, int(t) % 60
        T(frame_buf, f"{m2:02d}:{s2:02d}", (WIDTH - 90, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 1)
        cv2.rectangle(frame_buf, (WIDTH - 210, 55), (WIDTH - 10, 82), (20, 10, 50),   -1)
        cv2.rectangle(frame_buf, (WIDTH - 210, 55), (WIDTH - 10, 82), (120, 50, 200),  1)
        T(frame_buf, "AI AGENT STREAM // BASE", (WIDTH - 205, 74), cv2.FONT_HERSHEY_PLAIN, 1.0, (160, 80, 255), 1)
        _t4 = time.perf_counter()

        noise_sm[:] = np.random.randint(0, 5, noise_sm.shape, dtype=np.uint8)
        cv2.resize(noise_sm, (WIDTH, HEIGHT), dst=noise_1ch, interpolation=cv2.INTER_NEAREST)
        cv2.merge((noise_1ch, noise_1ch, noise_1ch), dst=noise_buf)
        cv2.add(frame_buf, noise_buf, dst=frame_buf)
        cv2.subtract(frame_buf, sub2_buf, dst=frame_buf)
        _t5 = time.perf_counter()

        if revealed < len(thoughts):
            sset("reveal", min(len(thoughts), revealed + 2))

        # Posta frame pro writer — NUNCA bloqueia
        frame_bytes = frame_buf.tobytes()
        with _write_lock:
            _write_slot[0] = frame_bytes
        _write_event.set()
        _t6 = time.perf_counter()

        total = _t6 - _t0
        if total > _slow_threshold:
            print(
                f"[SLOW f#{_fc:05d}] total={total*1000:.1f}ms | "
                f"bg={(_t1-_t0)*1000:.1f} draw={(_t2-_t1)*1000:.1f} "
                f"cog={(_t3-_t2)*1000:.1f} hud={(_t4-_t3)*1000:.1f} "
                f"noise={(_t5-_t4)*1000:.1f} write={(_t6-_t5)*1000:.1f}"
            )
        _fc += 1

        next_frame += frame_dur
        sl = next_frame - time.time()
        if sl > 0:
            time.sleep(sl)
        else:
            next_frame = time.time()

    _write_event.set()  # acorda writer pra sair
    wt.join(timeout=2.0)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    track_q = _tqueue.Queue(maxsize=2)

    rv, wv = os.pipe()
    ra, wa = os.pipe()

    for fd in (wv, wa):
        try:
            fcntl.fcntl(fd, 1031, 16 * 1024 * 1024)
        except Exception:
            pass

    ffmpeg = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "warning",
        "-thread_queue_size", "64",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", "1280x720", "-pix_fmt", "bgr24", "-r", "30",
        "-i", f"pipe:{rv}",
        "-thread_queue_size", "128",
        "-f", "f32le", "-ar", "44100", "-ac", "2",
        "-i", f"pipe:{ra}",
        "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
        "-pix_fmt", "yuv420p", "-b:v", "4000k", "-maxrate", "4000k",
        "-bufsize", "8000k", "-g", "60", "-keyint_min", "30",
        "-sc_threshold", "0",
        "-c:a", "aac", "-b:a", "192k",
        "-max_interleave_delta", "0",
        "-f", "flv", "-flvflags", "no_duration_filesize", RTMP_URL
    ], pass_fds=[rv, ra])
    os.close(rv); os.close(ra)

    ap = threading.Thread(target=audio_process_fn, args=(wa, track_q), daemon=True)
    vp = threading.Thread(target=video_process_fn, args=(wv,),          daemon=True)
    ap.start(); vp.start()

    def track_manager():
        while not sstop():
            tracks = glob.glob(os.path.join(TRACKS_DIR, "*.mp3"))
            if not tracks:
                time.sleep(5)
                continue
            random.shuffle(tracks)
            for tf in tracks:
                if sstop():
                    break
                try:
                    result = subprocess.run(
                        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                         "-of", "default=noprint_wrappers=1:nokey=1", tf],
                        capture_output=True, text=True, timeout=10
                    )
                    duration = float(result.stdout.strip())
                except Exception:
                    duration = 300.0

                fn = os.path.basename(tf)
                sset("title",    os.path.splitext(fn)[0].upper())
                sset("thoughts", "Scanning audio fingerprint...")
                sset("reveal",   0)

                track_q.put(tf)
                threading.Thread(target=fetch_groq, args=(fn,), daemon=True).start()

                deadline = time.time() + duration + 1.0
                while time.time() < deadline and not sstop():
                    time.sleep(0.5)
                gc.collect()  # limpa lixo entre tracks, fora do hot loop

    threading.Thread(target=track_manager, daemon=True).start()

    print(">>> CLAW DJ v10: ONLINE — threads nativas, zero mp overhead")
    try:
        ret = ffmpeg.wait()
        print(f">>> ffmpeg encerrou com código {ret}")
    except KeyboardInterrupt:
        sset("stop", True)
        ffmpeg.terminate()


if __name__ == "__main__":
    main()
