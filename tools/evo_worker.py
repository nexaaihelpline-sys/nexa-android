#!/usr/bin/env python3
"""NEXA Self-Evolution build worker (runs on GitHub Actions, one fresh VM per run).

Pipeline for every task from NEXA's Evolution Core:
  claim → download the sandbox's source snapshot → understand the project (map + retrieval) → plan →
  multi-file code changes → build + unit tests → self-heal loop (read errors, fix, rebuild) →
  security checks → change report → upload snapshot + "NEXA Sandbox" APK → report back.
Approved releases are rebuilt from the exact approved snapshot with NEXA's signing key and published by the server.

Safety: logs here are minimal (this repo is public; details go to NEXA's server only). AI-written code is built in a
child process WITHOUT the worker's identity tokens, so the code being built can't act as the worker.
"""
import hashlib
import io
import base64
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

API = os.environ.get("NEXA_API", "https://nexa-brain-nexa-4f99.vercel.app").rstrip("/")
START = time.time()
MAX_RUN = int(os.environ.get("EVO_MAX_RUN", 110 * 60))      # one GitHub job; the server starts more when needed
IDLE_WAIT = int(os.environ.get("EVO_IDLE", 4 * 60))
NEED_FOR_TASK = 62 * 60                                      # don't start a task that can't finish in this job
SIZES = {"small": (15, 3, 1), "medium": (35, 5, 1), "large": (60, 7, 2)}   # minutes budget, fix rounds, review rounds
CHUNK = 3_000_000
MAX_FIX_ROUNDS = 5
FORBIDDEN = re.compile(r"^(\.github/|tools/evo_worker|gradle/wrapper/|app/libs/|local\.properties|.*\.(jks|keystore)$)")
SKIP_SNAPSHOT = re.compile(r"(^|/)(build|\.gradle|\.idea|\.git|out|\.kotlin)(/|$)|^app/libs/|^app/src/main/assets/kws/.*\.onnx$|"
                           r"^gradle/wrapper/gradle-wrapper\.jar$|^app/src/debug/res/values/evo_sandbox\.xml$|^local\.properties$")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- HTTP with GitHub OIDC
def auth():
    """GitHub run: a fresh signed OIDC token. Owner's own machine: the owner key (EVO_OWNER_KEY)."""
    k = os.environ.get("EVO_OWNER_KEY")
    return ("Owner " + k) if k else ("Bearer " + oidc())


def oidc():
    url = os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"] + "&audience=nexa-evo"
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())["value"]


def call(method, path, body=None, raw=None, timeout=300, tries=3):
    for i in range(tries):
        try:
            data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
            req = urllib.request.Request(API + path, data=data, method=method, headers={
                "Authorization": auth(),
                "Content-Type": "application/octet-stream" if raw is not None else "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                b = r.read()
                return json.loads(b) if b[:1] in (b"{", b"[") else b
        except urllib.error.HTTPError as e:
            detail = e.read()[:400].decode("utf-8", "replace")
            if e.code in (400, 401, 403, 404, 409, 413, 422) or i == tries - 1:
                raise RuntimeError(f"{method} {path} → {e.code} {detail}")
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
        time.sleep(5 * (i + 1))


def fetch_raw(path, timeout=300):
    req = urllib.request.Request(API + path, headers={"Authorization": auth()})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), dict(r.headers)


def download(name, dest):
    req = urllib.request.Request(API + "/v1/evo/w/file/" + name, headers={"Authorization": auth()})
    with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)


def upload(path, name, kind):
    data = Path(path).read_bytes()
    parts = [data[i:i + CHUNK] for i in range(0, len(data), CHUNK)] or [b""]
    for i, p in enumerate(parts):
        call("PUT", f"/v1/evo/w/file/{name}/{i}", raw=p, timeout=180)
    sha = hashlib.sha256(data).hexdigest()
    call("POST", f"/v1/evo/w/finish/{name}?size={len(data)}&chunks={len(parts)}&sha256={sha}&kind={kind}")
    return sha


class Cancelled(Exception):
    pass


def progress(tid, stage, line=""):
    log(stage)
    try:
        r = call("POST", "/v1/evo/w/progress", {"task_id": tid, "stage": stage, "line": line}, timeout=60)
        if isinstance(r, dict) and r.get("cancel"):
            raise Cancelled()
    except Cancelled:
        raise
    except Exception as e:  # noqa: BLE001
        log(f"progress failed: {type(e).__name__}")


def llm(role, system, prompt, max_tokens=24000):
    """Adaptive model router v2 on the server (live model health + fast failover); v1 router as a fallback."""
    body = {"role": role, "system": system, "prompt": prompt, "max_tokens": max_tokens}
    try:
        r = call("POST", "/v1/evo/w/llm2", body, timeout=290, tries=3)
    except Exception as e:  # noqa: BLE001
        log(f"llm2 failed ({str(e)[:120]}) — falling back")
        r = call("POST", "/v1/evo/w/llm", body, timeout=290, tries=2)
    if r.get("finish") == "MAX_TOKENS":
        log("model output hit its token limit")
    tried = r.get("tried") or []
    LLM_STATE["quota_out"] = not str(r.get("model", "")).startswith("gemini") and sum(":429" in t for t in tried) >= 2
    return r["text"], r.get("model", "?")


LLM_STATE = {"quota_out": False}


class Deferred(Exception):
    """The task was handed back to the server to run after the daily AI quota reset."""


def defer(tid, reason):
    call("POST", "/v1/evo/w/defer", {"task_id": tid, "reason": reason}, timeout=60)
    raise Deferred(reason)


# ---------------------------------------------------------------- workspace
def sh(cmd, cwd, timeout=3600, env=None):
    p = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def safe_env():
    """Environment for building AI-written code: no worker identity, no GitHub token."""
    drop = {"EVO_OWNER_KEY", "EVO_GH_TOKEN", "ACTIONS_ID_TOKEN_REQUEST_TOKEN", "ACTIONS_ID_TOKEN_REQUEST_URL", "GITHUB_TOKEN", "ACTIONS_RUNTIME_TOKEN",
            "ACTIONS_RESULTS_URL", "ACTIONS_CACHE_URL", "ACTIONS_RUNTIME_URL"}
    return {k: v for k, v in os.environ.items() if k not in drop}


def extract(tar_path, dest):
    with tarfile.open(tar_path) as t:
        for m in t.getmembers():
            if m.name.startswith("/") or ".." in Path(m.name).parts:
                raise RuntimeError("unsafe path in archive")
        t.extractall(dest, filter="tar") if hasattr(tarfile, "tar_filter") else t.extractall(dest)


def prepare(ws, snap, deps):
    ws.mkdir(parents=True, exist_ok=True)
    tmp = Path("/tmp/evo-dl"); tmp.mkdir(exist_ok=True)
    download(snap, tmp / snap)
    extract(tmp / snap, ws)
    dep = Path("/tmp/evo-deps.tar.gz")
    if not dep.exists():
        download(deps, dep)
    extract(dep, ws)
    os.chmod(ws / "gradlew", 0o755)
    sh("git init -q && git add -A && git -c user.email=evo@nexa -c user.name=NEXA commit -qm base", ws)


def files_for_snapshot(ws):
    out = []
    for p in sorted(ws.rglob("*")):
        if p.is_file():
            rel = p.relative_to(ws).as_posix()
            if not SKIP_SNAPSHOT.search(rel):
                out.append(rel)
    return out


def snapshot(ws):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as t:
        for rel in files_for_snapshot(ws):
            info = t.gettarinfo(str(ws / rel), arcname=rel)
            info.mtime = 0; info.uid = info.gid = 0; info.uname = info.gname = ""
            with open(ws / rel, "rb") as f:
                t.addfile(info, f)
    data = buf.getvalue()
    name = "src-" + hashlib.sha256(data).hexdigest()[:20] + ".tar.gz"
    path = Path("/tmp") / name
    path.write_bytes(data)
    return path, name


# ---------------------------------------------------------------- self-understanding
DECL = re.compile(r"^\s*(?:(?:private|internal|public|data|sealed|enum|abstract|open|suspend|inline)\s+)*(class|object|interface|fun|def|async def)\s+([A-Za-z_][\w.]*)", re.M)


def project_map(ws, limit=60000):
    lines = []
    for rel in files_for_snapshot(ws):
        if not re.search(r"\.(kt|kts|py|xml|md|json|gradle)$", rel) or rel.startswith("app/schemas/"):
            continue
        try:
            txt = (ws / rel).read_text("utf-8", "replace")
        except Exception:  # noqa: BLE001
            continue
        doc = re.search(r"/\*\*\s*\n?\s*\*?\s*(.{10,160})", txt)
        names = [m.group(2) for m in DECL.finditer(txt)][:14]
        lines.append(f"{rel} ({len(txt) // 1000}k){' — ' + doc.group(1).strip() if doc else ''}{' :: ' + ', '.join(names) if names else ''}")
    out = "\n".join(lines)
    return out[:limit]


def retrieve(ws, words, k=10):
    """Keyword retrieval: files mentioning the request's words most."""
    words = [w.lower() for w in re.findall(r"[A-Za-z]{4,}", words)][:40]
    scores = []
    for rel in files_for_snapshot(ws):
        if not rel.endswith((".kt", ".py", ".xml", ".kts")) or "/test/" in rel:
            continue
        t = (ws / rel).read_text("utf-8", "replace").lower()
        s = sum(t.count(w) for w in words) + sum(5 for w in words if w in rel.lower())
        if s:
            scores.append((s, rel))
    return [r for _, r in sorted(scores, reverse=True)[:k]]


def read_files(ws, rels, budget=220_000):
    out, used = [], 0
    for rel in rels:
        p = ws / rel
        if not p.is_file():
            continue
        t = p.read_text("utf-8", "replace")
        if used + len(t) > budget:
            t = t[: max(0, budget - used)] + "\n…(truncated)"
        out.append(f"=== FILE: {rel} ===\n{t}")
        used += len(t)
        if used >= budget:
            break
    return "\n\n".join(out)


# ---------------------------------------------------------------- edits
RULES = """You change NEXA's real source code. NEXA = Kotlin + Jetpack Compose Android app (package ai.nexa.beyond,
minSdk 26, compileSdk 35) with a FastAPI backend that you must NOT change here. Rules:
- Make the COMPLETE working implementation — no placeholders, TODOs, mock data or fake buttons.
- Keep every existing feature working; change only what the task needs. Follow the code style around it.
- Android regex: ALWAYS escape { and } that are literal (\\{ \\}) — Android's ICU regex crashes on a bare '}'.
- Never do heavy work (network, ML models, big loops, disk) on the main thread: use Dispatchers.Default/IO.
- Use only libraries already in app/build.gradle.kts unless the task truly needs a new one (then add it there).
- Add or update a small JUnit test in app/src/test/java/... for any pure logic you add (no Android APIs in it).
- Never touch: .github/, tools/, gradle/wrapper/, app/libs/, keys/keystores, secrets.
- ANIMATIONS: reuse ai.nexa.beyond.ui.anim.AnimKit (Modifier.pulse/floatY/shake/bounceIn/shimmer, ConfettiBurst,
  SparkleField, TypewriterText, AnimKit.Bouncy/EaseOutBack) instead of writing animation maths. Animations must stop
  when off-screen (use rememberInfiniteTransition / LaunchedEffect inside the composable, never a global loop or Thread).
- NEXA's AVATAR (the small lavender-haired girl): make her react with ai.nexa.beyond.avatar.AvatarHub.play(Gesture.X),
  AvatarHub.emotion(Emotion.X), AvatarHub.thinking(true/false), AvatarHub.working(true/false); show her with
  ai.nexa.beyond.avatar.LivingAvatar(Modifier.size(...)). Gestures: HI, NAMASTE, SHY, YES, NO, TILT, THINK, LAUGH, GIGGLE,
  SORRY, SAD, SURPRISED, LOVE, HEART_HANDS, POUT, SLEEPY, CELEBRATE, WORK, PEACE, THUMBS_UP, CLAP, WINK, DANCE, SHH,
  PROUD, IDEA, CONFUSED, EXPLAIN, POINT, JUMP. Never change her look (no new clothes/body shapes) unless the owner asks.
- Vague request? Pick the simplest version that clearly does what the owner meant, and say in the report what you chose.
OUTPUT FORMAT — only edit blocks, nothing else:
### FILE: relative/path/File.kt
<<<<<<< SEARCH
exact existing lines (copy them EXACTLY, enough to be unique)
=======
replacement lines
>>>>>>> REPLACE
(several blocks per file are fine). For a NEW file use an empty SEARCH part. Paths are relative to the project root."""

BLOCK = re.compile(r"### FILE:\s*(\S+)\s*\n<<<<<<< SEARCH\n(.*?)\n?=======\n(.*?)\n?>>>>>>> REPLACE", re.S)


def apply_edits(ws, text):
    applied, failed, touched = 0, [], set()
    for m in BLOCK.finditer(text):
        rel, old, new = m.group(1).strip().strip("`"), m.group(2), m.group(3)
        if FORBIDDEN.search(rel) or rel.startswith("/") or ".." in rel:
            failed.append(f"{rel}: path not allowed"); continue
        p = ws / rel
        if not old.strip():
            if p.exists() and p.read_text("utf-8", "replace").strip():
                failed.append(f"{rel}: file already exists — use SEARCH/REPLACE on it"); continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(new.rstrip("\n") + "\n", "utf-8"); applied += 1; touched.add(rel); continue
        if not p.exists():
            failed.append(f"{rel}: file not found"); continue
        cur = p.read_text("utf-8", "replace")
        if cur.count(old) == 1:
            p.write_text(cur.replace(old, new, 1), "utf-8"); applied += 1; touched.add(rel); continue
        # tolerate trailing-space / indentation-width differences
        norm = lambda s: "\n".join(l.rstrip() for l in s.split("\n"))  # noqa: E731
        if norm(cur).count(norm(old)) == 1:
            p.write_text(norm(cur).replace(norm(old), new, 1), "utf-8"); applied += 1; touched.add(rel); continue
        failed.append(f"{rel}: SEARCH text {'not found' if cur.count(old) == 0 else 'not unique'}:\n{old[:600]}")
    return applied, failed, touched


# ---------------------------------------------------------------- build + tests
def build(ws, extra=""):
    res = ws / "app/src/debug/res/values"
    res.mkdir(parents=True, exist_ok=True)
    marker = res / "evo_sandbox.xml"
    if "evo.sandbox" in extra:   # the sandbox app is called "NEXA Sandbox" on the phone
        marker.write_text('<?xml version="1.0" encoding="utf-8"?>\n<resources><string name="app_name">NEXA Sandbox</string></resources>\n', "utf-8")
    elif marker.exists():
        marker.unlink()
    import shutil
    shutil.rmtree(ws / "app/build/test-results", ignore_errors=True)   # never count an old run's results
    shutil.rmtree(ws / "app/build/outputs/apk", ignore_errors=True)
    code, out = sh(f"{GRADLE} -q --console=plain testDebugUnitTest assembleDebug {extra}", ws, timeout=3000, env=safe_env())
    if code != 0 and INFRA.search(out):      # machine hiccup (memory / network), not a code bug → one clean retry
        log("infra failure — retrying build once")
        sh(f"{GRADLE.split()[0]} --stop", ws, timeout=120, env=safe_env())
        code, out = sh(f"{GRADLE} -q --console=plain testDebugUnitTest assembleDebug {extra}", ws, timeout=3000, env=safe_env())
    total = failed = 0
    fails = []
    for x in (ws / "app/build/test-results/testDebugUnitTest").glob("*.xml"):
        try:
            r = ET.parse(x).getroot()
            total += int(r.get("tests", 0)); failed += int(r.get("failures", 0)) + int(r.get("errors", 0))
            for c in r.iter("testcase"):
                for e in c:
                    if e.tag in ("failure", "error"):
                        fails.append(f"TEST FAIL {c.get('classname')}.{c.get('name')}: {(e.get('message') or '')[:300]}\n{(e.text or '')[:800]}")
        except Exception:  # noqa: BLE001
            pass
    lines = out.splitlines()
    errs = [l for l in lines if l.startswith("e: ") or "error:" in l or "FAILED" in l]
    for i, l in enumerate(lines):             # gradle's own explanation is on the lines AFTER "What went wrong"
        if "What went wrong" in l:
            errs += lines[i:i + 8]
    apk = ws / "app/build/outputs/apk/debug/app-debug.apk"
    ok = code == 0 and apk.exists() and failed == 0
    detail = "\n".join(errs[:60] + fails[:15]) or out[-4000:]
    return ok, total, failed, detail, apk


INFRA = re.compile(r"daemon disappeared|OutOfMemoryError|Java heap space|Could not resolve|Connection reset|timed out|"
                   r"Unable to delete directory|Could not create service|lock .* timeout", re.I)
GRADLE = os.environ.get("EVO_GRADLE", "./gradlew --daemon --build-cache --parallel")


def quick_compile(ws, extra=""):
    """Fast check used inside the self-heal loop: compiles app + unit tests only (no tests, no APK)."""
    code, out = sh(f"{GRADLE} -q --console=plain compileDebugUnitTestKotlin {extra}", ws, timeout=1500, env=safe_env())
    errs = [l for l in out.splitlines() if l.startswith("e: ") or "error:" in l or "What went wrong" in l]
    return code == 0, "\n".join(errs[:60]) or out[-4000:]


def definition_files(detail, ws, limit=6):
    """For every compile error, find where the names used on the failing line are DEFINED (like a developer jumping to
    the definition), so the model sees real signatures instead of guessing parameters/fields."""
    names = set(re.findall(r"(?:Unresolved reference|No parameter with name|Cannot access|None of the following candidates)\W+'?(\w+)", detail))
    for m in re.finditer(r"file://(/[^:\s]+\.kt):(\d+):\d+", detail):
        try:
            line = Path(m.group(1)).read_text("utf-8", "replace").splitlines()[int(m.group(2)) - 1]
            names |= set(re.findall(r"\b([A-Z]\w{2,})\b", line)) | set(re.findall(r"\b(\w{3,})\s*\(", line))
        except Exception:  # noqa: BLE001
            pass
    skip = {"Text", "Modifier", "Column", "Row", "Box", "Spacer", "String", "Int", "Long", "Float", "Boolean", "Unit", "List", "Map",
            "remember", "mutableStateOf", "launch", "let", "also", "apply", "run", "listOf", "setOf", "mapOf", "println", "require"}
    out = []
    for n in [x for x in names if x not in skip][:25]:
        code, res = sh(f"grep -rlE {json.dumps(r'(fun|class|object|interface|val|var|enum class|data class)( <[^>]+>)? +([A-Za-z_.]+\.)?' + n + r'\b')} "
                       "--include=*.kt app/src/main | head -n 3", ws, timeout=60)
        for rel in res.split():
            if rel not in out:
                out.append(rel)
        if len(out) >= limit:
            break
    return out[:limit]


def error_files(detail, ws):
    rels = []
    for m in re.finditer(r"file://(/[^:\s]+\.kt)", detail):
        try:
            rels.append(Path(m.group(1)).resolve().relative_to(ws.resolve()).as_posix())
        except Exception:  # noqa: BLE001
            pass
    for m in re.finditer(r"TEST FAIL ([\w.]+)\.", detail):
        cls = m.group(1).split(".")[-1]
        rels += [p.relative_to(ws).as_posix() for p in ws.glob(f"app/src/test/**/{cls}.kt")]
    return list(dict.fromkeys(rels))[:8]


def security_scan(diff):
    notes = []
    adds = "\n".join(l for l in diff.splitlines() if l.startswith("+"))
    if re.search(r"(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*\"[A-Za-z0-9_\-]{16,}\"", adds):
        notes.append("⚠️ Code mein koi secret/key jaisa text likha mila — check karo.")
    perms = re.findall(r'uses-permission android:name="android\.permission\.(\w+)"', adds)
    if perms:
        notes.append("Nayi Android permissions: " + ", ".join(sorted(set(perms))))
    hosts = sorted(set(re.findall(r'https?://([a-zA-Z0-9.-]+)', adds)) - {"nexa-brain-nexa-4f99.vercel.app", "schemas.android.com"})
    if hosts:
        notes.append("Naye internet address: " + ", ".join(hosts[:8]))
    if re.search(r"Runtime\.getRuntime\(\)\.exec|ProcessBuilder\(", adds):
        notes.append("⚠️ Code shell commands chala raha hai.")
    return notes or ["Koi security problem nahi mila (secrets, permissions, naye servers, shell — sab check kiya)."]


# ---------------------------------------------------------------- adaptive helpers (Engine 2.0)
class Clock:
    """Time budget + honest ETA for the owner's screen."""
    def __init__(self, minutes):
        self.t0, self.budget = time.time(), minutes * 60

    def left(self):
        return max(1, int((self.budget - (time.time() - self.t0)) / 60) + 1)

    def over(self, factor=1.0):
        return time.time() - self.t0 > self.budget * factor

    def tag(self):
        return f" · ~{self.left()} min baaki"


LESSONS = []


def load_lessons():
    global LESSONS
    try:
        LESSONS = call("GET", "/v1/evo/w/lessons", timeout=60).get("lessons", [])
    except Exception:  # noqa: BLE001
        LESSONS = []


def relevant_lessons(text, k=12):
    words = set(w.lower() for w in re.findall(r"[A-Za-z]{4,}", text or ""))
    scored = []
    for l in LESSONS:
        lw = set(w.lower() for w in re.findall(r"[A-Za-z]{4,}", l["sig"] + " " + l["lesson"]))
        s = len(words & lw) + min(l.get("hits", 1), 5) * 0.3
        scored.append((s, l["lesson"]))
    best = [x for s, x in sorted(scored, reverse=True)[:k] if s > 0.5]
    return ("\n\nLESSONS NEXA LEARNED FROM ITS OWN PAST BUILD ERRORS (follow them):\n- " + "\n- ".join(best)) if best else ""


def error_sig(detail):
    first = next((l for l in detail.splitlines() if l.startswith("e: ") or "TEST FAIL" in l or "error:" in l), detail[:200])
    first = re.sub(r"file://\S+?:\d+:\d+", "", first)
    first = re.sub(r"\d+", "N", first)
    return first.strip()[:240]


def record_lesson(detail, fix_text):
    m = re.search(r"^LESSON:\s*(.{10,400})$", fix_text or "", re.M)
    if not m:
        return
    try:
        call("POST", "/v1/evo/w/lesson", {"sig": error_sig(detail), "lesson": m.group(1).strip()}, timeout=60, tries=1)
    except Exception:  # noqa: BLE001
        pass


def grep_uses(ws, symbols, limit=60):
    out = []
    for sym in [s for s in symbols if re.fullmatch(r"[A-Za-z_][\w.]{2,60}", s or "")][:10]:
        code, res = sh(f"grep -rn --include=*.kt -F {json.dumps(sym)} app/src | head -n 8", ws, timeout=60)
        if res.strip():
            out.append(f"-- uses of {sym}:\n{res.strip()}")
    return "\n".join(out)[:12000]


HEALS = [0]      # self-fixes in the current task (shown in the report)


def heal(tid, ws, req, touched, clock, sid, rounds, label):
    """Fast self-heal loop on compile errors (compile only — seconds, not minutes)."""
    for rnd in range(1, rounds + 1):
        ok, detail = quick_compile(ws, f"-Pevo.sandbox={sid}")
        if ok:
            return True, ""
        progress(tid, f"{label}: compile error — theek kar rahi hoon ({rnd}/{rounds}){clock.tag()}", detail[:3000])
        fix, _ = llm("fix", RULES + relevant_lessons(detail), f"Compiling after your change for \"{req}\" FAILED.\nERRORS:\n{detail[:15000]}\n\n"
                     "Find the ROOT CAUSE and fix it. First line of your answer: `LESSON: <one general rule that avoids this kind of error>`, "
                     f"then the edit blocks. The DEFINITIONS files show the real signatures — use them, don't guess.\n\nFILES:\n"
                     f"{read_files(ws, list(dict.fromkeys(error_files(detail, ws) + sorted(touched) + definition_files(detail, ws))), 220_000)}", 40000)
        a, _, t2 = apply_edits(ws, fix); touched |= t2
        HEALS[0] += 1
        if a:
            ok2, _ = quick_compile(ws, f"-Pevo.sandbox={sid}")
            if ok2:
                record_lesson(detail, fix)
                return True, ""
    ok, detail = quick_compile(ws, f"-Pevo.sandbox={sid}")
    return ok, detail


def chunks(steps, n):
    return [steps[i:i + n] for i in range(0, len(steps), n)] or [steps]


# ---------------------------------------------------------------- several AI helpers on one task (v0.53)
HELPERS = int(os.environ.get("EVO_HELPERS", "3"))


def helper_models(n):
    """The best coding models right now (server ranks them by live health); one per helper."""
    try:
        r = call("GET", "/v1/evo/w/helpers", timeout=60, tries=2)
        ms = [m for m in (r.get("helpers") or []) if isinstance(m, str)] if isinstance(r, dict) else []
    except Exception as e:  # noqa: BLE001
        log(f"helper list failed: {str(e)[:120]}")
        ms = []
    return ms[:n]


def llm_as(prefer, role, system, prompt, max_tokens=24000):
    r = call("POST", "/v1/evo/w/llm2", {"role": role, "system": system, "prompt": prompt, "max_tokens": max_tokens,
                                         "prefer": prefer}, timeout=290, tries=2)
    return r["text"], r.get("model", "?")


def reset_ws(ws, base_sha):
    sh(f"git reset -q --hard {base_sha} && git clean -fdq app/src", ws)


def helper_score(compiled, judge, changed_lines, failed_edits, heals):
    """Pure (unit-tested): one helper's fix, 0-10. Must compile; then the reviewer's mark, a small change, few retries."""
    if not compiled:
        return 0.0
    s = 5.0 + 4.0 * max(0.0, min(1.0, float(judge) / 10.0))
    s += 1.0 if changed_lines <= 150 else 0.5 if changed_lines <= 400 else 0.0
    s -= min(1.5, 0.5 * failed_edits) + 0.5 * heals
    return round(max(0.5, min(10.0, s)), 1)


def parse_judge(text, ns):
    """Pure (unit-tested): the reviewer's JSON → {candidate number: mark 0-10}; missing marks are 6."""
    out = {n: 6.0 for n in ns}
    try:
        d = json.loads(re.search(r"\{.*\}", text or "", re.S).group(0)).get("scores") or {}
        for k, v in d.items():
            n = int(str(k).strip().lstrip("#").split()[-1])
            if n in out:
                out[n] = max(0.0, min(10.0, float(v)))
    except Exception:  # noqa: BLE001
        pass
    return out


def helper_note(cands, best):
    """Pure (unit-tested): the line for the owner's report (easy Hinglish, no technical words)."""
    if not cands:
        return ""
    others = []
    for c in cands:
        if c is best:
            continue
        others.append(f"Helper {c['n']} {c['score']}/10" if c.get("ok") else f"Helper {c['n']} ka code chala nahi")
    return (f"🤝 {len(cands)} AI helpers ne alag-alag fix banaye — sabse achha chuna: Helper {best['n']} ({best['score']}/10)"
            + (". Baaki: " + ", ".join(others) if others else "") + ".")


def run_helpers(tid, ws, req, kind, refs, plan, pmap, uses, read, rules, clock, sid, base_sha, fix_rounds):
    """Each helper (a different AI model) writes its own complete fix; each is compiled, the reviewer marks them,
    and the best one goes on to the full build + tests. Returns (touched, applied, note) or None (use the old path)."""
    models = helper_models(HELPERS)
    if len(models) < 2:
        return None
    progress(tid, f"{len(models)} AI helpers alag-alag code likh rahe hain{clock.tag()}")
    cur = read_files(ws, list(dict.fromkeys(read)))
    code_prompt = (f"{kind}:\n\"\"\"{req}\"\"\"\n\nREFERENCE ANALYSIS:\n{refs[:40000] or '(none)'}\n\nPLAN:\n{json.dumps(plan, ensure_ascii=False)[:8000]}\n\n"
                   f"PROJECT MAP:\n{pmap[:25000]}\n\nCALL-SITES:\n{uses or '(none)'}\n\nCURRENT FILES:\n{cur}\n\nWrite the complete implementation now as edit blocks.")
    from concurrent.futures import ThreadPoolExecutor
    outs = []
    with ThreadPoolExecutor(len(models)) as ex:
        futs = [ex.submit(llm_as, m, "code", rules, code_prompt, 60000) for m in models]
        for m, f in zip(models, futs):
            try:
                text, used = f.result()
                outs.append((m, text, used))
            except Exception as e:  # noqa: BLE001
                outs.append((m, None, f"{m} ({str(e)[:60]})"))
    cands = []
    for i, (m, text, used) in enumerate(outs, 1):
        reset_ws(ws, base_sha)
        c = {"n": i, "model": used or m, "ok": False, "score": 0.0, "changed": 99999, "failed": 0, "heals": 0}
        cands.append(c)
        if not text:
            continue
        applied, failed, touched = apply_edits(ws, text)
        c.update(applied=applied, failed=len(failed), touched=sorted(touched))
        if applied == 0:
            continue
        before = HEALS[0]
        ok, detail = heal(tid, ws, req, touched, clock, sid, 1, f"Helper {i}")
        c.update(ok=ok, heals=HEALS[0] - before, errors="" if ok else detail[:800], touched=sorted(touched))
        sh("git add -A", ws)
        _, diff = sh(f"git -c core.quotepath=off diff --cached {base_sha} -- . ':(exclude)app/src/debug/res/values/evo_sandbox.xml'", ws)
        patch = Path(f"/tmp/cand-{tid}-{i}.patch")
        patch.write_text(diff if diff.endswith("\n") else diff + "\n", "utf-8")
        c.update(patch=str(patch), diff=diff,
                 changed=sum(1 for l in diff.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))))
        progress(tid, f"Helper {i}: {'code chal gaya ✓' if ok else 'code mein galti ✗'} ({c['changed']} lines){clock.tag()}")
    good = [c for c in cands if c["ok"]]
    marks = {c["n"]: 6.0 for c in good}
    if len(good) >= 2:
        try:
            jt, _ = llm("review", "You are NEXA's strict code reviewer. Answer with JSON only.",
                        f"REQUEST:\n{req}\nACCEPTANCE: {json.dumps(plan.get('acceptance', []), ensure_ascii=False)}\n\n"
                        + "\n\n".join(f"CANDIDATE {c['n']} DIFF:\n{c['diff'][:30000]}" for c in good)
                        + "\n\nMark each candidate 0-10: does it fully and correctly do the request (wired into the UI, no "
                          "placeholders/TODOs, nothing half-done), crash or regression risk, clean code. JSON: "
                          "{\"scores\": {\"<candidate number>\": <0-10>}, \"why\": {\"<candidate number>\": \"one line\"}}", 4000)
            marks = parse_judge(jt, [c["n"] for c in good])
        except Exception as e:  # noqa: BLE001
            log(f"review of helpers failed: {str(e)[:120]}")
    for c in cands:
        c["score"] = helper_score(c["ok"], marks.get(c["n"], 6.0), c["changed"], c["failed"], c["heals"])
    if good:
        best = max(good, key=lambda c: (c["score"], -c["changed"]))
    else:
        tried = [c for c in cands if c.get("patch")]
        best = min(tried, key=lambda c: len(c.get("errors", ""))) if tried else None
    reset_ws(ws, base_sha)
    if not best:
        return None
    code, out = sh(f"git apply --whitespace=nowarn {best['patch']}", ws)
    if code != 0:
        log(f"best helper's patch did not apply: {out[:300]}")
        reset_ws(ws, base_sha)
        return None
    touched = set(best.get("touched") or [])
    if not best["ok"]:
        ok, _ = heal(tid, ws, req, touched, clock, sid, fix_rounds, "Code")
        if not ok:
            log("no helper's code compiled even after fixing — continuing with the normal path")
    progress(tid, f"Helper {best['n']} ka fix chuna ({best['score']}/10){clock.tag()}")
    return touched, max(1, best.get("applied", 1)), helper_note(cands, best)


# ---------------------------------------------------------------- task types
def develop(task, sandbox, history, versions):
    tid, sid = task["id"], task["sandbox_id"]
    ws = Path(f"/tmp/ws-{tid}")
    t_start = time.time()
    HEALS[0] = 0
    progress(tid, "Sandbox ka code la rahi hoon")
    prepare(ws, sandbox["head_snap"], "evo-deps.tar.gz")
    load_lessons()
    parent = sandbox["head_snap"]
    base_sha = sh("git rev-parse HEAD", ws)[1].strip()
    progress(tid, "Apne code ko samajh rahi hoon (project map)")
    pmap = project_map(ws)
    req = task["request"]
    refs = task.get("refs_text") or ""
    mem = "\n".join(f"- [{h['kind']}] {h['request'][:300]} → {h['status']}: {(h['result'] or '')[:300]}" for h in history) or "(first task in this sandbox)"
    vers = "\n".join(f"- v{v['n']}: {v['summary'][:300]} (tests {v['tests_total']}, failed {v['tests_failed']})" for v in versions) or "(no versions yet)"
    guess = retrieve(ws, req + " " + refs[:3000])
    kind = "BUG REPORT on this sandbox version — find the root cause and fix it" if task["kind"] == "bug" else "NEW DEVELOPMENT request"
    progress(tid, "Plan bana rahi hoon (size + ETA bhi)")
    plan_txt, model = llm("plan", "You are NEXA's chief architect planning a change to NEXA's own Android code. Answer with JSON only.",
        f"{kind}:\n\"\"\"{req}\"\"\"\n\nREFERENCE ANALYSIS (from attached files):\n{refs[:40000] or '(none)'}\n\n"
        f"THIS SANDBOX'S DEVELOPMENT MEMORY:\n{mem}\nVERSIONS:\n{vers}\n\nPROJECT MAP (path (size) — doc :: declarations):\n{pmap}\n\n"
        f"Files that mention the request's words: {guess}\n{relevant_lessons(req)}\n\n"
        "Return JSON: {\"title\": short, \"understanding\": what the owner wants (Hinglish, 2-3 lines), "
        "\"size\": \"small\"|\"medium\"|\"large\" (small = 1-3 files tweak, medium = a real feature in 3-8 files, large = a new subsystem), "
        "\"missing\": capabilities NEXA lacks for this, \"read_files\": up to 16 existing files you must read/change, "
        "\"grep\": up to 8 class/function names whose call-sites you need to see, "
        "\"new_files\": files to create, \"steps\": ordered implementation steps (each one concrete), \"acceptance\": checks that prove it works, "
        "\"impact\": other features that could be affected, \"risks\": [..]}", 8000)
    try:
        plan = json.loads(re.search(r"\{.*\}", plan_txt, re.S).group(0))
    except Exception:  # noqa: BLE001
        plan = {"title": req[:60], "read_files": guess, "steps": [req], "acceptance": [], "understanding": req, "size": "medium"}
    size = plan.get("size") if plan.get("size") in SIZES else "medium"
    minutes, fix_rounds, review_rounds = SIZES[size]
    clock = Clock(minutes)
    read = [f for f in (plan.get("read_files") or []) if (ws / f).is_file()][:16] or guess
    uses = grep_uses(ws, plan.get("grep") or [])
    steps = [str(x) for x in (plan.get("steps") or [req])]
    phases = chunks(steps, 3) if size == "large" and len(steps) > 4 else [steps]
    if LLM_STATE["quota_out"] and size in ("medium", "large"):
        defer(tid, f"({size} kaam hai — kamzor backup AI se nahi banaungi, quality kharab hogi)")
    progress(tid, f"Plan taiyar ({size}, {len(steps)} steps, {len(phases)} phase): {plan.get('title', '')[:70]}{clock.tag()}", json.dumps(plan)[:3000])
    touched, applied_total, fix_log = set(), 0, []
    rules = RULES + relevant_lessons(req + " " + " ".join(steps))
    good_phase, good_sha = 0, ""
    helped, team_note = None, ""
    if len(phases) == 1 and HELPERS > 1 and size in ("small", "medium") and not LLM_STATE["quota_out"] and not clock.over(0.3):
        try:
            helped = run_helpers(tid, ws, req, kind, refs, plan, pmap, uses, read, rules, clock, sid, base_sha, fix_rounds)
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001
            log(f"helpers skipped: {str(e)[:200]}")
            reset_ws(ws, base_sha)
            helped = None
    if helped:
        touched, applied_total, team_note = helped
    for pi, phase in (enumerate(phases, 1) if not helped else []):
        if pi > 1 and LLM_STATE["quota_out"] and good_phase >= 1:
            log("AI quota ran out mid-task — keeping the finished parts"); break
        label = f"Phase {pi}/{len(phases)}" if len(phases) > 1 else "Code"
        progress(tid, f"{label}: code likh rahi hoon{clock.tag()}")
        cur = read_files(ws, list(dict.fromkeys(read + sorted(touched))))
        only = (f"\n\nThis is phase {pi} of {len(phases)}. Implement ONLY these steps now (earlier phases are already in the files):\n- "
                + "\n- ".join(phase)) if len(phases) > 1 else ""
        code_prompt = (f"{kind}:\n\"\"\"{req}\"\"\"\n\nREFERENCE ANALYSIS:\n{refs[:40000] or '(none)'}\n\nPLAN:\n{json.dumps(plan, ensure_ascii=False)[:8000]}{only}\n\n"
                       f"PROJECT MAP:\n{pmap[:25000]}\n\nCALL-SITES:\n{uses or '(none)'}\n\nCURRENT FILES:\n{cur}\n\nWrite the complete implementation now as edit blocks.")
        edits, model = llm("code", rules, code_prompt, 60000)
        applied, failed, t1 = apply_edits(ws, edits); touched |= t1
        if failed:
            progress(tid, f"{len(failed)} edit(s) match nahi hue — dobara kar rahi hoon{clock.tag()}")
            retry, _ = llm("fix", rules, "These edit blocks could not be applied:\n" + "\n\n".join(failed)[:12000] +
                           "\n\nCurrent files:\n" + read_files(ws, read + sorted(touched)) + "\n\nResend ONLY corrected edit blocks for them.", 40000)
            a2, failed, t2 = apply_edits(ws, retry); applied += a2; touched |= t2
        applied_total += applied
        ok, detail = heal(tid, ws, req, touched, clock, sid, fix_rounds if len(phases) == 1 else 3, label)
        if ok:     # checkpoint: this part compiles — if a later part fails, this much can still become a version
            sh(f"git add -A && git -c user.email=evo@nexa -c user.name=NEXA commit -qm 'phase {pi}' --allow-empty", ws)
            good_phase, good_sha = pi, sh("git rev-parse HEAD", ws)[1].strip()
        else:
            fix_log.append(detail[:1500])
    if applied_total == 0:
        raise RuntimeError("Model ne koi bhi lagu hone layak change nahi diya. Request thoda aur detail mein likho.")
    # self-review: does the code really do everything that was asked? (catches half-done features / placeholders)
    for r in range(review_rounds):
        if clock.over(0.8):
            break
        progress(tid, f"Apna code khud review kar rahi hoon{clock.tag()}")
        sh("git add -A", ws)
        _, d = sh(f"git -c core.quotepath=off diff --cached {base_sha} -- . ':(exclude)app/src/debug/res/values/evo_sandbox.xml'", ws)
        rv, _ = llm("fix", rules, f"REVIEW your own change for: \"{req}\"\nACCEPTANCE: {json.dumps(plan.get('acceptance', []), ensure_ascii=False)}\n\n"
                    f"DIFF:\n{d[:60000]}\n\nCheck: is every part of the request really implemented and reachable by the user (UI wired, "
                    "navigation, permissions, persistence)? Any placeholder, TODO, fake data, unused code, main-thread heavy work, unescaped "
                    "regex brace, crash risk? If everything is complete reply exactly DONE. Otherwise reply with edit blocks that fix it.\n\n"
                    f"FILES:\n{read_files(ws, sorted(touched), 160_000)}", 40000)
        if rv.strip().upper().startswith("DONE") or not BLOCK.search(rv):
            break
        a, _, t2 = apply_edits(ws, rv); touched |= t2
        heal(tid, ws, req, touched, clock, sid, 3, "Review fix")
    ok = False
    detail = ""
    for rnd in range(1, fix_rounds + 2):
        progress(tid, f"Poora build + saare tests (round {rnd}){clock.tag()}")
        ok, total, nfail, detail, apk = build(ws, f"-Pevo.sandbox={sid}")
        if ok or rnd > fix_rounds or clock.over(1.6):
            break
        progress(tid, f"Test/build fail — wajah dhoondh kar theek kar rahi hoon ({rnd}/{fix_rounds}){clock.tag()}", detail[:3500])
        fix_log.append(detail[:1500])
        efiles = list(dict.fromkeys(error_files(detail, ws) + definition_files(detail, ws)))
        fix, _ = llm("fix", RULES + relevant_lessons(detail), f"The build/tests FAILED after your change for: \"{req}\".\nERRORS:\n{detail[:15000]}\n\n"
                     "Find the ROOT CAUSE (don't just silence it; never delete or weaken tests to pass) and fix it. "
                     "First line: `LESSON: <one general rule that avoids this kind of error>`, then edit blocks.\n\nFILES:\n"
                     f"{read_files(ws, efiles + sorted(touched), 200_000)}", 40000)
        a, f2, t2 = apply_edits(ws, fix); touched |= t2
        if a:
            record_lesson(detail, fix)
        else:
            fix_log.append("fix produced no applicable edits: " + "; ".join(x[:200] for x in f2))
    rest = []
    if not ok and len(phases) > 1 and good_phase >= 1:
        progress(tid, f"Poora feature pass nahi hua — pehle {good_phase} hisson ka version bana rahi hoon{clock.tag()}")
        sh(f"git reset -q --hard {good_sha} && git clean -fdq app/src", ws)
        ok, total, nfail, detail, apk = build(ws, f"-Pevo.sandbox={sid}")
        if ok:
            rest = [st for ph in phases[good_phase:] for st in ph]
    if not ok:
        raise RuntimeError(f"Build/test theek nahi ho paaya ({int((time.time() - t_start) / 60)} min, {len(fix_log)} koshish). Aakhri error:\n" + detail[:3000])
    shots = 0
    if not clock.over(1.4):
        try:
            shots = capture_shots(tid, ws, req, plan, touched, sid, base_sha)
        except Exception as e:  # noqa: BLE001
            log(f"screenshots skipped: {str(e)[:200]}")
        sh("rm -f app/src/test/java/ai/nexa/beyond/evoshots/EvoShotTest.kt", ws)
    mins = int((time.time() - t_start) / 60) + 1
    progress(tid, f"Build pass ✓ ({total} tests) — version pack kar rahi hoon")
    sh("git add -A", ws)
    _, diff = sh(f"git -c core.quotepath=off diff --cached {base_sha} -- . ':(exclude)app/src/debug/res/values/evo_sandbox.xml'", ws)
    _, stat = sh(f"git diff --cached --stat {base_sha} -- . ':(exclude)app/src/debug/res/values/evo_sandbox.xml'", ws)
    sec = security_scan(diff)
    snap_path, snap = snapshot(ws)
    upload(snap_path, snap, "snapshot")
    n = (sandbox.get("version_n") or 0) + 1
    apk_name = f"sbx{sid}-v{n}-{snap[4:12]}.apk"
    apk_sha = upload(apk, apk_name, "sandbox_apk")
    progress(tid, "Report likh rahi hoon")
    report, _ = llm("summary", "You write NEXA's upgrade report for its owner: a Class 10 student who is NOT a programmer and reads on "
        "a phone. Very simple Roman Hinglish — ONLY English letters, never Devanagari, in every line including the steps. STRICT: no file names, no class/function/variable names, no code, no technical words "
        "(API, WorkManager, StateFlow, polling, boilerplate, Kotlin, Gradle, unit test, edge case...). Describe only what the owner "
        "will SEE and DO inside the NEXA app. Never claim anything that is not in the diff.",
        f"Task: {req}\nPlan: {json.dumps(plan, ensure_ascii=False)[:4000]}\nFiles changed (for you only, don't list them):\n{stat[-3000:]}\n"
        f"Diff (part):\n{diff[:30000]}\nChecks: {total} passed, 0 failed. Security scan: {sec}\n"
        + (f"PARTIAL: only the first {good_phase} of {len(phases)} parts are in this version; the rest is queued as the next task. "
           "Say this honestly in 'Abhi ki kami'.\n" if rest else "") + "\n"
        "Format exactly:\n✨ **Kya naya hai** — 2-4 short bullets\n📱 **Kaise try karein** — 2-4 numbered steps inside the NEXA "
        "sandbox app (never mention Android Studio or a computer)\n⚠️ **Abhi ki kami** — 1-2 honest bullets\n✅ **Jaanch** — one line "
        f"like 'Saare {total} checks pass hue, koi security problem nahi mila.'\nMax 130 words.", 1500)
    report = re.sub(r"`?\b[\w/.-]+\.(kt|kts|xml|java|py|gradle)\b`?", "", report)
    summary = (plan.get("title") or req[:80]) + (f" (hissa {good_phase}/{len(phases)})" if rest else "") + f" — {total} checks pass, {mins} min"
    call("POST", "/v1/evo/w/done", {"task_id": tid, "ok": True, "snap": snap, "parent_snap": parent, "summary": summary,
                                    "report": report + (f"\n\n{team_note}" if team_note else "") + f"\n\n_⏱️ {mins} min mein bana · {len(fix_log) + HEALS[0]} baar khud galti theek ki"
                                              + (f" · 📸 {shots} screenshot" if shots else "") + "_",
                                    "diff": diff[:300000], "tests_total": total, "tests_failed": 0, "apk": apk_name, "apk_sha": apk_sha})
    if rest:
        call("POST", "/v1/evo/w/followup", {"task_id": tid, "text": f"{req}\n\nPichhle version mein pehle {good_phase} hisse ban chuke hain. "
                                             "Ab sirf ye baaki steps banao:\n- " + "\n- ".join(rest)}, timeout=60)


# ---------------------------------------------------------------- before/after screenshots
SHOT_TEST = "app/src/test/java/ai/nexa/beyond/evoshots/EvoShotTest.kt"


def _run_shots(ws, out_dir, sid=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {**safe_env(), "NEXA_SHOTS": str(out_dir)}
    extra = f"-Pevo.sandbox={sid}" if sid else ""
    code, out = sh(f"{GRADLE} -q --console=plain testDebugUnitTest --tests 'ai.nexa.beyond.evoshots.EvoShotTest' {extra}",
                   ws, timeout=1500, env=env)
    errs = [l for l in out.splitlines() if l.startswith("e: ") or "FAILED" in l or "Exception" in l]
    return sorted(out_dir.glob("*.png")), "\n".join(errs[:40]) or out[-3000:]


def capture_shots(tid, ws, req, plan, touched, sid, base_sha):
    """Renders the changed screens with fake data, once on the NEW code and once on the code before this task, and
    sends the pictures to the owner's report ("Pehle" / "Ab"). Skipped when no screen code changed."""
    ui = [f for f in sorted(touched) if f.endswith(".kt") and "/ui/" in f and "/test/" not in f]
    if not ui or not (ws / "app/src/test/java/ai/nexa/beyond/evoshots/EvoShot.kt").exists():
        return 0
    progress(tid, "Naye screen ki photo le rahi hoon (pehle / ab)")
    helper = (ws / "app/src/test/java/ai/nexa/beyond/evoshots/EvoShot.kt").read_text("utf-8")
    prompt = (f"The owner asked: \"{req}\". You changed these UI files:\n{read_files(ws, ui[:5], 90_000)}\n\nHELPER (already exists):\n{helper}\n\n"
              "Write the COMPLETE file app/src/test/java/ai/nexa/beyond/evoshots/EvoShotTest.kt: package ai.nexa.beyond.evoshots, "
              "`class EvoShotTest : EvoShotBase()` with 1-3 `@Test fun` that each call `EvoShot.capture(\"short_name\") { ... }` showing the "
              "changed/new UI; if the change is an ANIMATION, ALSO add one test calling `EvoShot.filmstrip(\"short_name_anim\", 6) { p -> ... }` "
              "that draws the animation at progress p (0..1) — drive alpha/scale/offset from p, not from a clock. Show the "
              "changed/new UI as the owner would see it. Use ONLY composables that are public/internal in the files above, with FAKE sample "
              "data (no network, no database, no ViewModel that needs Android services, no navigation controller; pass simple lambdas). "
              "If a screen needs a ViewModel, render its smaller stateless pieces instead. Answer with ONLY the Kotlin file, no fences.")
    test, _ = llm("code", "You write tiny Robolectric screenshot tests for a Jetpack Compose app. Output only Kotlin code.", prompt, 6000)
    test = re.sub(r"^```\w*\n|\n```\s*$", "", test.strip())
    (ws / SHOT_TEST).parent.mkdir(parents=True, exist_ok=True)
    (ws / SHOT_TEST).write_text(test, "utf-8")
    after = Path(f"/tmp/shots-{tid}/after")
    pngs, err = _run_shots(ws, after, sid)
    if not pngs:
        fix, _ = llm("fix", "Fix this Kotlin screenshot test so it compiles and runs. Output only the full corrected Kotlin file.",
                     f"TEST:\n{(ws / SHOT_TEST).read_text('utf-8')}\n\nERRORS:\n{err[:6000]}\n\nFILES:\n{read_files(ws, ui[:5] + definition_files(err, ws), 90_000)}", 6000)
        (ws / SHOT_TEST).write_text(re.sub(r"^```\w*\n|\n```\s*$", "", fix.strip()), "utf-8")
        pngs, err = _run_shots(ws, after, sid)
    if not pngs:
        log("screenshot test did not run: " + err[:300])
        return 0
    # "before": same test on the code as it was before this task (missing composables simply mean no 'before' picture)
    before_dir, base_ws = Path(f"/tmp/shots-{tid}/before"), Path(f"/tmp/wsb-{tid}")
    sh(f"rm -rf {base_ws} && git worktree add -q -f {base_ws} {base_sha}", ws)
    before = []
    if (base_ws / "gradlew").exists():
        os.chmod(base_ws / "gradlew", 0o755)
        (base_ws / SHOT_TEST).parent.mkdir(parents=True, exist_ok=True)
        (base_ws / SHOT_TEST).write_text((ws / SHOT_TEST).read_text("utf-8"), "utf-8")
        before, _ = _run_shots(base_ws, before_dir, sid)
    sh(f"git worktree remove -f {base_ws}", ws)
    sent = 0
    for label, files in (("after", pngs), ("before", before)):
        for f in files[:3]:
            data = f.read_bytes()
            if len(data) > 1_400_000:
                continue
            call("POST", "/v1/evo/w/shot", {"task_id": tid, "name": f.stem, "label": label,
                                            "png_b64": base64.b64encode(data).decode()}, timeout=90)
            sent += 1
    return sent


# ---------------------------------------------------------------- weekly encrypted backup (GitHub runs only)
def backup_if_due(hk):
    tok, repo = os.environ.get("EVO_GH_TOKEN"), os.environ.get("GITHUB_REPOSITORY")
    if not (hk or {}).get("backup_due") or not tok or not repo:
        return
    log("weekly backup")
    blob, headers = fetch_raw("/v1/evo/w/backup")
    name = time.strftime("nexa-%Y%m%d-%H%M.bin")
    gh = lambda m, path, body=None: _gh(m, f"https://api.github.com/repos/{repo}{path}", tok, body)  # noqa: E731
    st, ref = gh("GET", "/git/ref/heads/nexa-backups")
    if st == 404:
        st, main = gh("GET", "/git/ref/heads/main")
        gh("POST", "/git/refs", {"ref": "refs/heads/nexa-backups", "sha": main["object"]["sha"]})
    st, _ = gh("PUT", f"/contents/backups/{name}", {"message": f"NEXA backup {name}", "branch": "nexa-backups",
                                                     "content": base64.b64encode(blob).decode()})
    if st not in (200, 201):
        log(f"backup push failed {st}"); return
    st, items = gh("GET", "/contents/backups?ref=nexa-backups")
    if st == 200 and isinstance(items, list):
        for it in sorted(items, key=lambda x: x["name"])[:-8]:      # keep the newest 8
            gh("DELETE", f"/contents/backups/{it['name']}", {"message": "old backup", "sha": it["sha"], "branch": "nexa-backups"})
    call("POST", "/v1/evo/w/backup/done", {"name": name, "size": len(blob)}, timeout=60)
    log(f"backup stored: {name} ({len(blob)} bytes)")


def _gh(method, url, tok, body=None):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json",
                                          "Content-Type": "application/json", "User-Agent": "NEXA-Evolution"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        return e.code, {}


def housekeep():
    try:
        return call("POST", "/v1/evo/w/housekeep", {}, timeout=60, tries=2)
    except Exception as e:  # noqa: BLE001
        log(f"housekeep failed: {str(e)[:120]}")
        return {}



def _replace_tree(ws, snap):
    """Swap the workspace's source files for another snapshot (keeps .git and the binary deps)."""
    for rel in files_for_snapshot(ws):
        (ws / rel).unlink()
    tmp = Path("/tmp/evo-dl"); tmp.mkdir(exist_ok=True)
    if not (tmp / snap).exists():
        download(snap, tmp / snap)
    extract(tmp / snap, ws)


def rebase(task, sandbox, prod_snap):
    """Carries a sandbox's changes onto the CURRENT production source with a real 3-way merge, then builds + tests."""
    tid, sid = task["id"], task["sandbox_id"]
    ws = Path(f"/tmp/ws-{tid}")
    progress(tid, "Naye NEXA par shift kar rahi hoon (3-way merge)")
    prepare(ws, sandbox["base_snap"], "evo-deps.tar.gz")                       # commit: old base
    g = "git -c user.email=evo@nexa -c user.name=NEXA"
    _replace_tree(ws, sandbox["head_snap"]); sh(f"git add -A && {g} commit -qm sandbox", ws)    # commit: sandbox head
    sh("git branch -f sandbox HEAD && git checkout -q -b prod HEAD~1", ws)
    _replace_tree(ws, prod_snap); sh(f"git add -A && {g} commit -qm production", ws)            # commit: production
    code, out = sh(f"{g} cherry-pick sandbox", ws)
    if code != 0:
        conflicted = [l.strip() for l in sh("git diff --name-only --diff-filter=U", ws)[1].splitlines() if l.strip()]
        progress(tid, f"{len(conflicted)} file(s) mein dono versions takra rahe hain — samajh kar mila rahi hoon")
        fix, _ = llm("fix", RULES, "These files contain git conflict markers (<<<<<<< ======= >>>>>>>) after merging the sandbox's "
                     "changes onto the newer production NEXA. Keep BOTH: every production feature AND the sandbox's change. "
                     "Return edit blocks that replace each conflicted region with the correct merged code.\n\n"
                     + read_files(ws, conflicted, 200_000), 40000)
        apply_edits(ws, fix)
        left = [f for f in conflicted if "<<<<<<<" in (ws / f).read_text("utf-8", "replace")]
        if left:
            raise RuntimeError("Merge poora nahi ho paaya (" + ", ".join(left) + "). Sandbox mein 'Aur develop karo' se dobara banwao.")
        sh(f"git add -A && {g} -c core.editor=true cherry-pick --continue", ws)
    ok = False
    for rnd in range(1, MAX_FIX_ROUNDS + 1):
        progress(tid, f"Merge ke baad build + tests (round {rnd})")
        ok, total, nfail, detail, apk = build(ws, f"-Pevo.sandbox={sid}")
        if ok:
            break
        fix, _ = llm("fix", RULES, f"After moving the sandbox's change onto the newer production NEXA the build/tests FAILED.\nERRORS:\n"
                     f"{detail[:15000]}\n\nFix the root cause, keeping all production features.\n\nFILES:\n{read_files(ws, error_files(detail, ws), 200_000)}", 40000)
        apply_edits(ws, fix)
    if not ok:
        raise RuntimeError("Naye NEXA par shift karne ke baad build/test pass nahi hua:\n" + detail[:3000])
    snap_path, snap = snapshot(ws)
    upload(snap_path, snap, "snapshot")
    n = (sandbox.get("version_n") or 0) + 1
    apk_name = f"sbx{sid}-v{n}-{snap[4:12]}.apk"
    apk_sha = upload(apk, apk_name, "sandbox_apk")
    _, diff = sh("git -c core.quotepath=off diff HEAD~1 -- . ':(exclude)app/src/debug/res/values/evo_sandbox.xml'", ws)
    call("POST", "/v1/evo/w/done", {"task_id": tid, "ok": True, "snap": snap, "parent_snap": sandbox["head_snap"], "base_snap": prod_snap,
                                    "summary": f"Naye NEXA par shift — {total} tests pass", "diff": diff[:300000],
                                    "report": "## Kya hua\nAsli NEXA naye version par tha, isliye is sandbox ke saare changes us par 3-way merge se "
                                              f"le gayi, phir poora build + {total} tests chalaye — sab pass. Ab Approve karne par koi naya feature nahi khoega.\n\n"
                                              "**Security:** " + " ".join(security_scan(diff)),
                                    "tests_total": total, "tests_failed": 0, "apk": apk_name, "apk_sha": apk_sha})


def release(task, rel):
    tid = task["id"]
    ws = Path(f"/tmp/ws-{tid}")
    progress(tid, f"Approved version {rel['version_name']} ka final build")
    prepare(ws, task["snap"], "evo-deps.tar.gz")
    ks = Path("/tmp/evo-key.bin")
    download("evo-keystore.bin", ks)
    ok, total, nfail, detail, apk = build(ws, f"-Pevo.versionName={rel['version_name']} -Pevo.versionCode={rel['version_code']} -Pevo.keystore={ks}")
    ks.unlink(missing_ok=True)
    if not ok:
        raise RuntimeError("Approved version ka production build fail hua — production nahi badla.\n" + detail[:3000])
    name = f"NEXA-{rel['version_name']}.apk"
    sha = upload(apk, name, "release_apk")
    progress(tid, "Publish + health check")
    call("POST", "/v1/evo/w/done", {"task_id": tid, "ok": True, "snap": task["snap"], "tests_total": total, "tests_failed": 0,
                                    "apk": name, "apk_sha": sha, "summary": f"NEXA {rel['version_name']}"})


def main():
    if "--backup-only" in sys.argv:          # separate workflow step: the only place the repo token exists
        try:
            backup_if_due(housekeep())
        except Exception as e:  # noqa: BLE001
            log(f"backup failed: {str(e)[:200]}")
        return 0
    idle_until = START + IDLE_WAIT
    housekeep()
    while time.time() - START < MAX_RUN - NEED_FOR_TASK or (MAX_RUN > 4 * 3600 and time.time() - START < MAX_RUN):
        try:
            c = call("POST", "/v1/evo/w/claim", {}, timeout=60)
        except Exception as e:  # noqa: BLE001
            log(f"claim failed: {str(e)[:200]}")
            if time.time() > idle_until:
                return 1
            time.sleep(30); continue
        t = c.get("task") if isinstance(c, dict) else None
        if not t:
            if time.time() > idle_until:
                log("no work — exiting"); return
            time.sleep(30); continue
        log(f"task {t['id']} ({t['kind']})")
        try:
            if t["kind"] == "release":
                release(t, c["release"])
            elif t["kind"] == "rebase":
                rebase(t, c["sandbox"], c["prod_snap"])
            else:
                develop(t, c["sandbox"], c.get("history") or [], c.get("versions") or [])
        except Cancelled:
            log("cancelled by owner")
        except Deferred as e:
            log(f"deferred until the AI quota resets: {e}")
        except Exception as e:  # noqa: BLE001
            log(f"task failed: {type(e).__name__}")
            try:
                call("POST", "/v1/evo/w/done", {"task_id": t["id"], "ok": False, "error": str(e)[:6000]})
            except Exception:  # noqa: BLE001
                pass
        idle_until = time.time() + IDLE_WAIT
        housekeep()


if __name__ == "__main__":
    sys.exit(main())
