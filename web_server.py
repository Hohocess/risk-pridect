#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""网页版分析服务: 为「导入视频」提供 检测 + 风险标注 + 报告 的后端。

启动:  python web_server.py            (默认 http://127.0.0.1:8010/)
       python web_server.py --port 9000

流程: 网页 POST /api/analyze 上传视频 -> 服务器用 AnalysisEngine 逐帧检测/跟踪/评分,
      导出带目标框与风险标注的 mp4 + JSON 报告 -> 网页轮询 /api/status/<id>,
      完成后把视频换成标注结果并绘制风险-时间曲线。
"""
import argparse
import json
import mimetypes
import os
import sys
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, 'py_deps'))
sys.path.insert(0, ROOT)

OUT_ROOT = os.path.join(ROOT, 'samples', 'web_out')
MAX_UPLOAD = 512 * 1024 * 1024
VIDEO_EXT = {'.mp4', '.mov', '.avi', '.mkv', '.m4v', '.webm'}

JOBS = {}
JOBS_LOCK = threading.Lock()
QUEUE = []
ENGINE = None
ENGINE_LOCK = threading.Lock()


def get_engine():
    global ENGINE
    with ENGINE_LOCK:
        if ENGINE is None:
            from engine import AnalysisEngine
            ENGINE = AnalysisEngine(logger=lambda m: WEBLOG.append(str(m)))
        return ENGINE


WEBLOG = []


def run_job(job):
    jid = job['id']
    src = job['src']
    dst = os.path.join(job['dir'], 'annotated.mp4')

    def progress(done, total, _res):
        job['done'] = int(done)
        job['total'] = int(total) or 1
        job['progress'] = min(1.0, job['done'] / float(job['total']))

    try:
        job['state'] = 'running'
        job['message'] = '检测与风险评估中…'
        eng = get_engine()
        report = eng.process_video(src, dst, save=True, progress=progress)
        report['video'] = '/api/media/' + jid
        job['video'] = report['video']
        job['report'] = report
        job['state'] = 'done'
        job['progress'] = 1.0
        job['message'] = '完成'
    except Exception as e:
        import traceback
        traceback.print_exc()
        job['state'] = 'error'
        job['message'] = '%s: %s' % (type(e).__name__, e)


def worker():
    while True:
        job = None
        with JOBS_LOCK:
            if QUEUE:
                job = QUEUE.pop(0)
        if job is None:
            time.sleep(0.15)
            continue
        run_job(job)


class Handler(BaseHTTPRequestHandler):
    server_version = 'DriveSafeWeb/1.0'
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        sys.stderr.write('[web] ' + (fmt % args) + '\n')

    # ---------------- helpers
    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _safe_path(self, rel):
        rel = urllib.parse.unquote(rel.split('?')[0])
        if rel in ('', '/'):
            rel = 'risk_web.html'
        p = os.path.realpath(os.path.join(ROOT, rel.lstrip('/')))
        if not p.startswith(os.path.realpath(ROOT) + os.sep):
            return None
        return p

    def _serve_file(self, path, body=True):
        if not path or not os.path.isfile(path):
            self._json({'error': 'not found'}, 404)
            return
        size = os.path.getsize(path)
        ctype = mimetypes.guess_type(path)[0] or 'application/octet-stream'
        if path.endswith('.mjs'):
            ctype = 'text/javascript'
        rng = self.headers.get('Range')
        start, end = 0, size - 1
        partial = False
        if rng and rng.startswith('bytes='):
            try:
                a, _, b = rng[6:].partition('-')
                start = int(a) if a else 0
                end = int(b) if b else size - 1
                end = min(end, size - 1)
                partial = True
            except ValueError:
                start, end, partial = 0, size - 1, False
        length = max(0, end - start + 1)
        self.send_response(206 if partial else 200)
        self.send_header('Content-Type', ctype)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(length))
        if partial:
            self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, end, size))
        self.end_headers()
        if not body:
            return
        with open(path, 'rb') as f:
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(262144, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def do_HEAD(self):
        # 浏览器/播放器可能先发 HEAD 探测长度与 Range 支持(只回响应头)
        path = urllib.parse.urlsplit(self.path).path
        if path.startswith('/api/media/'):
            jid = path.rsplit('/', 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(jid)
            if job and job.get('state') == 'done':
                self._serve_file(os.path.join(job['dir'], 'annotated.mp4'), body=False)
                return
        self._serve_file(self._safe_path(path), body=False)

    # ---------------- GET
    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == '/api/ping':
            self._json({'ok': True, 'engine': (ENGINE.detector.name if ENGINE else None)})
            return
        if path.startswith('/api/status/'):
            jid = path.rsplit('/', 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(jid)
                if job is None:
                    self._json({'error': 'unknown job'}, 404)
                    return
                self._json({
                    'id': jid,
                    'state': job['state'],
                    'progress': job.get('progress', 0.0),
                    'done': job.get('done', 0),
                    'total': job.get('total', 0),
                    'message': job.get('message', ''),
                    'video': job.get('video'),
                    'report': job.get('report'),
                })
            return
        if path.startswith('/api/media/'):
            jid = path.rsplit('/', 1)[-1]
            with JOBS_LOCK:
                job = JOBS.get(jid)
            if not job or job.get('state') != 'done':
                self._json({'error': 'not ready'}, 404)
                return
            self._serve_file(os.path.join(job['dir'], 'annotated.mp4'))
            return
        p = self._safe_path(path)
        if p is None:
            self._json({'error': 'forbidden'}, 403)
            return
        self._serve_file(p)

    # ---------------- POST
    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        if path != '/api/analyze':
            self._json({'error': 'not found'}, 404)
            return
        try:
            length = int(self.headers.get('Content-Length') or 0)
        except ValueError:
            length = 0
        if length <= 0:
            self._json({'error': '空请求体'}, 400)
            return
        if length > MAX_UPLOAD:
            self._json({'error': '视频过大(上限 512MB)'}, 413)
            return
        name = urllib.parse.unquote(self.headers.get('X-Filename') or 'video.mp4')
        ext = os.path.splitext(name)[1].lower() or '.mp4'
        jid = uuid.uuid4().hex[:12]
        jdir = os.path.join(OUT_ROOT, jid)
        os.makedirs(jdir, exist_ok=True)
        src = os.path.join(jdir, 'input' + ext)
        left = length
        with open(src, 'wb') as f:
            while left > 0:
                chunk = self.rfile.read(min(1048576, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        job = {
            'id': jid,
            'dir': jdir,
            'src': src,
            'name': name,
            'state': 'queued',
            'progress': 0.0,
            'done': 0,
            'total': 0,
            'message': '排队中…',
            'report': None,
        }
        with JOBS_LOCK:
            JOBS[jid] = job
            QUEUE.append(job)
        self._json({'id': jid})


def main():
    ap = argparse.ArgumentParser(description='网页版风险分析服务')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8010)
    args = ap.parse_args()
    os.makedirs(OUT_ROOT, exist_ok=True)
    t = threading.Thread(target=worker, daemon=True)
    t.start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print('DriveSafe 网页分析服务已启动: http://%s:%d/' % (args.host, args.port))
    print('打开上面的地址, 点「导入视频」即可自动检测并生成风险标注视频。')
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止')


if __name__ == '__main__':
    main()
