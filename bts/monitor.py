"""Live progress panel for Colab cells.

Shows: overall pipeline stages, current stage, progress bar, start time,
elapsed / remaining time, expected finish time (KST), throughput, latest
metrics, GPU memory and recent events. The status is also written to
<run>/status.json so it can be inspected after a disconnect (show_status).

Note: Colab runs one cell at a time, so the live panel is rendered *inside*
the running cell's output (a separate cell cannot run concurrently).
"""
from __future__ import annotations

import html
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None

TZ = "Asia/Seoul"


def now(tz: str = TZ) -> datetime:
    return datetime.now(ZoneInfo(tz)) if ZoneInfo else datetime.now()


def fmt_td(sec) -> str:
    if sec is None or sec != sec or sec == float("inf"):
        return "-"
    sec = int(sec)
    d, rem = divmod(sec, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    return (f"{d}일 " if d else "") + f"{h:d}:{m:02d}:{s:02d}"


def _gpu_mem() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated() / 1e9
            peak = torch.cuda.max_memory_allocated() / 1e9
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            return f"{used:.1f} GB (peak {peak:.1f}) / {total:.0f} GB"
    except Exception:
        pass
    return "-"


def _fmt_val(v):
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 1000 else f"{v:.1f}"
    return str(v)


ICON = {"pending": "⬜", "running": "⏳", "done": "✅", "resumed": "✅", "skipped": "⏭️", "failed": "❌"}


class Monitor:
    """Usage:
        mon = Monitor("02 PAPO", stages={"cache": "데이터 캐시", "train": "PAPO 학습"}, run=run)
        mon.start("train", total=2000, done=already_done)
        for ...: mon.update(1, loss=0.3)
        mon.finish()
    """

    def __init__(self, title: str, stages: dict | None = None, run=None, tz: str = TZ,
                 refresh_sec: float = 2.0, status_every_sec: float = 15.0):
        self.title, self.tz, self.run = title, tz, run
        self.labels = dict(stages or {})
        self.state = {k: "pending" for k in self.labels}
        if run is not None:  # stages finished in previous sessions
            for k in self.labels:
                if run.is_done(k):
                    self.state[k] = "resumed"
        self.refresh_sec, self.status_every_sec = refresh_sec, status_every_sec
        self.cur = None
        self.total = self.done = self.done0 = 0
        self.t0 = None
        self.stage_start = None
        self.metrics, self.events = {}, []
        self._handle, self._last_render, self._last_status = None, 0.0, 0.0
        self.status_path = Path(run.dir) / "status.json" if run is not None else None

    # ------------------------------------------------------------ control
    def start(self, key: str, total: int, done: int = 0, label: str | None = None):
        if key not in self.labels:
            self.labels[key] = label or key
        self.state[key] = "running"
        self.cur, self.total, self.done, self.done0 = key, int(total), int(done), int(done)
        self.t0, self.stage_start = time.time(), now(self.tz)
        self.metrics = {}
        if done:
            self.event(f"이전 세션에서 {done}/{total} 완료 → 이어서 진행")
        if self._handle is None:      # one live panel per Monitor, updated across stages
            self._new_display()
        self._render(force=True)

    def update(self, n: int = 1, **metrics):
        self.done += n
        self.metrics.update({k: v for k, v in metrics.items() if v is not None})
        self._render()

    def set_metrics(self, **metrics):
        self.metrics.update(metrics)
        self._render()

    def event(self, msg: str):
        self.events.append(f"{now(self.tz):%H:%M:%S}  {msg}")
        self.events = self.events[-6:]
        self._render(force=True)

    def finish(self, state: str = "done"):
        if self.cur is not None:
            self.state[self.cur] = state
            self.event(f"[{self.labels[self.cur]}] {'완료' if state == 'done' else state}")
        self._render(force=True)
        self._write_status(force=True)

    def mark(self, key: str, state: str = "done", label: str | None = None):
        if key not in self.labels:
            self.labels[key] = label or key
        self.state[key] = state

    # ------------------------------------------------------------ numbers
    def snapshot(self) -> dict:
        elapsed = time.time() - self.t0 if self.t0 else 0.0
        processed = self.done - self.done0
        rate = processed / elapsed if elapsed > 0 and processed > 0 else None
        remaining = (self.total - self.done) / rate if rate else None
        eta = now(self.tz) + timedelta(seconds=remaining) if remaining is not None else None
        keys = list(self.labels)
        return dict(
            title=self.title,
            updated_at=now(self.tz).strftime("%Y-%m-%d %H:%M:%S"),
            stages=[dict(key=k, label=self.labels[k], state=self.state.get(k, "pending")) for k in keys],
            current=self.cur, current_label=self.labels.get(self.cur),
            stage_index=(keys.index(self.cur) + 1) if self.cur in keys else None, n_stages=len(keys),
            done=self.done, total=self.total,
            percent=100.0 * self.done / self.total if self.total else 0.0,
            started_at=self.stage_start.strftime("%Y-%m-%d %H:%M:%S") if self.stage_start else None,
            elapsed=fmt_td(elapsed), remaining=fmt_td(remaining),
            eta=eta.strftime("%Y-%m-%d %H:%M:%S") if eta else "-",
            rate=f"{rate:.2f} it/s" if rate and rate >= 1 else (f"{1/rate:.1f} s/it" if rate else "-"),
            metrics={k: _fmt_val(v) for k, v in self.metrics.items()},
            gpu=_gpu_mem(), events=list(self.events),
        )

    # ------------------------------------------------------------ render
    def _new_display(self):
        try:
            from IPython.display import HTML, display
            self._handle = display(HTML(""), display_id=True)
        except Exception:
            self._handle = None

    def _render(self, force: bool = False):
        t = time.time()
        if not force and t - self._last_render < self.refresh_sec:
            return
        self._last_render = t
        snap = self.snapshot()
        if self._handle is not None:
            from IPython.display import HTML
            self._handle.update(HTML(render_html(snap)))
        else:
            print(f"[{snap['current_label']}] {snap['done']}/{snap['total']} "
                  f"({snap['percent']:.1f}%) ETA {snap['eta']} {snap['metrics']}")
        self._write_status()

    def _write_status(self, force: bool = False):
        if self.status_path is None:
            return
        t = time.time()
        if not force and t - self._last_status < self.status_every_sec:
            return
        self._last_status = t
        try:
            tmp = self.status_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.snapshot(), ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.status_path)
        except Exception:
            pass


def render_html(s: dict) -> str:
    e = html.escape
    stages = " ".join(
        f"<span style='margin-right:10px;{'font-weight:700' if st['key'] == s['current'] else ''}'>"
        f"{ICON.get(st['state'], '⬜')} {e(st['label'])}</span>" for st in s["stages"])
    pct = max(0.0, min(100.0, s["percent"]))
    bar = (f"<div style='background:#8884;border-radius:6px;height:16px;width:100%'>"
           f"<div style='background:#3b82f6;height:16px;border-radius:6px;width:{pct:.1f}%'></div></div>")
    metrics = " &nbsp;|&nbsp; ".join(f"<b>{e(k)}</b> {e(v)}" for k, v in s["metrics"].items()) or "-"
    events = "<br>".join(e(x) for x in s["events"]) or "-"
    stage_no = f"{s['stage_index']}/{s['n_stages']} · " if s.get("stage_index") else ""
    row = lambda k, v: f"<tr><td style='padding:2px 12px 2px 0;opacity:.7;white-space:nowrap'>{k}</td><td>{v}</td></tr>"
    return f"""
<div style="font-family:ui-monospace,Menlo,monospace;font-size:13px;line-height:1.5;
            border:1px solid #8886;border-radius:10px;padding:12px 14px;max-width:900px">
  <div style="font-size:15px;font-weight:700;margin-bottom:6px">📊 {e(s['title'])}</div>
  <div style="margin-bottom:8px">{stages}</div>
  <div style="margin-bottom:4px">현재 단계: <b>{stage_no}{e(str(s['current_label']))}</b></div>
  {bar}
  <div style="margin:4px 0 8px 0"><b>{pct:.1f}%</b> ({s['done']:,} / {s['total']:,})</div>
  <table style="border-collapse:collapse">
    {row('시작 시각', e(str(s['started_at'])) + ' (KST)')}
    {row('경과 시간', s['elapsed'])}
    {row('남은 시간', s['remaining'])}
    {row('종료 예정', '<b>' + e(s['eta']) + '</b> (KST)')}
    {row('처리 속도', s['rate'])}
    {row('최근 지표', metrics)}
    {row('GPU 메모리', e(s['gpu']))}
    {row('최근 이벤트', events)}
  </table>
  <div style="opacity:.5;margin-top:6px">updated {e(s['updated_at'])}</div>
</div>"""


def show_status(run_or_path):
    """Display the last saved status (e.g. after a disconnect)."""
    p = Path(getattr(run_or_path, "dir", run_or_path))
    p = p / "status.json" if p.is_dir() else p
    if not p.exists():
        print("저장된 상태가 없습니다:", p)
        return None
    s = json.loads(p.read_text(encoding="utf-8"))
    try:
        from IPython.display import HTML, display
        display(HTML(render_html(s)))
    except Exception:
        print(json.dumps(s, ensure_ascii=False, indent=1))
    return s
