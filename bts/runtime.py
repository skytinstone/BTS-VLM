"""Experiment run: resumable state on Google Drive + paper artifacts + Git auto-sync.

Layout (on Drive, survives Colab disconnects):
    <root>/<run_name>/
        state.json      # which stages are finished
        status.json     # last monitor snapshot
        manifest.json   # figures/tables registered for the paper
        figures/  tables/  metrics/  logs/     -> published to Git (results/<run_name>/)
        ckpt/  cache/                          -> Drive only (large)
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from .monitor import now

DRIVE_ROOT = "/content/drive/MyDrive/BTS-VLM/runs"
REPO_DIR = "/content/BTS-VLM"
PUBLISH = ("figures", "tables", "metrics", "logs")
PRIVATE = ("ckpt", "cache")


def _dump(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    tmp.replace(path)


class JsonlLog:
    """Append-only JSONL log keyed by `key`. Survives crashes (a half-written last line is ignored)."""

    def __init__(self, path: str | Path | None, key: str = "id"):
        self.path = Path(path) if path else None
        self.key = key
        self._mem: list[dict] = []

    def records(self, dedupe: bool = True) -> list[dict]:
        if self.path is None:
            recs = list(self._mem)
        elif not self.path.exists():
            recs = []
        else:
            recs = []
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    recs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if dedupe:
            by_key = {}
            for r in recs:
                by_key[r.get(self.key)] = r
            recs = list(by_key.values())
        return recs

    def done_keys(self) -> set:
        return {r.get(self.key) for r in self.records()}

    def append(self, rec: dict):
        if self.path is None:
            self._mem.append(rec)
            return
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
            f.flush()


class Run:
    def __init__(self, name: str, root: str = DRIVE_ROOT, repo_dir: str | None = REPO_DIR):
        self.name = name
        self.dir = Path(root) / name
        for sub in PUBLISH + PRIVATE:
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.repo_dir = Path(repo_dir) if repo_dir else None
        self._last_sync = time.time()

    def __repr__(self):
        done = [k for k, v in self.state().items() if v.get("status") == "done"]
        return f"Run('{self.name}', dir={self.dir}, done={done})"

    # ------------------------------------------------------------ stage state
    def state(self) -> dict:
        p = self.dir / "state.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def is_done(self, stage: str) -> bool:
        return self.state().get(stage, {}).get("status") == "done"

    def complete(self, stage: str, monitor=None, sync: bool = True, **info):
        """Mark a stage finished, update the monitor, and push results to Git."""
        s = self.state()
        old = s.get(stage, {})
        new = {**old, **info, "status": "done"}
        new.setdefault("finished_at", now().strftime("%Y-%m-%d %H:%M:%S"))
        if new != old:  # re-running a finished stage does not create a new commit
            s[stage] = new
            _dump(s, self.dir / "state.json")
        if monitor is not None:
            monitor.mark(stage, "done")
        if sync:
            self.sync(f"[{self.name}] stage '{stage}' done")

    # ------------------------------------------------------------ paths
    def path(self, *parts) -> Path:
        return self.dir.joinpath(*parts)

    def log(self, name: str, key: str = "id") -> JsonlLog:
        return JsonlLog(self.dir / "logs" / f"{name}.jsonl", key=key)

    # ------------------------------------------------------------ paper artifacts
    def _register(self, kind: str, name: str, files: list[str], caption: str, stage: str, paper: str):
        p = self.dir / "manifest.json"
        m = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"figures": {}, "tables": {}}
        m.setdefault(kind, {})[name] = dict(files=files, caption=caption, stage=stage, paper=paper,
                                            saved_at=now().strftime("%Y-%m-%d %H:%M:%S"))
        _dump(m, p)

    def save_fig(self, fig, name: str, caption: str = "", stage: str = "", paper: str = "",
                 dpi: int = 300):
        """Save PNG (300 dpi) + PDF (vector, for LaTeX)."""
        out = []
        for ext in ("png", "pdf"):
            f = self.dir / "figures" / f"{name}.{ext}"
            fig.savefig(f, dpi=dpi, bbox_inches="tight")
            out.append(f"figures/{f.name}")
        self._register("figures", name, out, caption, stage, paper)
        print(f"🖼  saved {name}.png/.pdf  →  {paper or 'paper slot: TBD'}")
        return out

    def save_table(self, df, name: str, caption: str = "", stage: str = "", paper: str = "",
                   float_format: str = "%.4f", index: bool = True):
        """Save CSV + LaTeX (+ Markdown if `tabulate` is installed)."""
        out = []
        f = self.dir / "tables" / f"{name}.csv"
        df.to_csv(f, index=index)
        out.append(f"tables/{f.name}")
        try:  # tabular only (no float/caption): \input by paper/latex/main.tex via \restab{name}
            tex = df.to_latex(index=index, float_format=float_format.__mod__, escape=True)
            (self.dir / "tables" / f"{name}.tex").write_text(tex, encoding="utf-8")
            out.append(f"tables/{name}.tex")
        except Exception as ex:
            print("  (latex skipped:", ex, ")")
        try:
            (self.dir / "tables" / f"{name}.md").write_text(
                df.to_markdown(index=index, floatfmt=".4f"), encoding="utf-8")
            out.append(f"tables/{name}.md")
        except Exception:
            pass
        self._register("tables", name, out, caption, stage, paper)
        print(f"📋 saved {name} (csv/tex/md)  →  {paper or 'paper slot: TBD'}")
        return out

    def save_json(self, obj, name: str):
        _dump(obj, self.dir / "metrics" / f"{name}.json")

    # ------------------------------------------------------------ git sync
    def _git(self, *args, check=False):
        return subprocess.run(["git", "-C", str(self.repo_dir), *args],
                              capture_output=True, text=True, check=check)

    def sync(self, message: str | None = None) -> bool:
        """Copy publishable artifacts into <repo>/results/<run>/ and push to GitHub."""
        if self.repo_dir is None or not (self.repo_dir / ".git").exists():
            print("⚠️  git repo not found; skip sync")
            return False
        dst = self.repo_dir / "results" / self.name
        for sub in PUBLISH:
            shutil.copytree(self.dir / sub, dst / sub, dirs_exist_ok=True)
        for f in ("state.json", "manifest.json", "status.json"):  # status: check progress on GitHub
            if (self.dir / f).exists():
                shutil.copy2(self.dir / f, dst / f)
        self._git("add", f"results/{self.name}")
        if self._git("diff", "--cached", "--quiet").returncode == 0:
            self._last_sync = time.time()
            return True  # nothing new
        msg = message or f"[{self.name}] auto-sync {now():%Y-%m-%d %H:%M}"
        self._git("commit", "-m", msg)
        for attempt in range(3):
            if self._git("push", "-q", "origin", "HEAD").returncode == 0:
                self._last_sync = time.time()
                print(f"☁️  pushed to GitHub: {msg}")
                return True
            # someone else pushed meanwhile: replay our commit on top (our files win)
            self._git("pull", "--rebase", "-X", "theirs", "-q", "origin", "main")
        print("⚠️  git push failed (token에 Contents: Read and write 권한이 있는지 확인하세요). "
              "결과는 Drive에 안전하게 남아 있습니다.")
        return False

    def maybe_sync(self, every_min: float = 30, message: str | None = None):
        if time.time() - self._last_sync >= every_min * 60:
            self.sync(message or f"[{self.name}] partial results {now():%H:%M}")


def resumable_map(items, keys, fn, log: JsonlLog, monitor=None, stage: str = "loop",
                  label: str | None = None, run: Run | None = None, sync_every_min: float = 30,
                  metric_fn=None, batch_fn=None, batch_size: int = 1):
    """Apply fn to items[i] for every key not yet in `log`, appending results as we go.

    items:     indexable (list or HF Dataset), loaded lazily by index
    keys:      list of unique ids aligned with items
    fn:        item -> dict (the record to log)
    batch_fn:  (list[item], list[key]) -> list[dict]; used instead of fn, batch_size items at a time
    metric_fn: list[records] -> dict shown live in the monitor (e.g. running accuracy)
    Records are logged per example, so a resume never repeats finished examples.
    """
    keys = [str(k) for k in keys]
    done = log.done_keys()
    n_done = sum(k in done for k in keys)
    key_set = set(keys)
    records = [r for r in log.records() if r.get(log.key) in key_set]
    todo = [i for i, k in enumerate(keys) if k not in done]
    bs = max(1, batch_size if batch_fn is not None else 1)
    if monitor is not None:
        monitor.start(stage, total=len(keys), done=n_done, label=label)
    try:
        for start in range(0, len(todo), bs):
            idx = todo[start:start + bs]
            t0 = time.time()
            if batch_fn is not None:
                recs = batch_fn([items[i] for i in idx], [keys[i] for i in idx])
            else:
                recs = [fn(items[idx[0]])]
            per_item = (time.time() - t0) / len(idx)
            for i, rec in zip(idx, recs):
                rec[log.key] = keys[i]
                rec.setdefault("latency_s", round(per_item, 4))
                log.append(rec)
                records.append(rec)
            if monitor is not None:
                monitor.update(len(idx), **(metric_fn(records) if metric_fn else {}))
            if run is not None:
                run.maybe_sync(sync_every_min, f"[{run.name}] {stage}: {len(records)}/{len(keys)}")
    finally:
        if monitor is not None:
            monitor.finish("done" if len(records) >= len(keys) else "failed")
        if run is not None and len(records) < len(keys):
            run.sync(f"[{run.name}] {stage}: interrupted at {len(records)}/{len(keys)}")
    return records
