"""Hugging Face repo downloader with a simple Windows GUI.

Paste a Hugging Face model/dataset/space URL (or "owner/name"), pick a folder, and
download the repo files. Requires: pip install huggingface_hub
"""
import os
import sys

# pythonw has no console: sys.stdout/stderr are None, which breaks progress bars.
for _name in ("stdout", "stderr"):
    if getattr(sys, _name) is None:
        setattr(sys, _name, open(os.devnull, "w", encoding="utf-8"))
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import re
import threading
import queue
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

try:
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.utils import HfHubHTTPError
except ImportError:
    tk.Tk().withdraw()
    messagebox.showerror("Missing package", "Install it first:\n\npip install huggingface_hub")
    raise SystemExit(1)


def parse_url(text):
    """Return (repo_id, repo_type, revision) from a URL or 'owner/name'."""
    t = text.strip().rstrip("/")
    if not t:
        raise ValueError("Paste a Hugging Face URL first.")
    t = re.sub(r"^https?://(www\.)?(huggingface\.co|hf\.co)/", "", t)
    repo_type = "model"
    parts = t.split("/")
    if parts[0] in ("datasets", "spaces"):
        repo_type = "dataset" if parts[0] == "datasets" else "space"
        parts = parts[1:]
    if len(parts) < 2 and repo_type == "model" and len(parts) == 1:
        repo_id = parts[0]  # legacy single-name models like "gpt2"
        return repo_id, repo_type, None
    if len(parts) < 2:
        raise ValueError(f"Couldn't read a repo from: {text}")
    repo_id = f"{parts[0]}/{parts[1]}"
    revision = None
    if len(parts) >= 4 and parts[2] in ("tree", "blob", "resolve"):
        revision = parts[3]
    return repo_id, repo_type, revision


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hugging Face Downloader")
        self.geometry("760x560")
        self.minsize(640, 460)
        self.api = HfApi()
        self.files = []  # list of (path, size)
        self.msgs = queue.Queue()
        self.cancel = threading.Event()
        self.worker = None
        self._build()
        self.after(100, self._poll)

    # ---------- UI ----------
    def _build(self):
        pad = {"padx": 8, "pady": 4}
        top = ttk.Frame(self)
        top.pack(fill="x", **pad)
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="Model URL:").grid(row=0, column=0, sticky="w")
        self.url = tk.StringVar()
        e = ttk.Entry(top, textvariable=self.url)
        e.grid(row=0, column=1, sticky="ew", padx=4)
        e.bind("<Return>", lambda _e: self.fetch())
        ttk.Button(top, text="Paste", command=self.paste).grid(row=0, column=2)
        ttk.Button(top, text="Fetch file list", command=self.fetch).grid(row=0, column=3, padx=4)

        ttk.Label(top, text="Save to:").grid(row=1, column=0, sticky="w", pady=4)
        self.dest = tk.StringVar(value=os.path.join(os.path.expanduser("~"), "Downloads"))
        ttk.Entry(top, textvariable=self.dest).grid(row=1, column=1, sticky="ew", padx=4)
        ttk.Button(top, text="Browse...", command=self.browse).grid(row=1, column=2)
        self.subfolder = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Make repo subfolder", variable=self.subfolder).grid(
            row=1, column=3, padx=4)

        ttk.Label(top, text="HF token (optional, for gated/private):").grid(
            row=2, column=0, columnspan=2, sticky="w")
        self.token = tk.StringVar(value=os.environ.get("HF_TOKEN", ""))
        ttk.Entry(top, textvariable=self.token, show="*").grid(row=2, column=1, sticky="ew", padx=4)

        mid = ttk.Frame(self)
        mid.pack(fill="both", expand=True, **pad)
        bar = ttk.Frame(mid)
        bar.pack(fill="x")
        ttk.Label(bar, text="Files (all selected by default; Ctrl/Shift-click to choose):").pack(side="left")
        ttk.Button(bar, text="Select none", command=lambda: self.tree.selection_set(())).pack(side="right")
        ttk.Button(bar, text="Select all", command=self.select_all).pack(side="right", padx=4)

        cols = ("size",)
        self.tree = ttk.Treeview(mid, columns=cols, selectmode="extended")
        self.tree.heading("#0", text="File")
        self.tree.heading("size", text="Size")
        self.tree.column("#0", stretch=True)
        self.tree.column("size", width=100, anchor="e", stretch=False)
        sb = ttk.Scrollbar(mid, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._update_summary())

        bot = ttk.Frame(self)
        bot.pack(fill="x", **pad)
        self.summary = tk.StringVar(value="Paste a URL and press Fetch.")
        ttk.Label(bot, textvariable=self.summary).pack(anchor="w")
        self.file_prog = ttk.Progressbar(bot, mode="indeterminate")
        self.file_prog.pack(fill="x", pady=2)
        self.prog = ttk.Progressbar(bot, mode="determinate")
        self.prog.pack(fill="x", pady=2)
        self.status = tk.StringVar(value="")
        ttk.Label(bot, textvariable=self.status).pack(anchor="w")
        btns = ttk.Frame(bot)
        btns.pack(fill="x", pady=4)
        self.dl_btn = ttk.Button(btns, text="Download", command=self.download, state="disabled")
        self.dl_btn.pack(side="right")
        self.cancel_btn = ttk.Button(btns, text="Cancel", command=self.cancel.set, state="disabled")
        self.cancel_btn.pack(side="right", padx=4)
        self.open_btn = ttk.Button(btns, text="Open folder", command=self.open_folder)
        self.open_btn.pack(side="left")

    # ---------- actions ----------
    def paste(self):
        try:
            self.url.set(self.clipboard_get().strip())
        except tk.TclError:
            pass

    def browse(self):
        d = filedialog.askdirectory(initialdir=self.dest.get() or None, title="Choose download folder")
        if d:
            self.dest.set(os.path.normpath(d))

    def select_all(self):
        self.tree.selection_set(self.tree.get_children())

    def _tok(self):
        return self.token.get().strip() or None

    def _target_dir(self):
        base = self.dest.get().strip()
        if self.subfolder.get():
            base = os.path.join(base, self.repo_id.replace("/", "__"))
        return base

    def open_folder(self):
        d = self.dest.get().strip()
        if getattr(self, "repo_id", None) and self.subfolder.get():
            cand = self._target_dir()
            if os.path.isdir(cand):
                d = cand
        if os.path.isdir(d):
            os.startfile(d)  # Windows

    def fetch(self):
        try:
            self.repo_id, self.repo_type, self.revision = parse_url(self.url.get())
        except ValueError as e:
            messagebox.showerror("Bad URL", str(e))
            return
        self.tree.delete(*self.tree.get_children())
        self.dl_btn.config(state="disabled")
        self.summary.set(f"Fetching file list for {self.repo_id}...")
        self.file_prog.start(10)
        threading.Thread(target=self._fetch_worker, daemon=True).start()

    def _fetch_worker(self):
        try:
            info = self.api.repo_info(self.repo_id, repo_type=self.repo_type,
                                      revision=self.revision, files_metadata=True,
                                      token=self._tok())
            files = [(s.rfilename, s.size or 0) for s in (info.siblings or [])]
            self.msgs.put(("files", files))
        except Exception as e:  # noqa: BLE001
            self.msgs.put(("error", _explain(e)))

    def _update_summary(self):
        sel = set(self.tree.selection())
        total = sum(sz for p, sz in self.files if p in sel)
        self.summary.set(f"{self.repo_id} ({self.repo_type}) - {len(sel)} of "
                         f"{len(self.files)} files selected, {human(total)}")
        self.dl_btn.config(state="normal" if sel and not self.worker else "disabled")

    def download(self):
        sel = [p for p, _ in self.files if p in set(self.tree.selection())]
        if not sel:
            return
        dest = self._target_dir()
        try:
            os.makedirs(dest, exist_ok=True)
        except OSError as e:
            messagebox.showerror("Folder error", str(e))
            return
        sizes = dict(self.files)
        self.cancel.clear()
        self.dl_btn.config(state="disabled")
        self.cancel_btn.config(state="normal")
        self.prog.config(maximum=max(1, sum(sizes[p] for p in sel)), value=0)
        self.worker = threading.Thread(target=self._dl_worker, args=(sel, sizes, dest), daemon=True)
        self.worker.start()

    def _dl_worker(self, sel, sizes, dest):
        done_bytes, failed = 0, []
        for i, path in enumerate(sel, 1):
            if self.cancel.is_set():
                self.msgs.put(("done", ("cancelled", dest, failed)))
                return
            self.msgs.put(("status", f"[{i}/{len(sel)}] {path} ({human(sizes[path])})"))
            try:
                hf_hub_download(self.repo_id, path, repo_type=self.repo_type,
                                revision=self.revision, local_dir=dest, token=self._tok())
            except Exception as e:  # noqa: BLE001
                failed.append(f"{path}: {_explain(e)}")
            done_bytes += sizes[path]
            self.msgs.put(("progress", done_bytes))
        self.msgs.put(("done", ("finished", dest, failed)))

    def _poll(self):
        try:
            while True:
                kind, data = self.msgs.get_nowait()
                if kind == "files":
                    self.file_prog.stop()
                    self.files = sorted(data)
                    for p, sz in self.files:
                        self.tree.insert("", "end", iid=p, text=p, values=(human(sz),))
                    self.select_all()
                    self._update_summary()
                elif kind == "error":
                    self.file_prog.stop()
                    self.summary.set("Couldn't fetch the repo.")
                    messagebox.showerror("Error", data)
                elif kind == "status":
                    self.status.set(data)
                    self.file_prog.start(10)
                elif kind == "progress":
                    self.prog.config(value=data)
                elif kind == "done":
                    state, dest, failed = data
                    self.file_prog.stop()
                    self.worker = None
                    self.cancel_btn.config(state="disabled")
                    self._update_summary()
                    if state == "cancelled":
                        self.status.set("Cancelled. Already-downloaded files were kept.")
                    elif failed:
                        self.status.set(f"Finished with {len(failed)} error(s).")
                        messagebox.showwarning("Some files failed", "\n".join(failed[:15]))
                    else:
                        self.status.set(f"All done. Saved to {dest}")
        except queue.Empty:
            pass
        self.after(100, self._poll)


def _explain(e):
    msg = str(e)
    if isinstance(e, HfHubHTTPError) or "401" in msg or "403" in msg:
        if "401" in msg or "403" in msg or "gated" in msg.lower():
            return ("Access denied. This repo is gated or private: accept its terms on the "
                    "Hugging Face page and paste an access token.\n\n" + msg[:300])
        if "404" in msg:
            return "Repo not found. Check the URL.\n\n" + msg[:300]
    return msg[:500]


if __name__ == "__main__":
    App().mainloop()
