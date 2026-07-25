import os
import json
import csv
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import sys
import argparse
import numpy as np

# ----------------------------
# Matplotlib-like scaling helper
# ----------------------------
def mpl_magic(img, vmin=None, vmax=None, crop=True):
    """
    Render image using Matplotlib with Plotly-like scaling and return normalized [0,1] array.
    Works with 2D or 3D arrays.
    """
    img = np.asarray(img).astype(float)

    if vmin is None:
        vmin = img.min()
    if vmax is None:
        vmax = img.max()

    img_norm = np.clip((img - vmin) / (vmax - vmin + 1e-12), 0, 1)
    return img_norm


# ----------------------------
# Path helper (PyInstaller-safe)
# ----------------------------
def app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

BASE_DIR = app_dir()

# ----------------------------
# CONFIG
# ----------------------------
IMAGES_FOLDER = os.path.join(BASE_DIR, "knn_cutouts")  # contains ID.png

NEIGHBORS_JSON = (
    os.path.join(BASE_DIR, "neighbors_A.json"),
    os.path.join(BASE_DIR, "neighbors_B_C.json"),
)

SELECTED_CSV = os.path.join(BASE_DIR, "selected_neighbors.csv")
REVIEWED_CSV = os.path.join(BASE_DIR, "reviewed_queries.csv")

QUERIES_CSV  = os.path.join(BASE_DIR, "data", "expert_grades.csv")   # optional ordering
METADATA_CSV = os.path.join(BASE_DIR, "data", "expert_grades.csv")   # metadata
METADATA_ID_COL = "ID"

DEFAULT_COLS = 10
DEFAULT_ROWS = 5

TILE_SIZE = 120
QUERY_SIZE = 180

# Click-grades
GRADE_ORDER = {1: "A", 2: "B", 3: "C"}
GRADE_COLORS = {
    "A": "#2ecc71",  # green
    "B": "#f39c12",  # orange
    "C": "#e74c3c",  # red
}
NO_GRADE_BG = None  # use default bg


# ----------------------------
# Persistence
# ----------------------------
def load_selected():
    """
    Returns dict[query_id] -> dict[neighbor_id] -> grade ("A"/"B"/"C")
    Backward compatible with old files that only had neighbor_id (treated as "A").
    """
    selected = {}
    if os.path.exists(SELECTED_CSV):
        with open(SELECTED_CSV, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                q = (r.get("query_id") or "").strip()
                n = (r.get("neighbor_id") or "").strip()
                g = (r.get("grade") or "").strip().upper()
                if not q or not n:
                    continue
                if g not in ("A", "B", "C"):
                    # backward compat: old file had no grade -> treat as A
                    g = "A"
                selected.setdefault(q, {})[n] = g
    return selected

def save_selected(selected):
    ts = datetime.utcnow().isoformat()
    with open(SELECTED_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "neighbor_id", "grade", "timestamp_utc"])
        for q, neigh_map in selected.items():
            for n in sorted(neigh_map.keys()):
                w.writerow([q, n, neigh_map[n], ts])

def load_reviewed():
    reviewed = set()
    if os.path.exists(REVIEWED_CSV):
        with open(REVIEWED_CSV, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                q = (r.get("query_id") or "").strip()
                if q:
                    reviewed.add(q)
    return reviewed

def save_reviewed(reviewed):
    ts = datetime.utcnow().isoformat()
    with open(REVIEWED_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "timestamp_utc"])
        for q in sorted(reviewed):
            w.writerow([q, ts])


# ----------------------------
# CSV loaders
# ----------------------------
def load_queries_to_plot(csv_path, neighbors_dict, col_candidates=("ID",)):
    if not os.path.exists(csv_path):
        return None

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return None

        norm_fieldnames = [("" if fn is None else str(fn).strip()) for fn in reader.fieldnames]
        reader.fieldnames = norm_fieldnames

        col = None
        for c in col_candidates:
            c = str(c).strip()
            if c in norm_fieldnames:
                col = c
                break
        if col is None:
            return None

        neighbors_keys = set(str(k).strip() for k in neighbors_dict.keys())
        queries, seen = [], set()

        for row in reader:
            q = (row.get(col) or "").strip()
            if not q:
                continue
            q = q.replace(";", " ")
            if q in neighbors_keys and q not in seen:
                queries.append(q)
                seen.add(q)

    return queries

def load_metadata(csv_path, id_col="ID"):
    meta = {}
    if not os.path.exists(csv_path):
        return meta

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return meta

        reader.fieldnames = [fn.strip() for fn in reader.fieldnames]

        for row in reader:
            r = {k.strip(): (v.strip() if isinstance(v, str) else v)
                 for k, v in row.items()}
            oid = r.get(id_col, "")
            if not oid:
                continue

            meta[str(oid)] = {
                "final_grade": r.get("final_grade", ""),
                "origin": r.get("origin", ""),
                "final_score": r.get("final_score", ""),
            }
    return meta

def meta_str(meta_dict, oid):
    m = meta_dict.get(oid)
    if not m:
        return "final_grade=? | origin=?"
    fs = m.get("final_grade") or "?"
    org = m.get("origin") or "?"
    return f"final_grade={fs} | origin={org}"


# ----------------------------
# Neighbors JSON loader (merge)
# ----------------------------
def load_neighbors_json(*json_paths):
    neighbors = {}
    for path in json_paths:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for k, v in data.items():
            k = str(k).strip()
            v = [str(x).strip() for x in v]
            if k in neighbors:
                neighbors[k] = list(dict.fromkeys(neighbors[k] + v))
            else:
                neighbors[k] = v
    return neighbors


# ----------------------------
# Image cache + scaling
# ----------------------------
class ImageCache:
    """
    Caches PhotoImage objects.
    Cache key includes (id, size, auto, vmin, vmax) so moving sliders refreshes images.
    """
    def __init__(self, folder):
        self.folder = folder
        self.cache = {}

    def _path_for_id(self, id_):
        return os.path.join(self.folder, f"{id_}.png")

    def _load_pil_rgb(self, id_, size):
        path = self._path_for_id(id_)
        if not os.path.exists(path):
            return Image.new("RGB", (size, size), (40, 40, 40))
        img = Image.open(path).convert("RGB")
        return img.resize((size, size), Image.BILINEAR)

    def get_photo(self, id_, size, auto_scale=True, vmin=0, vmax=255):
        if auto_scale:
            key = (id_, size, True)  # auto ignores vmin/vmax
        else:
            key = (id_, size, False, int(vmin), int(vmax))

        if key in self.cache:
            return self.cache[key]

        pil_img = self._load_pil_rgb(id_, size)

        if auto_scale:
            arr = np.asarray(pil_img).astype(float)
            norm = mpl_magic(arr, vmin=-10, vmax=160)
        else:
            arr = np.asarray(pil_img).astype(float)
            norm = mpl_magic(arr, vmin=float(vmin), vmax=float(vmax))


        out = (norm * 255.0).clip(0, 255).astype(np.uint8)
        out_pil = Image.fromarray(out, mode="RGB")

        photo = ImageTk.PhotoImage(out_pil)
        self.cache[key] = photo
        return photo

    def clear(self):
        self.cache.clear()


# ----------------------------
# Main Tkinter app
# ----------------------------
class KNNClickLabelerApp:
    def __init__(self, root, cols=DEFAULT_COLS, rows=DEFAULT_ROWS):
        self.root = root
        root.title("KNN Click Labeler — click to assign grades (A/B/C)")

        # Validate files/folders
        missing_json = [p for p in NEIGHBORS_JSON if not os.path.exists(p)]
        if len(missing_json) == len(NEIGHBORS_JSON):
            messagebox.showerror("Missing neighbors.json", "No neighbors JSON found.")
            root.destroy()
            return

        if not os.path.isdir(IMAGES_FOLDER):
            messagebox.showerror("Missing cutouts folder", f"Could not find: {IMAGES_FOLDER}")
            root.destroy()
            return

        self._q_img_label = None
        self._tile_labels = {}   # nid -> tk.Label


        self.neighbors = load_neighbors_json(*NEIGHBORS_JSON)
        self.meta = load_metadata(METADATA_CSV, id_col=METADATA_ID_COL)

        override = load_queries_to_plot(QUERIES_CSV, self.neighbors)
        self.queries = override if override else list(self.neighbors.keys())

        self.cache = ImageCache(IMAGES_FOLDER)
        self.selected = load_selected()          # dict[q][nid] = grade
        self.reviewed = load_reviewed()

        # UI state
        self.index = 0
        self.page_by_query = {}

        # layout state (user adjustable)
        self.cols_var = tk.IntVar(value=max(1, int(cols)))
        self.rows_var = tk.IntVar(value=max(1, int(rows)))

        # hide reviewed toggle
        self.hide_reviewed_var = tk.BooleanVar(value=True)

        # scaling controls
        self.auto_scale_var = tk.BooleanVar(value=True)
        self.vmin_var = tk.IntVar(value=-10)
        self.vmax_var = tk.IntVar(value=160)
        self._scale_debounce = None

        self._vmin_scale = None
        self._vmax_scale = None



        # --- Top bar ---
        top = ttk.Frame(root)
        top.pack(fill="x", padx=10, pady=8)

        self.status_var = tk.StringVar()
        ttk.Label(top, textvariable=self.status_var).pack(side="left")

        # Layout controls
        layout_box = ttk.Frame(top)
        layout_box.pack(side="left", padx=12)

        ttk.Label(layout_box, text="Cols").pack(side="left")
        self.cols_spin = ttk.Spinbox(
            layout_box, from_=1, to=50, width=4, textvariable=self.cols_var,
            command=self.on_layout_change
        )
        self.cols_spin.pack(side="left", padx=(4, 10))

        ttk.Label(layout_box, text="Rows").pack(side="left")
        self.rows_spin = ttk.Spinbox(
            layout_box, from_=1, to=50, width=4, textvariable=self.rows_var,
            command=self.on_layout_change
        )
        self.rows_spin.pack(side="left", padx=(4, 10))

        ttk.Checkbutton(
            top, text="Hide reviewed", variable=self.hide_reviewed_var,
            command=self.render_current_query
        ).pack(side="left", padx=6)

        ttk.Button(top, text="Save", command=self.save_all).pack(side="right", padx=5)
        ttk.Button(top, text="Quit", command=self.on_quit).pack(side="right", padx=5)

        # Keyboard shortcuts
        root.bind("<Control-s>", lambda e: self.save_all())
        root.bind("<Control-q>", lambda e: self.on_quit())
        root.bind("<Left>", lambda e: self.prev_query())
        root.bind("<Right>", lambda e: self.next_query())

        # Main content
        self.main = ttk.Frame(root)
        self.main.pack(fill="both", expand=True, padx=10, pady=8)

        # Start at first unreviewed if hiding reviewed
        if self.hide_reviewed_var.get():
            self.index = self.first_unfinished_index()
        self.render_current_query()

    @property
    def COLS(self):
        return max(1, int(self.cols_var.get()))

    @property
    def ROWS(self):
        return max(1, int(self.rows_var.get()))

    @property
    def PAGE_SIZE(self):
        return self.COLS * self.ROWS

    def on_layout_change(self):
        q = self.queries[self.index] if self.queries else None
        if q is not None:
            self.page_by_query[q] = 0
        self.render_current_query()

    def first_unfinished_index(self):
        for i, q in enumerate(self.queries):
            if q not in self.reviewed:
                return i
        return 0

    def _remaining_count(self):
        return sum(1 for q in self.queries if q not in self.reviewed)

    def _update_status(self):
        total_graded = sum(len(v) for v in self.selected.values())
        self.status_var.set(
            f"Query {self.index+1}/{len(self.queries)} | "
            f"Remaining: {self._remaining_count()} | "
            f"Graded: {total_graded} | "
            f"Grid: {self.COLS}x{self.ROWS} (page={self.PAGE_SIZE})"
        )

    def _debounced_rerender(self, fn, ms=120):
        if self._scale_debounce is not None:
            try:
                self.root.after_cancel(self._scale_debounce)
            except Exception:
                pass
        self._scale_debounce = self.root.after(ms, fn)

    def refresh_visible_images(self):
        if not self.queries:
            return
        q = self.queries[self.index]

        # refresh query image
        if self._q_img_label is not None:
            q_photo = self.cache.get_photo(
                q, QUERY_SIZE,
                auto_scale=self.auto_scale_var.get(),
                vmin=self.vmin_var.get(),
                vmax=self.vmax_var.get(),
            )
            self._q_img_label.configure(image=q_photo)
            self._q_img_label.image = q_photo

        # refresh currently visible tiles
        for nid, lbl in list(self._tile_labels.items()):
            try:
                photo = self.cache.get_photo(
                    nid, TILE_SIZE,
                    auto_scale=self.auto_scale_var.get(),
                    vmin=self.vmin_var.get(),
                    vmax=self.vmax_var.get(),
                )
                lbl.configure(image=photo)
                lbl.image = photo
            except tk.TclError:
                # label was destroyed (query/page change)
                self._tile_labels.pop(nid, None)

    def on_auto_toggle(self):
        # enable/disable sliders immediately (no full rebuild)
        if self._vmin_scale is not None and self._vmax_scale is not None:
            if self.auto_scale_var.get():
                self._vmin_scale.state(["disabled"])
                self._vmax_scale.state(["disabled"])
            else:
                self._vmin_scale.state(["!disabled"])
                self._vmax_scale.state(["!disabled"])

        self._debounced_rerender(self.refresh_visible_images, 50)



    def render_current_query(self):

        for child in self.main.winfo_children():
            child.destroy()

        if not self.queries:
            ttk.Label(self.main, text="No queries found.", font=("Arial", 16, "bold")).pack(pady=20)
            return

        hide_reviewed = self.hide_reviewed_var.get()

        # If hiding reviewed, ensure current isn't reviewed
        if hide_reviewed and self.queries[self.index] in self.reviewed:
            self.index = self.first_unfinished_index()

        # All reviewed
        if hide_reviewed and self._remaining_count() == 0:
            ttk.Label(self.main, text="All queries are reviewed ✅", font=("Arial", 16, "bold")).pack(pady=20)
            self._update_status()
            return

        q = self.queries[self.index]
        neighs = self.neighbors.get(q, [])

        self.selected.setdefault(q, {})
        self.page_by_query.setdefault(q, 0)

        # Header
        header = ttk.Frame(self.main)
        header.pack(fill="x", pady=(0, 6))

        ttk.Label(
            header,
            text=f"QUERY: {q}   ({meta_str(self.meta, q)})   (neighbors: {len(neighs)})",
            font=("Arial", 16, "bold")
        ).pack(side="left")

        ttk.Button(header, text="← Prev query", command=self.prev_query).pack(side="right", padx=5)
        ttk.Button(header, text="Next query →", command=self.next_query).pack(side="right", padx=5)
        ttk.Button(header, text="Done", command=lambda qq=q: self.mark_done(qq)).pack(side="right", padx=5)

        # Body
        body = ttk.Frame(self.main)
        body.pack(fill="both", expand=True)

        # Left column: query image
        q_frame = ttk.Frame(body)
        q_frame.grid(row=0, column=0, padx=(0, 12), sticky="n")

        # Scaling controls (above query image)
        scale_box = ttk.LabelFrame(q_frame, text="Scaling (vmin/vmax)")
        auto_vals_var = tk.StringVar(value="Auto: vmin=?  vmax=?")
        vmin_val_var  = tk.StringVar(value=f"{self.vmin_var.get()}")
        vmax_val_var  = tk.StringVar(value=f"{self.vmax_var.get()}")


        scale_box.pack(fill="x", pady=(0, 8))

        ttk.Checkbutton(
            scale_box, text="Auto (-10..160)", variable=self.auto_scale_var,
            command=self.on_auto_toggle
        ).grid(row=0, column=0, columnspan=3, sticky="w", padx=6, pady=(4, 2))


        ttk.Label(scale_box, textvariable=auto_vals_var).grid(
            row=3, column=0, columnspan=3, sticky="w", padx=6, pady=(2, 6)
        )



        ttk.Label(scale_box, text="vmin").grid(row=1, column=0, sticky="w", padx=6)
        ttk.Label(scale_box, textvariable=vmin_val_var, width=5).grid(row=1, column=2, sticky="e", padx=(0, 6))

        def on_vmin_move(v):
            self.vmin_var.set(int(float(v)))
            vmin_val_var.set(str(self.vmin_var.get()))
            if self.vmin_var.get() > self.vmax_var.get():
                self.vmax_var.set(self.vmin_var.get())
                vmax_scale.set(self.vmax_var.get())
                vmax_val_var.set(str(self.vmax_var.get()))
            self._debounced_rerender(self.refresh_visible_images, 50)

        def on_vmax_move(v):
            self.vmax_var.set(int(float(v)))
            vmax_val_var.set(str(self.vmax_var.get()))
            if self.vmax_var.get() < self.vmin_var.get():
                self.vmin_var.set(self.vmax_var.get())
                vmin_scale.set(self.vmin_var.get())
                vmin_val_var.set(str(self.vmin_var.get()))
            self._debounced_rerender(self.refresh_visible_images, 50)


        vmin_scale = ttk.Scale(scale_box, from_=-50, to=200, orient="horizontal", command=on_vmin_move)
        vmin_scale.grid(row=1, column=1, sticky="ew", padx=6, pady=2)
        vmin_scale.set(self.vmin_var.get())

        vmax_scale = ttk.Scale(scale_box, from_=-50, to=200, orient="horizontal", command=on_vmax_move)
        vmax_scale.grid(row=2, column=1, sticky="ew", padx=6, pady=(2, 6))
        vmax_scale.set(self.vmax_var.get())

        if self.auto_scale_var.get():
            vmin_scale.state(["disabled"])
            vmax_scale.state(["disabled"])
        else:
            vmin_scale.state(["!disabled"])
            vmax_scale.state(["!disabled"])

        self._vmin_scale = vmin_scale
        self._vmax_scale = vmax_scale

        # vmin_scale = ttk.Scale(
        #     scale_box, from_=0, to=255, orient="horizontal",
        #     command=lambda _v: self._debounced_rerender(self.render_current_query, 120)
        # )
        # vmin_scale.grid(row=1, column=1, sticky="ew", padx=6, pady=2)
        # vmin_scale.configure(value=self.vmin_var.get())

        ttk.Label(scale_box, text="vmax").grid(row=2, column=0, sticky="w", padx=6)
        ttk.Label(scale_box, textvariable=vmax_val_var, width=5).grid(row=2, column=2, sticky="e", padx=(0, 6))

        # vmax_scale = ttk.Scale(
        #     scale_box, from_=0, to=255, orient="horizontal",
        #     command=lambda _v: self._debounced_rerender(self.render_current_query, 120)
        # )
        # vmax_scale.grid(row=2, column=1, sticky="ew", padx=6, pady=(2, 6))
        # vmax_scale.configure(value=self.vmax_var.get())

        scale_box.columnconfigure(1, weight=1)

        # keep vars synced with slider positions
        def sync_scales():
            self.vmin_var.set(int(float(vmin_scale.get())))
            self.vmax_var.set(int(float(vmax_scale.get())))

            if self.vmin_var.get() > self.vmax_var.get():
                self.vmax_var.set(self.vmin_var.get())
                vmax_scale.configure(value=self.vmax_var.get())

            vmin_val_var.set(str(self.vmin_var.get()))
            vmax_val_var.set(str(self.vmax_var.get()))


        # vmin_scale.bind("<ButtonRelease-1>", lambda e: (sync_scales(), self.render_current_query()))
        # vmax_scale.bind("<ButtonRelease-1>", lambda e: (sync_scales(), self.render_current_query()))

        auto_vals_var.set("Auto: vmin=-10  vmax=160")


        # Query image (scaled)
        q_photo = self.cache.get_photo(
            q, QUERY_SIZE,
            auto_scale=self.auto_scale_var.get(),
            vmin=self.vmin_var.get(),
            vmax=self.vmax_var.get(),
        )

        self._q_img_label = tk.Label(q_frame, image=q_photo, bd=2, relief="solid")
        self._q_img_label.image = q_photo
        self._q_img_label.pack()


        # Right column
        right = tk.Frame(body)
        right.grid(row=0, column=1, sticky="nw")

        # Legend
        legend = ttk.LabelFrame(right, text="Legend (clicks)")
        legend.pack(fill="x", pady=(0, 6))
        ttk.Label(legend, text="1 click → A").grid(row=0, column=0, sticky="w", padx=8, pady=(4, 0))
        ttk.Label(legend, text="2 clicks → B").grid(row=1, column=0, sticky="w", padx=8)
        ttk.Label(legend, text="3 clicks → C").grid(row=2, column=0, sticky="w", padx=8, pady=(0, 4))

        # small color swatches
        sw = ttk.Frame(legend)
        sw.grid(row=0, column=1, rowspan=3, sticky="e", padx=8)
        for i, g in enumerate(["A", "B", "C"]):
            box = tk.Frame(sw, width=18, height=10, bg=GRADE_COLORS[g])
            box.grid(row=i, column=0, pady=2, sticky="e")
            box.grid_propagate(False)

        pager = tk.Frame(right)
        pager.pack(fill="x", pady=(0, 6))

        prev_page_btn = ttk.Button(pager, text="◀ Prev page")
        prev_page_btn.pack(side="left")

        page_label_var = tk.StringVar()
        ttk.Label(pager, textvariable=page_label_var).pack(side="left", padx=10)

        next_page_btn = ttk.Button(pager, text="Next page ▶")
        next_page_btn.pack(side="left")

        grid_container = tk.Frame(right)
        grid_container.pack(fill="both", expand=True)

        def apply_grade_style(inner_label, grade_or_none):
            outer = inner_label.master
            if grade_or_none in ("A", "B", "C"):
                outer.configure(bg=GRADE_COLORS[grade_or_none])
            else:
                outer.configure(bg=self.root.cget("bg"))

        def set_grade(neighbor_id, widget, grade):
            if grade in ("A", "B", "C"):
                self.selected[q][neighbor_id] = grade
                apply_grade_style(widget, grade)
            else:
                self.selected[q].pop(neighbor_id, None)
                apply_grade_style(widget, None)
            self._update_status()
            # # cancel pending resolver
            # if widget in self._click_after_ids:
            #     try:
            #         self.root.after_cancel(self._click_after_ids[widget])
            #     except Exception:
            #         pass

        def cycle_grade(neighbor_id, widget):
            cur = self.selected[q].get(neighbor_id)  # "A"/"B"/"C" or None
            nxt = {"A": "B", "B": "C", "C": None, None: "A"}[cur]
            set_grade(neighbor_id, widget, nxt)


            # def resolve():
            #     cnt = self._click_counts.get(widget, 0)
            #     self._click_counts[widget] = 0
            #     self._click_after_ids.pop(widget, None)
            #     handle_click_count(neighbor_id, widget, cnt)


        def render_page():
            self._tile_labels = {}

            for child in grid_container.winfo_children():
                child.destroy()

            page = self.page_by_query[q]
            total = len(neighs)
            total_pages = max(1, (total + self.PAGE_SIZE - 1) // self.PAGE_SIZE)

            page = max(0, min(page, total_pages - 1))
            self.page_by_query[q] = page

            start = page * self.PAGE_SIZE
            end = min(start + self.PAGE_SIZE, total)
            page_neighbors = neighs[start:end]

            page_label_var.set(f"Page {page+1}/{total_pages}   ({start+1}-{end} of {total})")
            prev_page_btn.configure(state=("normal" if page > 0 else "disabled"))
            next_page_btn.configure(state=("normal" if page < total_pages - 1 else "normal"))

            for i, nid in enumerate(page_neighbors):
                r = i // self.COLS
                c = i % self.COLS
                base_row = r * 3

                meta_info = self.meta.get(nid, {})
                fs = meta_info.get("final_score", "")
                org = meta_info.get("origin", "")

                if (fs or org):
                    text_color = "red" if (org and org != "?") else "white"
                    tk.Label(
                        grid_container,
                        text=meta_str(self.meta, nid),
                        font=("Arial", 12),
                        fg=text_color,
                        bg=self.root.cget("bg")
                    ).grid(row=base_row, column=c, pady=(0, 2))

                photo = self.cache.get_photo(
                    nid, TILE_SIZE,
                    auto_scale=self.auto_scale_var.get(),
                    vmin=self.vmin_var.get(),
                    vmax=self.vmax_var.get(),
                )

                outer = tk.Frame(grid_container, bd=0, bg=self.root.cget("bg"))
                outer.grid(row=base_row + 1, column=c, padx=4, pady=(2, 0))

                lbl = tk.Label(outer, image=photo, bd=2, relief="solid", cursor="hand2")
                lbl.pack(padx=3, pady=3)
                lbl.image = photo
                self._tile_labels[nid] = lbl


                current_grade = self.selected[q].get(nid)
                apply_grade_style(lbl, current_grade)

                lbl.bind("<Button-1>", lambda e, n=nid, w=lbl: cycle_grade(n, w))

                # show grade next to ID
                grade_txt = self.selected[q].get(nid, "")
                footer = f"{nid}" + (f"  [{grade_txt}]" if grade_txt else "")
                ttk.Label(grid_container, text=footer, font=("Arial", 7)).grid(
                    row=base_row + 2, column=c, pady=(0, 6)
                )

        def prev_page():
            self.page_by_query[q] -= 1
            render_page()

        def next_page():
            # If we're already at the last page for this query, go to next query
            page = self.page_by_query[q]
            total = len(neighs)
            total_pages = max(1, (total + self.PAGE_SIZE - 1) // self.PAGE_SIZE)
            if page >= total_pages - 1:
                self.next_query(skip_to_unreviewed=self.hide_reviewed_var.get())
                return
            self.page_by_query[q] += 1
            render_page()

        prev_page_btn.configure(command=prev_page)
        next_page_btn.configure(command=next_page)

        self._update_status()
        render_page()

    def save_all(self):
        save_selected(self.selected)
        save_reviewed(self.reviewed)
        messagebox.showinfo("Saved", "Progress saved.")

    def mark_done(self, query_id):
        self.reviewed.add(query_id)
        save_selected(self.selected)
        save_reviewed(self.reviewed)

        self.next_query(skip_to_unreviewed=self.hide_reviewed_var.get())

        if self._remaining_count() == 0:
            messagebox.showinfo("Done", "All queries reviewed")

    def next_query(self, skip_to_unreviewed=False):
        if not self.queries:
            return

        i = min(self.index + 1, len(self.queries) - 1)
        if skip_to_unreviewed:
            while i < len(self.queries) and self.queries[i] in self.reviewed:
                i += 1
            if i >= len(self.queries):
                i = self.first_unfinished_index()

        self.index = i
        self.render_current_query()

    def prev_query(self):
        if not self.queries:
            return

        i = max(self.index - 1, 0)
        if self.hide_reviewed_var.get():
            while i > 0 and self.queries[i] in self.reviewed:
                i -= 1
            if self.queries[i] in self.reviewed and self._remaining_count() > 0:
                i = self.first_unfinished_index()

        self.index = i
        self.render_current_query()

    def on_quit(self):
        save_selected(self.selected)
        save_reviewed(self.reviewed)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cols", type=int, default=DEFAULT_COLS, help="Initial grid columns")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="Initial grid rows")
    args = parser.parse_args()

    root = tk.Tk()
    app = KNNClickLabelerApp(root, cols=args.cols, rows=args.rows)
    root.mainloop()


if __name__ == "__main__":
    main()
