import heapq
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageFilter, ImageOps
import os, json, datetime

# btchuong5.py – Chương 5: Transformation-based Retrieval
# NÂNG CẤP: Tab từng bước + Đồ thị trạng thái Dijkstra có highlight

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS   = os.path.join(BASE_DIR, "assets")
LOG_PATH = os.path.join(ASSETS, "transform_log.json")

# ── Operators ─────────────────────────────────────────────────────────────────
def op_grayscale(img): return img.convert("L")
def op_blur(img):      return img.filter(ImageFilter.GaussianBlur(radius=5))
def op_canny(img):
    return img.convert("L").filter(ImageFilter.FIND_EDGES)
def op_threshold(img):
    return img.convert("L").point(lambda p: 255 if p > 127 else 0)
def op_resize(img):
    w, h = img.size
    return img.resize((w // 2, h // 2), Image.LANCZOS)
def op_invert(img):
    i = img if img.mode != 'RGBA' else img.convert('RGB')
    return ImageOps.invert(i.convert('RGB'))

ACTUATORS = {
    "ToGrayscale": op_grayscale, "GaussianBlur": op_blur,
    "CannyEdge": op_canny,       "Threshold":    op_threshold,
    "ResizeHalf": op_resize,     "InvertColor":  op_invert,
}

STEP_COLORS = {
    "ToGrayscale": "#89b4fa", "GaussianBlur": "#94e2d5",
    "CannyEdge":   "#f9e2af", "Threshold":    "#cba6f7",
    "ResizeHalf":  "#a6e3a1", "InvertColor":  "#f38ba8",
}

# ── TLM / CFS / Dijkstra ──────────────────────────────────────────────────────
class TransformationLibraryManager:
    def __init__(self): self.library = {}
    def TLMinsert(self, op, src, dst):
        self.library[f"{op}({src},{dst})"] = {'name': op, 'source': src, 'target': dst}
    def get_all_operators(self): return self.library.values()

class CostFunctionServer:
    def __init__(self): self.cost_library = {}
    def Costinsert(self, op, cost): self.cost_library[op] = float(cost)
    def EvaluateCall(self, op): return self.cost_library.get(op['name'], float('inf'))

class ObjectConvertor:
    def __init__(self, tlm, cfs): self.tlm, self.cfs = tlm, cfs
    def construct_least_cost_transformation(self, O1, O2):
        queue, visited = [(0, [], O1)], {}
        while queue:
            cost, path, cur = heapq.heappop(queue)
            if cur == O2: return path, cost
            if cur in visited and visited[cur] <= cost: continue
            visited[cur] = cost
            for op in self.tlm.get_all_operators():
                if op['source'] == cur:
                    nc = cost + self.cfs.EvaluateCall(op)
                    ns = op['target']
                    if ns not in visited or visited[ns] > nc:
                        heapq.heappush(queue, (nc, path + [op], ns))
        return None, float('inf')

GRAPH_EDGES = [
    ("ToGrayscale", "RAW",     "GRAY",         3),
    ("ResizeHalf",  "RAW",     "RESIZED",       2),
    ("GaussianBlur","GRAY",    "BLURRED",       5),
    ("CannyEdge",   "GRAY",    "EDGES",        12),
    ("CannyEdge",   "BLURRED", "EDGES",         8),
    ("Threshold",   "GRAY",    "BINARY",        4),
    ("Threshold",   "BLURRED", "BINARY",        4),
    ("InvertColor", "BINARY",  "INVERTED",      2),
    ("InvertColor", "GRAY",    "INVERTED_GRAY", 2),
]

def execute_pipeline(image_path, ops):
    img = Image.open(image_path)
    results, cur = [], img
    for op in ops:
        f = ACTUATORS.get(op['name'])
        if f: cur = f(cur)
        results.append((op['name'], op['target'], cur.copy()))
    return img, results

# ── GUI ────────────────────────────────────────────────────────────────────────
class TransformationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Biến đổi Hình ảnh – Dijkstra Pipeline (Chương 5)")
        self.root.geometry("1300x800")
        self.root.configure(bg="#1e1e2e")
        self.tlm, self.cfs = TransformationLibraryManager(), CostFunctionServer()
        self._init_graph()
        self._build_ui()
        self.load_image_list()
        self.root.after(300, self._draw_state_graph)

    def _init_graph(self):
        for op, src, dst, cost in GRAPH_EDGES:
            self.tlm.TLMinsert(op, src, dst)
            self.cfs.Costinsert(op, cost)
        self.convertor = ObjectConvertor(self.tlm, self.cfs)
        self.all_states = sorted(set(e[1] for e in GRAPH_EDGES) | set(e[2] for e in GRAPH_EDGES))
        self.last_path_ops, self._step_refs = [], []

    def _build_ui(self):
        s = ttk.Style(); s.theme_use("clam")
        s.configure("TFrame",      background="#1e1e2e")
        s.configure("TLabelframe", background="#1e1e2e", foreground="#cdd6f4")
        s.configure("TLabelframe.Label", background="#1e1e2e", foreground="#89b4fa",
                    font=("Consolas", 10, "bold"))
        s.configure("TLabel",  background="#1e1e2e", foreground="#cdd6f4")
        s.configure("TButton", font=("Segoe UI", 9), padding=5)

        pane = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg="#1e1e2e", sashwidth=4)
        pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # ── LEFT ──────────────────────────────────────────────────────────────
        left = ttk.Frame(pane); pane.add(left, minsize=300)

        f = ttk.LabelFrame(left, text="🖼️ Ảnh đầu vào", padding=8); f.pack(fill=tk.X, pady=4)
        self.img_var = tk.StringVar()
        self.img_combo = ttk.Combobox(f, textvariable=self.img_var, state="readonly")
        self.img_combo.pack(fill=tk.X, pady=2)
        self.img_combo.bind("<<ComboboxSelected>>", self.preview_raw_image)

        f2 = ttk.LabelFrame(left, text="🛣️ Lộ trình Dijkstra", padding=8); f2.pack(fill=tk.X, pady=4)
        ttk.Label(f2, text="Từ:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.src_var = tk.StringVar(value="RAW")
        ttk.Combobox(f2, textvariable=self.src_var, values=self.all_states,
                     state="readonly", width=14).grid(row=0, column=1, padx=4)
        ttk.Label(f2, text="Đến:").grid(row=1, column=0, sticky=tk.W, pady=2)
        self.dst_var = tk.StringVar(value="EDGES")
        ttk.Combobox(f2, textvariable=self.dst_var, values=self.all_states,
                     state="readonly", width=14).grid(row=1, column=1, padx=4)
        ttk.Button(f2, text="▶ Chạy Pipeline",
                   command=self.run_pipeline).grid(row=2, column=0, columnspan=2, pady=8, sticky="ew")

        f3 = ttk.LabelFrame(left, text="📊 Kết quả Dijkstra", padding=8)
        f3.pack(fill=tk.BOTH, expand=True, pady=4)
        self.res_text = tk.Text(f3, bg="#181825", fg="#a6e3a1",
                                font=("Consolas", 9), relief=tk.FLAT)
        self.res_text.pack(fill=tk.BOTH, expand=True)
        ttk.Button(left, text="💾 Lưu Log JSON",
                   command=self.save_log).pack(fill=tk.X, pady=4)

        # ── RIGHT: Notebook ───────────────────────────────────────────────────
        right = ttk.Frame(pane); pane.add(right, minsize=800)
        nb = ttk.Notebook(right); nb.pack(fill=tk.BOTH, expand=True)

        # Tab 1 – Ảnh gốc / Kết quả
        t1 = ttk.Frame(nb); nb.add(t1, text="🖼️ Ảnh gốc / Kết quả")
        row = ttk.Frame(t1); row.pack(fill=tk.BOTH, expand=True)
        for attr, lbl in [("lbl_raw","Ảnh gốc (RAW)"), ("lbl_proc","Kết quả cuối")]:
            col = ttk.Frame(row); col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=4, pady=4)
            ttk.Label(col, text=lbl, font=("Segoe UI", 9, "bold")).pack()
            w = ttk.Label(col, text="[Chọn ảnh]", background="#11111b", anchor=tk.CENTER)
            w.pack(fill=tk.BOTH, expand=True)
            setattr(self, attr, w)

        # Tab 2 – Từng bước trung gian
        t2 = ttk.Frame(nb); nb.add(t2, text="🔄 Từng bước xử lý")
        self.steps_canvas = tk.Canvas(t2, bg="#181825", highlightthickness=0)
        sc = ttk.Scrollbar(t2, orient=tk.HORIZONTAL, command=self.steps_canvas.xview)
        self.steps_canvas.configure(xscrollcommand=sc.set)
        sc.pack(side=tk.BOTTOM, fill=tk.X)
        self.steps_canvas.pack(fill=tk.BOTH, expand=True, padx=4, pady=(4,0))
        self.step_info = tk.Text(t2, height=7, bg="#181825", fg="#f9e2af",
                                 font=("Consolas", 9), relief=tk.FLAT)
        self.step_info.pack(fill=tk.X, padx=6, pady=4)

        # Tab 3 – Đồ thị trạng thái
        t3 = ttk.Frame(nb); nb.add(t3, text="🔀 Đồ thị trạng thái")
        ttk.Label(t3, text="Đồ thị trạng thái Dijkstra  (đường tối ưu = vàng | xanh lá = start | đỏ = end)",
                  foreground="#f9e2af", background="#1e1e2e",
                  font=("Segoe UI", 9)).pack(pady=(6,2))
        self.graph_canvas = tk.Canvas(t3, bg="#181825", highlightthickness=0)
        self.graph_canvas.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        self.graph_canvas.bind("<Configure>", lambda e: self._draw_state_graph())

    # ── Image helpers ──────────────────────────────────────────────────────────
    def load_image_list(self):
        exts = {'.jpg','.jpeg','.png'}
        imgs = [f for f in os.listdir(ASSETS)
                if os.path.splitext(f)[1].lower() in exts] if os.path.exists(ASSETS) else []
        self.img_combo["values"] = imgs
        if imgs: self.img_combo.set(imgs[0]); self.preview_raw_image()

    def preview_raw_image(self, _=None):
        p = os.path.join(ASSETS, self.img_var.get())
        if os.path.exists(p):
            self._show_pil(Image.open(p), self.lbl_raw)
            self.lbl_proc.config(image="", text="[Sẵn sàng]")

    def _show_pil(self, img, lbl, mx=450):
        w, h = img.size
        sc = min(mx/w, mx/h)
        if sc < 1: img = img.resize((int(w*sc), int(h*sc)), Image.LANCZOS)
        if img.mode == 'L': img = img.convert('RGB')
        tk_img = ImageTk.PhotoImage(img)
        lbl.config(image=tk_img, text=""); lbl.image = tk_img

    # ── Pipeline ───────────────────────────────────────────────────────────────
    def run_pipeline(self):
        fname = self.img_var.get()
        if not fname: return
        src, dst = self.src_var.get(), self.dst_var.get()
        ops, cost = self.convertor.construct_least_cost_transformation(src, dst)

        self.res_text.delete(1.0, tk.END)
        self.res_text.insert(tk.END, f"Lộ trình: {src} → {dst}\n")
        if ops is None:
            self.res_text.insert(tk.END, "❌ Không tìm thấy đường đi.\n"); return

        self.res_text.insert(tk.END, f"✅ Chi phí tối ưu: {cost}\n{'─'*34}\n")
        cum = 0
        for i, op in enumerate(ops):
            c = self.cfs.EvaluateCall(op); cum += c
            self.res_text.insert(tk.END,
                f" STEP {i+1}: {op['name']:15s} cost={c}  Σ={cum}\n"
                f"         {op['source']:12s} ──▶  {op['target']}\n")

        try:
            orig, results = execute_pipeline(os.path.join(ASSETS, fname), ops)
            self._show_pil(orig, self.lbl_raw)
            self._show_pil(results[-1][2], self.lbl_proc)
            self._update_steps_strip(orig, results, ops)
            self.last_path_ops = ops
            self._draw_state_graph(ops)
            self.last_run = {"source": fname, "path": f"{src}→{dst}",
                             "cost": cost, "ops": [o['name'] for o in ops]}
        except Exception as e:
            messagebox.showerror("Lỗi", str(e))

    # ── Steps strip ────────────────────────────────────────────────────────────
    def _update_steps_strip(self, orig, results, ops):
        TW, TH, PAD = 155, 230, 18
        total = len(results) + 1
        self.steps_canvas.delete("all")
        self.steps_canvas.config(scrollregion=(0, 0, total*(TW+PAD)+PAD, TH+40))
        self._step_refs = []

        self._draw_card(0, orig, "RAW\n(Ảnh gốc)", "#6c757d", TW, TH, PAD)
        for i, (op_name, state, img) in enumerate(results):
            c = self.cfs.EvaluateCall(ops[i])
            label = f"STEP {i+1}\n{op_name}\n→ {state}\ncost={c}"
            self._draw_card(i+1, img, label, STEP_COLORS.get(op_name,"#cdd6f4"), TW, TH, PAD)

        self.step_info.delete(1.0, tk.END)
        states = ["RAW"] + [r[1] for r in results]
        self.step_info.insert(tk.END, "📌 Hướng xử lý thông tin:\n")
        self.step_info.insert(tk.END, "   " + " ──▶ ".join(states) + "\n\n")
        self.step_info.insert(tk.END, "📋 Chi tiết từng phép biến đổi:\n")
        for i, (op_name, state, _) in enumerate(results):
            c = self.cfs.EvaluateCall(ops[i])
            self.step_info.insert(tk.END,
                f"   [{i+1}] {op_name:16s} │ {ops[i]['source']:12s} ──cost={c}──▶  {state}\n")

    def _draw_card(self, idx, img, label, color, TW, TH, PAD):
        x0 = PAD + idx*(TW+PAD); y0 = 10
        self.steps_canvas.create_rectangle(x0, y0, x0+TW, y0+TH,
                                           fill="#24273a", outline=color, width=2)
        if idx > 0:
            ax = x0 - PAD + 2; ay = y0 + TH//2
            self.steps_canvas.create_line(ax, ay, x0, ay,
                                          fill=color, width=2, arrow=tk.LAST)
        try:
            d = img.copy()
            if d.mode == 'L': d = d.convert('RGB')
            d.thumbnail((TW-8, TH-75))
            tk_img = ImageTk.PhotoImage(d)
            self._step_refs.append(tk_img)
            self.steps_canvas.create_image(x0+TW//2, y0+(TH-75)//2+4, image=tk_img)
        except Exception: pass
        self.steps_canvas.create_text(x0+TW//2, y0+TH-38, text=label,
                                      fill=color, font=("Consolas", 7, "bold"),
                                      width=TW-10, anchor=tk.CENTER, justify=tk.CENTER)

    # ── State Graph ────────────────────────────────────────────────────────────
    def _draw_state_graph(self, path_ops=None):
        c = self.graph_canvas; c.update_idletasks()
        W = c.winfo_width() or 700; H = c.winfo_height() or 480
        if W < 50: return
        c.delete("all")

        pos = {
            "RAW":          (W*0.12, H*0.35),
            "RESIZED":      (W*0.32, H*0.12),
            "GRAY":         (W*0.36, H*0.42),
            "BLURRED":      (W*0.58, H*0.22),
            "BINARY":       (W*0.68, H*0.55),
            "EDGES":        (W*0.82, H*0.30),
            "INVERTED":     (W*0.85, H*0.68),
            "INVERTED_GRAY":(W*0.52, H*0.72),
        }
        path_edges = set()
        if path_ops:
            for op in path_ops: path_edges.add((op['source'], op['target']))

        for op_name, src, dst, cost in GRAPH_EDGES:
            if src not in pos or dst not in pos: continue
            sx,sy = pos[src]; dx,dy = pos[dst]
            in_p = (src,dst) in path_edges
            col  = "#f9e2af" if in_p else "#45475a"
            w    = 3 if in_p else 1
            c.create_line(sx,sy,dx,dy, fill=col, width=w,
                          arrow=tk.LAST, arrowshape=(12,14,5))
            mx,my = (sx+dx)/2, (sy+dy)/2
            c.create_text(mx, my-10, text=f"{op_name}({cost})",
                          fill="#f9e2af" if in_p else "#585b70",
                          font=("Consolas",7), width=80, justify=tk.CENTER)

        path_nodes = set()
        if path_ops:
            for op in path_ops:
                path_nodes.add(op['source']); path_nodes.add(op['target'])

        src_name = path_ops[0]['source'] if path_ops else None
        dst_name = path_ops[-1]['target'] if path_ops else None

        for name,(nx,ny) in pos.items():
            R = 28
            if name == src_name:   fill,out,fw = "#a6e3a1","#ffffff",3
            elif name == dst_name: fill,out,fw = "#f38ba8","#ffffff",3
            elif name in path_nodes: fill,out,fw = "#f9e2af","#fab387",2
            else: fill,out,fw = "#313244","#45475a",1
            c.create_oval(nx-R,ny-R,nx+R,ny+R, fill=fill,outline=out,width=fw)
            tc = "#1e1e2e" if name in path_nodes else "#cdd6f4"
            c.create_text(nx,ny, text=name, fill=tc,
                          font=("Consolas",7,"bold"), width=54, justify=tk.CENTER)

        legend = [("●","#a6e3a1","Start"),("●","#f38ba8","End"),
                  ("●","#f9e2af","Trên đường đi"),("─","#f9e2af","Đường tối ưu"),
                  ("─","#45475a","Cạnh khác")]
        for i,(sym,col,txt) in enumerate(legend):
            c.create_text(12, H-105+i*19, anchor="w",
                          text=f"{sym} {txt}", fill=col, font=("Segoe UI",8))
        if not path_ops:
            c.create_text(W//2, H-25,
                          text="⬆ Chạy pipeline để thấy đường đi tối ưu",
                          fill="#585b70", font=("Segoe UI",9))

    # ── Log ────────────────────────────────────────────────────────────────────
    def save_log(self):
        if not hasattr(self,'last_run'): return
        data = {"at": str(datetime.datetime.now()), "data": self.last_run}
        logs = []
        if os.path.exists(LOG_PATH):
            with open(LOG_PATH,"r",encoding="utf-8") as f:
                try: logs=json.load(f)
                except: pass
        logs.append(data)
        with open(LOG_PATH,"w",encoding="utf-8") as f: json.dump(logs,f,indent=2)
        messagebox.showinfo("OK","Đã lưu log.")

if __name__ == "__main__":
    root = tk.Tk()
    TransformationApp(root)
    root.mainloop()
