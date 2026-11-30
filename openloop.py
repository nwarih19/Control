import sys
import time
import collections
import threading
import queue
import tkinter as tk
from tkinter import ttk, messagebox
import serial
import serial.tools.list_ports

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.animation as animation

MAX_DATA_POINTS = 500
UPDATE_INTERVAL_MS = 20


class OpenLoopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistem Kendali Digital - 5-Mode Open-Loop & Dead Zone Analyzer")
        self.root.geometry("1240x860")

        self.ser = None
        self.is_connected = False
        self.is_paused = False
        self.freeze_view = False

        self.time_data = collections.deque(maxlen=MAX_DATA_POINTS)
        self.trigger_data = collections.deque(maxlen=MAX_DATA_POINTS)
        self.pwm_data = collections.deque(maxlen=MAX_DATA_POINTS)
        self.rpm_data = collections.deque(maxlen=MAX_DATA_POINTS)

        self.data_queue = queue.Queue()
        self.deadzone_queue = queue.Queue()
        self.start_time = time.time()

        self.last_trigger_state = 0
        self.trigger_rising_time = None
        self.trigger_falling_time = None
        self.tof_release_time = None
        self.ramp_start_time = None
        self.ramp_max_recorded = False
        self.annotations_to_draw = []
        self.last_deadzone_pwm = None

        self._build_ui()

    def _build_ui(self):
        top_frame = ttk.LabelFrame(self.root, text=" Koneksi & Telemetri ")
        top_frame.pack(fill=tk.X, padx=10, pady=5)

        ttk.Label(top_frame, text="Port Serial:").pack(side=tk.LEFT, padx=5)
        self.cb_ports = ttk.Combobox(top_frame, values=self._get_serial_ports(), width=15)
        self.cb_ports.pack(side=tk.LEFT, padx=5)

        self.btn_refresh = ttk.Button(top_frame, text="Refresh", command=self.refresh_ports)
        self.btn_refresh.pack(side=tk.LEFT, padx=2)

        self.btn_connect = ttk.Button(top_frame, text="Hubungkan", command=self.toggle_connection)
        self.btn_connect.pack(side=tk.LEFT, padx=5)

        self.lbl_status = ttk.Label(top_frame, text="Terputus", foreground="red")
        self.lbl_status.pack(side=tk.LEFT, padx=10)

        # Panel Indikator Dead Zone & RPM Real-Time
        right_metrics = ttk.Frame(top_frame)
        right_metrics.pack(side=tk.RIGHT, padx=10)

        self.dz_box = tk.Frame(right_metrics, bg="#FFF8E1", highlightbackground="#FFB300", highlightthickness=1, padx=8, pady=3)
        self.dz_box.pack(side=tk.LEFT, padx=10)
        tk.Label(self.dz_box, text="Dead Zone (PWM Min):", bg="#FFF8E1", font=("Helvetica", 9, "bold"), fg="#5D4037").pack(side=tk.LEFT)
        self.lbl_deadzone_val = tk.Label(self.dz_box, text="--", bg="#FFF8E1", font=("Helvetica", 12, "bold"), fg="#E65100")
        self.lbl_deadzone_val.pack(side=tk.LEFT, padx=(4, 0))

        ttk.Label(right_metrics, text="RPM Aktual:", font=("Helvetica", 9, "bold")).pack(side=tk.LEFT, padx=(10, 4))
        self.lbl_rpm_val = ttk.Label(right_metrics, text="0.0 RPM", font=("Helvetica", 14, "bold"), foreground="green")
        self.lbl_rpm_val.pack(side=tk.LEFT)

        # Control Frame
        ctrl_frame = ttk.LabelFrame(self.root, text=" Panel Kendali Open-Loop (5 Mode) ")
        ctrl_frame.pack(fill=tk.X, padx=10, pady=5)

        ttk.Label(ctrl_frame, text="Pilih Mode:").pack(side=tk.LEFT, padx=5)
        self.cb_mode = ttk.Combobox(ctrl_frame, values=[
            "1: Timed Sequential (CW-Pause-CCW)",
            "2: Timer On-Delay (TON)",
            "3: Timer Off-Delay (TOF)",
            "4: Soft Start (PWM Ramp)",
            "5: Dead Zone Check (Min PWM)"
        ], state="readonly", width=34)
        self.cb_mode.current(0)
        self.cb_mode.pack(side=tk.LEFT, padx=5)
        self.cb_mode.bind("<<ComboboxSelected>>", self.on_mode_change)

        self.btn_trigger = tk.Button(
            ctrl_frame, text="⚡ PRESS & HOLD TRIGGER", bg="#4CAF50", fg="white",
            font=("Helvetica", 10, "bold"), activebackground="#3e8e41"
        )
        self.btn_trigger.pack(side=tk.LEFT, padx=10, pady=5)
        self.btn_trigger.bind("<ButtonPress-1>", self.on_trigger_press)
        self.btn_trigger.bind("<ButtonRelease-1>", self.on_trigger_release)

        self.lbl_mode_hint = ttk.Label(
            ctrl_frame,
            text="Mode 1–5: Tekan / tahan trigger sesuai kebutuhan",
            foreground="#444444"
        )
        self.lbl_mode_hint.pack(side=tk.LEFT, padx=8)

        self.btn_snapshot = tk.Button(
            ctrl_frame, text="📷 CAPTURE / FREEZE", bg="#2196F3", fg="white",
            font=("Helvetica", 10, "bold"), command=self.toggle_snapshot
        )
        self.btn_snapshot.pack(side=tk.RIGHT, padx=5)

        self.btn_pause = tk.Button(
            ctrl_frame, text="⏸ PAUSE", bg="#FF9800", fg="white",
            font=("Helvetica", 10, "bold"), command=self.toggle_pause
        )
        self.btn_pause.pack(side=tk.RIGHT, padx=5)

        # Graph Frame
        graph_frame = ttk.Frame(self.root)
        graph_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.fig = Figure(figsize=(10, 5), dpi=100)
        self.ax1 = self.fig.add_subplot(111)
        self.ax2 = self.ax1.twinx()
        self.ax3 = self.ax1.twinx()
        self.ax3.spines["right"].set_position(("axes", 1.12))

        self.canvas = FigureCanvasTkAgg(self.fig, master=graph_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self._setup_graph_axes()

        self.line1, = self.ax1.plot([], [], color="tab:red", linewidth=2.0, label="Trigger")
        self.line2, = self.ax2.plot([], [], color="tab:blue", linewidth=2.0, label="PWM")
        self.line3, = self.ax3.plot([], [], color="tab:green", linewidth=2.0, label="RPM Aktual")

        self.anim = animation.FuncAnimation(self.fig, self.update_graph, interval=UPDATE_INTERVAL_MS, blit=False)

    def _setup_graph_axes(self):
        self.ax1.set_xlabel("Waktu (detik)", fontsize=10)
        self.ax1.set_ylabel("Trigger (0/1)", color="tab:red", fontsize=10)
        self.ax1.set_ylim(-0.1, 1.3)
        self.ax1.set_yticks([0, 1])
        self.ax1.tick_params(axis='y', labelcolor="tab:red")
        self.ax1.grid(True, linestyle="--", alpha=0.6)

        self.ax2.set_ylabel("PWM Motor (0-255)", color="tab:blue", fontsize=10)
        self.ax2.set_ylim(-10, 285)
        self.ax2.tick_params(axis='y', labelcolor="tab:blue")

        self.ax3.set_ylabel("Kecepatan (RPM)", color="tab:green", fontsize=10)
        self.ax3.set_ylim(-10, 1000)
        self.ax3.tick_params(axis='y', labelcolor="tab:green")

        self.fig.tight_layout(rect=[0, 0, 0.90, 1])

    def _get_serial_ports(self):
        ports = serial.tools.list_ports.comports()
        return [p.device for p in ports]

    def refresh_ports(self):
        self.cb_ports["values"] = self._get_serial_ports()

    def toggle_connection(self):
        if not self.is_connected:
            port = self.cb_ports.get()
            if not port:
                messagebox.showwarning("Peringatan", "Pilih Port Serial terlebih dahulu!")
                return
            try:
                self.ser = serial.Serial(port, 115200, timeout=0.05)
                self.is_connected = True
                self.lbl_status.config(text=f"Terhubung ({port})", foreground="green")
                self.btn_connect.config(text="Putuskan")

                self.rx_thread = threading.Thread(target=self.read_serial_loop, daemon=True)
                self.rx_thread.start()
                self.root.after(500, self.on_mode_change)
            except Exception as e:
                messagebox.showerror("Error Koneksi", str(e))
        else:
            self.is_connected = False
            if self.ser and self.ser.is_open:
                self.ser.close()
            self.lbl_status.config(text="Terputus", foreground="red")
            self.btn_connect.config(text="Hubungkan")

    def on_mode_change(self, event=None):
        mode_idx = self.cb_mode.current() + 1
        if mode_idx == 5:
            self.lbl_deadzone_val.config(text="Mengukur...", fg="#E65100")
            self.last_deadzone_pwm = None
        if self.is_connected and self.ser:
            self.ser.write(f"MODE:{mode_idx}\n".encode())

    def on_trigger_press(self, event):
        if self.is_connected and self.ser:
            self.freeze_view = False
            self.btn_snapshot.config(text="📷 CAPTURE / FREEZE", bg="#2196F3")
            if self.cb_mode.current() + 1 == 5:
                self.lbl_deadzone_val.config(text="Sweep 0→120...", fg="#E65100")
            self.ser.write(b"TRIG:1\n")

    def on_trigger_release(self, event):
        if self.is_connected and self.ser:
            self.ser.write(b"TRIG:0\n")

    def toggle_pause(self):
        self.is_paused = not self.is_paused
        if self.is_paused:
            self.btn_pause.config(text="▶ RESUME", bg="#4CAF50")
            with self.data_queue.mutex:
                self.data_queue.queue.clear()
            if self.ser and self.ser.is_open:
                self.ser.reset_input_buffer()
        else:
            self.btn_pause.config(text="⏸ PAUSE", bg="#FF9800")

    def toggle_snapshot(self):
        self.freeze_view = not self.freeze_view
        if self.freeze_view:
            self.btn_snapshot.config(text="🔓 UNLOCK VIEW", bg="#9C27B0")
        else:
            self.btn_snapshot.config(text="📷 CAPTURE / FREEZE", bg="#2196F3")

    def read_serial_loop(self):
        while self.is_connected:
            if self.ser and self.ser.is_open and self.ser.in_waiting:
                try:
                    line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                    t_now = time.time() - self.start_time
                    if line.startswith("DATA:"):
                        parts = line.split(":")[1].split(",")
                        trig = int(parts[0])
                        pwm = int(parts[1])
                        rpm = float(parts[2])
                        if not self.is_paused:
                            self.data_queue.put((t_now, trig, pwm, rpm))
                    elif line.startswith("DEADZONE:"):
                        val_str = line.split(":")[1].strip()
                        self.deadzone_queue.put((t_now, val_str))
                except Exception:
                    pass
            else:
                time.sleep(0.002)

    def update_graph(self, frame):
        while not self.deadzone_queue.empty():
            t_dz, val_str = self.deadzone_queue.get()
            if val_str == "NONE":
                self.lbl_deadzone_val.config(text="> 120 (Tidak Terdeteksi)", fg="#C62828")
                self.annotations_to_draw.append(('deadzone', t_dz, "Dead Zone: > 120 PWM"))
            else:
                try:
                    pwm_min = int(val_str)
                    self.last_deadzone_pwm = pwm_min
                    self.lbl_deadzone_val.config(text=f"PWM {pwm_min}", fg="#2E7D32")
                    self.annotations_to_draw.append(('deadzone', t_dz, f"Dead Zone Min:\nPWM {pwm_min}"))
                except ValueError:
                    pass

        if self.is_paused:
            return

        updated = False
        latest_rpm = 0.0
        while not self.data_queue.empty():
            t, trig, pwm, rpm = self.data_queue.get()
            self.time_data.append(t)
            self.trigger_data.append(trig)
            self.pwm_data.append(pwm)
            self.rpm_data.append(rpm)
            latest_rpm = rpm
            updated = True

            current_mode = self.cb_mode.current() + 1

            if trig == 1 and self.last_trigger_state == 0:
                self.trigger_rising_time = t
                self.annotations_to_draw.append(('rising', t, "RISING EDGE"))
                if current_mode == 4:
                    self.ramp_start_time = t
                    self.ramp_max_recorded = False

            elif trig == 0 and self.last_trigger_state == 1:
                self.trigger_falling_time = t
                self.annotations_to_draw.append(('falling', t, "FALLING EDGE"))
                if current_mode == 3:
                    self.tof_release_time = t

            if self.trigger_rising_time is not None and pwm > 0:
                dt = t - self.trigger_rising_time
                if 0 <= dt <= 10.0:
                    self.annotations_to_draw.append(('latency', t, f"Δt Start:\n{dt:.3f} s"))
                self.trigger_rising_time = None

            if current_mode == 4 and self.ramp_start_time is not None:
                if pwm >= 235 and not self.ramp_max_recorded:
                    dt_ramp = t - self.ramp_start_time
                    self.annotations_to_draw.append(('latency', t, f"Δt Ramp:\n{dt_ramp:.2f} s"))
                    self.ramp_max_recorded = True

            if self.tof_release_time is not None and pwm == 0:
                dt_tof = t - self.tof_release_time
                if 0.1 <= dt_tof <= 10.0:
                    self.annotations_to_draw.append(('latency', t, f"Δt TOF:\n{dt_tof:.3f} s"))
                self.tof_release_time = None

            self.last_trigger_state = trig

        if not updated or len(self.time_data) < 2:
            return

        self.lbl_rpm_val.config(text=f"{latest_rpm:.1f} RPM")

        t_list = list(self.time_data)
        trig_list = list(self.trigger_data)
        pwm_list = list(self.pwm_data)
        rpm_list = list(self.rpm_data)

        self.line1.set_data(t_list, trig_list)
        self.line2.set_data(t_list, pwm_list)
        self.line3.set_data(t_list, rpm_list)

        if self.freeze_view:
            self.ax1.set_xlim(t_list[0], t_list[-1] if t_list[-1] > t_list[0] else t_list[0] + 5)
        else:
            window_size = 10.0
            t_max = t_list[-1]
            t_min = max(t_list[0], t_max - window_size)
            self.ax1.set_xlim(t_min, t_max + 0.5)

        for txt in self.ax1.texts + self.ax2.texts + self.ax3.texts:
            txt.remove()
        for ln in list(self.ax1.lines):
            if ln != self.line1:
                ln.remove()

        for item in self.annotations_to_draw[-6:]:
            ann_type, t_ann, text = item
            if t_list[0] <= t_ann <= t_list[-1]:
                if ann_type == 'rising':
                    self.ax1.axvline(x=t_ann, color='red', linestyle=':', alpha=0.7)
                    self.ax1.text(t_ann, 1.05, text, color='red', fontsize=8, fontweight='bold', ha='center')
                elif ann_type == 'falling':
                    self.ax1.axvline(x=t_ann, color='darkred', linestyle=':', alpha=0.7)
                    self.ax1.text(t_ann, 1.05, text, color='darkred', fontsize=8, fontweight='bold', ha='center')
                elif ann_type == 'latency':
                    self.ax2.text(
                        t_ann, max(pwm_list) * 0.8 if max(pwm_list) > 0 else 100, text,
                        color='blue', fontsize=8, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.3", fc="yellow", ec="blue", lw=1)
                    )
                elif ann_type == 'deadzone':
                    self.ax2.text(
                        t_ann, 150, text,
                        color='#1B5E20', fontsize=9, fontweight='bold',
                        bbox=dict(boxstyle="round,pad=0.35", fc="#E8F5E9", ec="#2E7D32", lw=1.2)
                    )


if __name__ == "__main__":
    root = tk.Tk()
    app = OpenLoopApp(root)
    root.mainloop()