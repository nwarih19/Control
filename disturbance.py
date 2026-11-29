import time
import threading
import collections
import tkinter as tk
from tkinter import ttk, messagebox

import serial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- KONFIGURASI PORT SERIAL ---
SERIAL_PORT = "COM12"  # Sesuaikan dengan port Arduino (mis. 'COM3' atau '/dev/ttyACM0')
BAUD_RATE = 115200
MAX_POINTS = 1000     # Jendela tampilan grafik 10 detik (1000 sampel x 10 ms)

# --- PARAMETER MODEL FOPDT & DETUNE (DISAMAKAN DENGAN ARDUINO) ---
K_PLANT = 3.4731
TAU = 0.0410
L_DEADTIME = 0.01
DETUNE_FACTOR_DEFAULT = 0.4


def hitung_zn_dari_fopdt(mode=4, k_plant=K_PLANT, tau=TAU, l_dt=L_DEADTIME, detune=DETUNE_FACTOR_DEFAULT):
    """Menghitung gain (Kp, Ki, Kd) sesuai model perhitungan pada program Arduino."""
    base_k = tau / (k_plant * l_dt)
    mode_norm = str(mode).strip().upper()

    if mode_norm in ("1", "P"):
        kp = base_k * detune
        ki = 0.0
        kd = 0.0
    elif mode_norm in ("2", "PI"):
        kp = 0.9 * base_k * detune
        ti = l_dt / 0.3
        ki = kp / ti
        kd = 0.0
    elif mode_norm in ("3", "PD"):
        kp = 1.0 * base_k * detune
        td = 0.5 * l_dt
        ki = 0.0
        kd = kp * td
    elif mode_norm in ("4", "PID"):
        kp = 1.2 * base_k * detune
        ti = 2.0 * l_dt
        td = 0.5 * l_dt
        ki = kp / ti
        kd = kp * td
    else:
        return 0.70, 1.00, 0.00

    return round(kp, 4), round(ki, 4), round(kd, 5)


def hitung_simc_dari_fopdt(tau_c=0.025, k_plant=K_PLANT, tau=TAU, l_dt=L_DEADTIME, pakai_derivatif=True):
    """Menghitung gain (Kp, Ki, Kd) menggunakan metode Skogestad SIMC dari model FOPDT."""
    kp = (1.0 / k_plant) * (tau / (tau_c + l_dt))
    tau_i = min(tau, 4.0 * (tau_c + l_dt))
    ki = kp / tau_i
    kd = (kp * (0.5 * l_dt)) if pakai_derivatif else 0.0
    return round(kp, 4), round(ki, 4), round(kd, 5)


def hitung_settling_time_valid(t_rel, y, y_ref, tol_band, hold_samples=15):
    """
    Menghitung waktu settling (ts) yang tahan terhadap ripple kuantisasi encoder
    dan dijamin selalu mengembalikan nilai float valid (tidak pernah NaN).
    """
    n = len(y)
    if n == 0:
        return 0.0

    in_band = np.abs(y - y_ref) <= tol_band

    # 1. Cari indeks pertama di mana sinyal masuk pita dan bertahan minimal hold_samples (0.15 s)
    #    serta setelahnya sebagian besar (>= 90%) sampel tetap berada di dalam pita.
    if n > hold_samples:
        for i in range(n - hold_samples):
            if np.all(in_band[i:i + hold_samples]):
                if np.mean(in_band[i:]) >= 0.90:
                    return round(float(t_rel[i]), 3)

    # 2. Fallback klasik: titik terakhir keluar dari pita toleransi
    outside = np.where(~in_band)[0]
    if len(outside) == 0:
        return 0.0
    if outside[-1] < n - 1:
        return round(float(t_rel[outside[-1] + 1]), 3)

    # 3. Jika sampel tepat di ujung masih ber-ripple, ambil waktu sampel terakhir dalam pita atau t_rel[-1]
    inside = np.where(in_band)[0]
    if len(inside) > 0:
        return round(float(t_rel[inside[-1]]), 3)
    return round(float(t_rel[-1]), 3)


class PIDLabGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Praktikum Sistem Kendali Digital - Regulasi & Disturbance Rejection")
        self.root.geometry("1280x820")

        # State & buffer data
        self.is_running = True
        self.current_mode_label = "4:PID"
        self.full_log = []
        self.event_records = []

        # State deteksi event otomatis
        self.last_checked_idx = -1
        self.last_sp_val = None
        self.active_step_start_idx = None
        self.step_evaluated = False

        self.last_dist_val = 0.0
        self.active_prog_dist_start_idx = None
        self.prog_dist_evaluated = False

        self.phys_dist_armed = True
        self.phys_cooldown_until_idx = 0
        self.pending_phys_starts = []

        self.time_buf = collections.deque(maxlen=MAX_POINTS)
        self.sp_buf = collections.deque(maxlen=MAX_POINTS)
        self.rpm_buf = collections.deque(maxlen=MAX_POINTS)
        self.pwm_buf = collections.deque(maxlen=MAX_POINTS)
        self.dist_buf = collections.deque(maxlen=MAX_POINTS)

        self.ser = None
        self._init_serial()
        self._build_ui()

        self.serial_thread = threading.Thread(target=self._serial_reader, daemon=True)
        self.serial_thread.start()

        self._update_loop()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _init_serial(self):
        try:
            self.ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.1)
            time.sleep(2.0)
        except Exception as e:
            messagebox.showerror(
                "Koneksi Serial Gagal",
                f"Tidak dapat membuka {SERIAL_PORT} ({BAUD_RATE} bps).\nDetail: {e}"
            )

    def _send_cmd(self, cmd_str, custom_label=None):
        cmd_clean = cmd_str.strip().upper()
        if not cmd_clean:
            return

        if cmd_clean.startswith("M"):
            val = cmd_clean[1:].strip()
            mode_map = {
                "1": "1:P", "P": "1:P",
                "2": "2:PI", "PI": "2:PI",
                "3": "3:PD", "PD": "3:PD",
                "4": "4:PID", "PID": "4:PID",
                "5": "5:MANUAL", "MANUAL": "5:MANUAL",
            }
            self.current_mode_label = mode_map.get(val, val)
            self.lbl_mode.config(text=f"Mode Aktif: {self.current_mode_label}")
        elif cmd_clean.startswith("K"):
            self.current_mode_label = custom_label if custom_label else "5:MANUAL"
            self.lbl_mode.config(text=f"Mode Aktif: {self.current_mode_label}")

        if self.ser and self.ser.is_open:
            try:
                self.ser.write((cmd_clean + "\n").encode("utf-8"))
                self.lbl_status.config(text=f"Perintah terkirim: {cmd_clean}")
            except Exception as e:
                self.lbl_status.config(text=f"Gagal kirim perintah: {e}")
        else:
            self.lbl_status.config(text=f"[Offline] Perintah: {cmd_clean}")

    def _build_ui(self):
        main_frame = ttk.Frame(self.root, padding=8)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # --- PANEL KIRI ---
        ctrl_frame = ttk.LabelFrame(main_frame, text="Panel Kontrol & Pengujian", padding=10, width=365)
        ctrl_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        ctrl_frame.pack_propagate(False)

        self.lbl_status = ttk.Label(ctrl_frame, text=f"Port: {SERIAL_PORT} @ {BAUD_RATE}", foreground="#1f4e78")
        self.lbl_status.pack(anchor=tk.W, pady=(0, 2))

        self.lbl_mode = ttk.Label(ctrl_frame, text=f"Mode Aktif: {self.current_mode_label}", font=("Segoe UI", 10, "bold"))
        self.lbl_mode.pack(anchor=tk.W, pady=(0, 4))

        live_frame = ttk.Frame(ctrl_frame)
        live_frame.pack(fill=tk.X, pady=(0, 6))
        self.lbl_live_rpm = ttk.Label(
            live_frame, text="Live RPM: 0.0 (SP: 0)",
            font=("Consolas", 9, "bold"), foreground="#0b3c8c"
        )
        self.lbl_live_rpm.pack(side=tk.LEFT)
        self.lbl_live_pwm = ttk.Label(
            live_frame, text="Live PWM: 0",
            font=("Consolas", 9, "bold"), foreground="#146c2e"
        )
        self.lbl_live_pwm.pack(side=tk.RIGHT)

        # 1. Mode Kontroler
        grp_mode = ttk.LabelFrame(ctrl_frame, text="1. Mode Kontroler (Sesuai pid.ino)", padding=6)
        grp_mode.pack(fill=tk.X, pady=(0, 7))
        row_m1 = ttk.Frame(grp_mode)
        row_m1.pack(fill=tk.X, pady=(0, 3))
        ttk.Button(row_m1, text="1: P", command=lambda: self._send_cmd("M1")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(row_m1, text="2: PI", command=lambda: self._send_cmd("M2")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(row_m1, text="3: PD", command=lambda: self._send_cmd("M3")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        row_m2 = ttk.Frame(grp_mode)
        row_m2.pack(fill=tk.X)
        ttk.Button(row_m2, text="4: PID", command=lambda: self._send_cmd("M4")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(row_m2, text="5: Manual", command=lambda: self._send_cmd("M5")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        # 2. Setpoint
        grp_sp = ttk.LabelFrame(ctrl_frame, text="2. Setpoint Kecepatan (RPM)", padding=6)
        grp_sp.pack(fill=tk.X, pady=(0, 7))

        row_sp1 = ttk.Frame(grp_sp)
        row_sp1.pack(fill=tk.X, pady=(0, 4))
        for val in [0, 150, 250, 350]:
            ttk.Button(row_sp1, text=f"{val}", command=lambda v=val: self._send_cmd(f"S{v}")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        row_sp2 = ttk.Frame(grp_sp)
        row_sp2.pack(fill=tk.X)
        self.entry_sp = ttk.Entry(row_sp2, width=10)
        self.entry_sp.insert(0, "250")
        self.entry_sp.pack(side=tk.LEFT, padx=(2, 4))
        ttk.Button(row_sp2, text="Set RPM", command=self._apply_custom_sp).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        # 3. Gangguan Beban Program
        grp_dist = ttk.LabelFrame(ctrl_frame, text="3. Gangguan Internal Program", padding=6)
        grp_dist.pack(fill=tk.X, pady=(0, 7))

        row_d1 = ttk.Frame(grp_dist)
        row_d1.pack(fill=tk.X, pady=(0, 3))
        ttk.Button(row_d1, text="Step D-60", command=lambda: self._send_cmd("D-60")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(row_d1, text="Step D-100", command=lambda: self._send_cmd("D-100")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(row_d1, text="Lepas (D0)", command=lambda: self._send_cmd("D0")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        row_d2 = ttk.Frame(grp_dist)
        row_d2.pack(fill=tk.X)
        ttk.Button(row_d2, text="Pulse DP-80 (2s)", command=lambda: self._send_cmd("DP-80,2000")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(row_d2, text="Pulse DP-100 (2s)", command=lambda: self._send_cmd("DP-100,2000")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        # 4. Tuning, Reset ZN & SIMC
        grp_tun = ttk.LabelFrame(ctrl_frame, text="4. Tuning, Reset ZN & SIMC", padding=6)
        grp_tun.pack(fill=tk.X, pady=(0, 7))

        kp_def, ki_def, kd_def = hitung_zn_dari_fopdt("4")
        grid_tun = ttk.Frame(grp_tun)
        grid_tun.pack(fill=tk.X, pady=(0, 5))

        ttk.Label(grid_tun, text="Kp:").grid(row=0, column=0, padx=2)
        self.entry_kp = ttk.Entry(grid_tun, width=7)
        self.entry_kp.insert(0, str(kp_def))
        self.entry_kp.grid(row=0, column=1, padx=2)

        ttk.Label(grid_tun, text="Ki:").grid(row=0, column=2, padx=2)
        self.entry_ki = ttk.Entry(grid_tun, width=7)
        self.entry_ki.insert(0, str(ki_def))
        self.entry_ki.grid(row=0, column=3, padx=2)

        ttk.Label(grid_tun, text="Kd:").grid(row=0, column=4, padx=2)
        self.entry_kd = ttk.Entry(grid_tun, width=8)
        self.entry_kd.insert(0, str(kd_def))
        self.entry_kd.grid(row=0, column=5, padx=2)

        ttk.Button(grp_tun, text="Terapkan Gain Manual (Mode 5)", command=self._apply_custom_gains).pack(fill=tk.X, pady=(0, 4))

        row_zn1 = ttk.Frame(grp_tun)
        row_zn1.pack(fill=tk.X, pady=(0, 2))
        ttk.Button(row_zn1, text="Reset ZN P", command=lambda: self._reset_zn("1")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(row_zn1, text="Reset ZN PI", command=lambda: self._reset_zn("2")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(row_zn1, text="Reset ZN PD", command=lambda: self._reset_zn("3")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        row_zn2 = ttk.Frame(grp_tun)
        row_zn2.pack(fill=tk.X)
        ttk.Button(row_zn2, text="Reset ZN PID", command=lambda: self._reset_zn("4")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(row_zn2, text="SIMC (τc=0.025s)", command=lambda: self._apply_simc(0.025)).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
        ttk.Button(row_zn2, text="Reset Manual", command=lambda: self._reset_zn("5")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)

        # 5. Clear & Save CSV
        grp_act = ttk.LabelFrame(ctrl_frame, text="5. Log & Penyimpanan Otomatis", padding=6)
        grp_act.pack(fill=tk.X, pady=(0, 7))

        row_act1 = ttk.Frame(grp_act)
        row_act1.pack(fill=tk.X)
        ttk.Button(row_act1, text="Clear Log", command=self._clear_data).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(row_act1, text="Save Data & Event (CSV)", command=self._save_data).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        # Ringkasan Event Otomatis
        grp_res = ttk.LabelFrame(ctrl_frame, text="Log Perhitungan Event Otomatis", padding=6)
        grp_res.pack(fill=tk.BOTH, expand=True)
        self.txt_metrics = tk.Text(grp_res, height=11, width=38, font=("Consolas", 8), wrap=tk.NONE)
        self.txt_metrics.pack(fill=tk.BOTH, expand=True)

        # --- PANEL KANAN: GRAFIK REAL-TIME ---
        plot_frame = ttk.LabelFrame(main_frame, text="Grafik Respon Real-Time (Arduino Uno)", padding=6)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        plt.style.use("seaborn-v0_8-whitegrid")
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(8.8, 6.8), sharex=True)

        self.line_sp, = self.ax1.plot([], [], "r--", linewidth=1.8, label="Setpoint (RPM)")
        self.line_rpm, = self.ax1.plot([], [], "b-", linewidth=1.5, label="Kecepatan Aktual (Filtered RPM)")
        self.ax1.set_ylabel("Kecepatan (RPM)", fontsize=10, fontweight="bold")
        self.ax1.set_ylim(-20, 650)
        self.ax1.legend(loc="upper right")
        self.ax1.set_title("Respons Kecepatan Motor DC & Sinyal Aktuasi PWM", fontsize=11, fontweight="bold")

        self.line_pwm, = self.ax2.plot([], [], "g-", linewidth=1.5, label="Sinyal Aktuasi PWM")
        self.line_dist, = self.ax2.plot([], [], "m:", linewidth=1.6, label="Gangguan Beban (PWM)")
        self.ax2.set_ylabel("Nilai PWM (0 - 255)", fontsize=10, fontweight="bold")
        self.ax2.set_xlabel("Waktu (detik)", fontsize=10, fontweight="bold")
        self.ax2.set_ylim(-120, 270)
        self.ax2.legend(loc="upper right")

        self.fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _reset_zn(self, mode="4"):
        kp, ki, kd = hitung_zn_dari_fopdt(mode)
        for entry, val in [(self.entry_kp, kp), (self.entry_ki, ki), (self.entry_kd, kd)]:
            entry.delete(0, tk.END)
            entry.insert(0, str(val))

        if str(mode) == "5":
            self._send_cmd(f"K{kp},{ki},{kd}", custom_label="5:MANUAL")
        else:
            self._send_cmd(f"M{mode}")
        self.lbl_status.config(text=f"Reset Mode {mode}: Kp={kp}, Ki={ki}, Kd={kd}")

    def _apply_simc(self, tau_c=0.025):
        kp, ki, kd = hitung_simc_dari_fopdt(tau_c=tau_c, pakai_derivatif=True)
        for entry, val in [(self.entry_kp, kp), (self.entry_ki, ki), (self.entry_kd, kd)]:
            entry.delete(0, tk.END)
            entry.insert(0, str(val))

        self._send_cmd(f"K{kp},{ki},{kd}", custom_label=f"5:SIMC(tc={tau_c})")
        self.lbl_status.config(text=f"SIMC (tc={tau_c}s): Kp={kp}, Ki={ki}, Kd={kd}")

    def _apply_custom_sp(self):
        try:
            val = float(self.entry_sp.get().strip())
            self._send_cmd(f"S{val}")
        except ValueError:
            messagebox.showwarning("Input Tidak Valid", "Masukkan angka Setpoint RPM yang valid.")

    def _apply_custom_gains(self):
        try:
            kp = float(self.entry_kp.get().strip())
            ki = float(self.entry_ki.get().strip())
            kd = float(self.entry_kd.get().strip())
            self._send_cmd(f"K{kp},{ki},{kd}", custom_label="5:MANUAL")
        except ValueError:
            messagebox.showwarning("Input Tidak Valid", "Masukkan nilai Kp, Ki, dan Kd berupa angka.")

    def _clear_data(self):
        self.full_log.clear()
        self.event_records.clear()
        self.time_buf.clear()
        self.sp_buf.clear()
        self.rpm_buf.clear()
        self.pwm_buf.clear()
        self.dist_buf.clear()

        self.last_checked_idx = -1
        self.last_sp_val = None
        self.active_step_start_idx = None
        self.step_evaluated = False
        self.last_dist_val = 0.0
        self.active_prog_dist_start_idx = None
        self.prog_dist_evaluated = False
        self.phys_dist_armed = True
        self.phys_cooldown_until_idx = 0
        self.pending_phys_starts.clear()

        self.txt_metrics.delete("1.0", tk.END)
        self.lbl_live_rpm.config(text="Live RPM: 0.0 (SP: 0)")
        self.lbl_live_pwm.config(text="Live PWM: 0")
        self.lbl_status.config(text="Buffer data & event telah dibersihkan.")

    def _append_event_text(self, text):
        self.txt_metrics.insert(tk.END, text)
        self.txt_metrics.see(tk.END)

    def _eval_step_window(self, start_idx, end_idx):
        segmen = self.full_log[start_idx:end_idx]
        if len(segmen) < 30:
            return None

        arr = np.array(segmen)
        t_rel = arr[:, 0] - arr[0, 0]
        y = arr[:, 2]
        pwm = arr[:, 3]
        y_target = float(arr[0, 1])
        y_init = float(self.full_log[start_idx - 1][2]) if start_idx > 0 else 0.0
        delta_y = y_target - y_init

        if abs(delta_y) < 10.0:
            return None

        stable_mask = t_rel >= 2.0
        if np.sum(stable_mask) >= 10:
            y_ss = float(np.mean(y[stable_mask]))
            pwm_ss = float(np.mean(pwm[stable_mask]))
        else:
            n_ss = max(5, int(0.25 * len(segmen)))
            y_ss = float(np.mean(y[-n_ss:]))
            pwm_ss = float(np.mean(pwm[-n_ss:]))

        ess = y_target - y_ss
        arah = 1.0 if delta_y > 0 else -1.0
        y_norm = (y - y_init) * arah
        target_norm = abs(delta_y)
        ss_norm = abs(y_ss - y_init)

        # Rise Time (10% - 90%): gunakan ref_norm agar kontroler P (ber-offset) tetap menghasilkan angka valid
        ref_norm = target_norm if np.max(y_norm) >= 0.9 * target_norm else max(ss_norm, 1.0)
        idx_10 = np.where(y_norm >= 0.1 * ref_norm)[0]
        idx_90 = np.where(y_norm >= 0.9 * ref_norm)[0]
        if len(idx_10) > 0 and len(idx_90) > 0 and idx_90[0] >= idx_10[0]:
            tr = round(float(t_rel[idx_90[0]] - t_rel[idx_10[0]]), 3)
        else:
            tr = 0.0

        y_peak_norm = float(np.max(y_norm))
        os_pct = round(float(((y_peak_norm - target_norm) / target_norm) * 100.0), 2) if y_peak_norm > target_norm else 0.0

        # Settling Time (ts) dijamin selalu menghasilkan angka detik (tidak pernah NaN)
        tol_band = max(5.0, 0.03 * abs(delta_y))
        ts = hitung_settling_time_valid(t_rel, y, y_ss, tol_band, hold_samples=15)

        rec = {
            "Event": "STEP",
            "Mode": self.current_mode_label,
            "Detail": f"{int(round(y_init))}->{int(round(y_target))} RPM",
            "tr_s": tr,
            "ts_s": ts,
            "OS_pct": os_pct,
            "ess_RPM": round(ess, 2),
            "SS_PWM": round(pwm_ss, 2),
        }
        self._append_event_text(
            f"[STEP {rec['Mode']}] {rec['Detail']}\n"
            f"  tr={rec['tr_s']}s | ts={rec['ts_s']}s | %OS={rec['OS_pct']}%\n"
            f"  ess={rec['ess_RPM']} RPM | SS_PWM={rec['SS_PWM']}\n"
            f"----------------------------------------\n"
        )
        return rec

    def _eval_disturbance_window(self, start_idx, end_idx, kind_label, dist_pwm_val=0.0):
        segmen = self.full_log[start_idx:end_idx]
        if len(segmen) < 25:
            return None

        arr = np.array(segmen)
        t_rel = arr[:, 0] - arr[0, 0]
        sp_val = float(arr[0, 1])
        y = arr[:, 2]
        pwm = arr[:, 3]

        y_pre = float(np.mean([row[2] for row in self.full_log[max(0, start_idx - 5):start_idx]])) if start_idx > 0 else sp_val
        y_min = float(np.min(y))
        peak_drop = round(max(0.0, y_pre - y_min), 2)
        pwm_peak = round(float(np.max(pwm)), 1)

        tol = max(5.0, 0.03 * abs(sp_val))
        t_rec = hitung_settling_time_valid(t_rel, y, sp_val, tol, hold_samples=15)

        detail = f"D={dist_pwm_val:.0f} (SP={sp_val:.0f})" if kind_label == "DIST-PROG" else f"Gesekan/Beban (SP={sp_val:.0f})"
        rec = {
            "Event": kind_label,
            "Mode": self.current_mode_label,
            "Detail": detail,
            "Peak_Drop_RPM": peak_drop,
            "t_rec_s": t_rec,
            "PWM_Max": pwm_peak,
        }
        self._append_event_text(
            f"[{kind_label} {rec['Mode']}] {detail}\n"
            f"  Peak Drop={peak_drop} RPM | t_rec={t_rec}s | PWM Max={pwm_peak}\n"
            f"----------------------------------------\n"
        )
        return rec

    def _process_new_events(self):
        total = len(self.full_log)
        if total <= self.last_checked_idx + 1:
            return

        for idx in range(self.last_checked_idx + 1, total):
            _, sp, rpm, _, dist = self.full_log[idx]

            # 1. Deteksi perubahan Setpoint (STEP)
            if self.last_sp_val is None or abs(sp - self.last_sp_val) > 0.01:
                if self.active_step_start_idx is not None and not self.step_evaluated:
                    rec = self._eval_step_window(self.active_step_start_idx, idx)
                    if rec:
                        self.event_records.append(rec)

                self.last_sp_val = sp
                self.active_step_start_idx = idx
                self.step_evaluated = False
                self.phys_dist_armed = False
                self.phys_cooldown_until_idx = idx + 120

            # 2. Deteksi Gangguan Internal Program
            if abs(dist) > 0.01 and abs(self.last_dist_val) <= 0.01:
                self.active_prog_dist_start_idx = idx
                self.prog_dist_evaluated = False
                self.phys_dist_armed = False

            if abs(dist) <= 0.01 and abs(self.last_dist_val) > 0.01:
                self.phys_cooldown_until_idx = idx + 100

            self.last_dist_val = dist

            # 3. Deteksi Gangguan Fisik / Gesekan Tangan
            if idx >= self.phys_cooldown_until_idx:
                if not self.phys_dist_armed and sp > 20.0 and abs(dist) <= 0.01:
                    if abs(rpm - sp) <= 0.05 * sp:
                        self.phys_dist_armed = True

                if self.phys_dist_armed and sp > 20.0 and abs(dist) <= 0.01:
                    drop_threshold = max(20.0, 0.12 * sp)
                    if (sp - rpm) >= drop_threshold:
                        self.phys_dist_armed = False
                        self.phys_cooldown_until_idx = idx + 350
                        self.pending_phys_starts.append(idx)

        self.last_checked_idx = total - 1
        latest_idx = total - 1

        if (
            self.active_step_start_idx is not None
            and not self.step_evaluated
            and (latest_idx - self.active_step_start_idx) >= 400
        ):
            end_i = min(total, self.active_step_start_idx + 800)
            rec = self._eval_step_window(self.active_step_start_idx, end_i)
            if rec:
                self.event_records.append(rec)
            self.step_evaluated = True

        if (
            self.active_prog_dist_start_idx is not None
            and not self.prog_dist_evaluated
            and (latest_idx - self.active_prog_dist_start_idx) >= 350
        ):
            end_i = min(total, self.active_prog_dist_start_idx + 800)
            rec = self._eval_disturbance_window(
                self.active_prog_dist_start_idx,
                end_i,
                "DIST-PROG",
                dist_pwm_val=self.full_log[self.active_prog_dist_start_idx][4]
            )
            if rec:
                self.event_records.append(rec)
            self.prog_dist_evaluated = True

        still_pending = []
        for s_idx in self.pending_phys_starts:
            if (latest_idx - s_idx) >= 350:
                end_i = min(total, s_idx + 350)
                rec = self._eval_disturbance_window(s_idx, end_i, "DIST-FISIK", dist_pwm_val=0.0)
                if rec:
                    self.event_records.append(rec)
            else:
                still_pending.append(s_idx)
        self.pending_phys_starts = still_pending

    def _save_data(self):
        if not self.full_log:
            messagebox.showinfo("Info", "Belum ada data untuk disimpan.")
            return

        ts_now = int(time.time())
        mode_tag = self.current_mode_label.replace(":", "_").replace("(", "").replace(")", "").replace("=", "")
        df = pd.DataFrame(
            self.full_log,
            columns=["Time_s", "Setpoint_RPM", "Measured_RPM", "PWM_Output", "Disturbance_PWM"]
        )
        raw_name = f"log_data_{mode_tag}_{ts_now}.csv"
        df.to_csv(raw_name, index=False)

        msg = f"Data mentah disimpan ke:\n{raw_name}"
        if self.event_records:
            ev_name = f"event_otomatis_{mode_tag}_{ts_now}.csv"
            pd.DataFrame(self.event_records).to_csv(ev_name, index=False)
            msg += f"\nLog event otomatis disimpan ke:\n{ev_name}"

        messagebox.showinfo("Berhasil Menyimpan", msg)

    def _serial_reader(self):
        while self.is_running:
            if self.ser and self.ser.is_open:
                try:
                    line = self.ser.readline().decode("utf-8", errors="ignore").strip()
                    if line:
                        parts = line.split(",")
                        if len(parts) == 5:
                            t, sp, rpm, pwm, dist = map(float, parts)
                            self.time_buf.append(t)
                            self.sp_buf.append(sp)
                            self.rpm_buf.append(rpm)
                            self.pwm_buf.append(pwm)
                            self.dist_buf.append(dist)
                            self.full_log.append([t, sp, rpm, pwm, dist])
                except ValueError:
                    pass
                except Exception:
                    break
            else:
                time.sleep(0.1)

    def _update_loop(self):
        if not self.is_running:
            return

        if len(self.time_buf) > 5:
            t_arr = np.array(self.time_buf)
            sp_arr = np.array(self.sp_buf)
            rpm_arr = np.array(self.rpm_buf)
            pwm_arr = np.array(self.pwm_buf)
            dist_arr = np.array(self.dist_buf)

            self.line_sp.set_data(t_arr, sp_arr)
            self.line_rpm.set_data(t_arr, rpm_arr)
            self.line_pwm.set_data(t_arr, pwm_arr)
            self.line_dist.set_data(t_arr, dist_arr)

            self.lbl_live_rpm.config(text=f"Live RPM: {rpm_arr[-1]:.1f} (SP: {sp_arr[-1]:.0f})")
            self.lbl_live_pwm.config(text=f"Live PWM: {pwm_arr[-1]:.0f}")

            self.ax1.set_xlim(t_arr[0], max(t_arr[-1], t_arr[0] + 2.0))
            self.canvas.draw_idle()

        self._process_new_events()
        self.root.after(100, self._update_loop)

    def _on_close(self):
        self.is_running = False
        if self.ser and self.ser.is_open:
            try:
                self.ser.close()
            except Exception:
                pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = PIDLabGUI(root)
    root.mainloop()