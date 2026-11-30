import tkinter as tk
from tkinter import ttk, messagebox
import serial
import serial.tools.list_ports
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from threading import Thread
import queue
import time

class FastControlGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("GUI Praktikum Kendali Digital - Analisis & Close-Up Siklus")
        self.root.geometry("1200x750")

        self.serial_conn = None
        self.is_running = False
        self.data_queue = queue.Queue()
        self.current_t = 0.0  
        
        # Variabel pelacak Fall Time
        self.in_falling = False
        self.peak_time = 0.0
        self.fall_duration_val = 0.0

        # --- PANEL KONTROL & METRIK (KIRI) ---
        left_frame = ttk.Frame(root)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        # 1. Sub-Panel Pengaturan
        control_frame = ttk.LabelFrame(left_frame, text=" Pengaturan & Koneksi ", padding=12)
        control_frame.pack(fill=tk.X, pady=5)

        ttk.Label(control_frame, text="Pilih Port COM:").pack(anchor=tk.W, pady=2)
        self.port_combo = ttk.Combobox(control_frame, values=self.get_serial_ports(), width=18)
        self.port_combo.pack(anchor=tk.W, pady=5)
        ports = self.get_serial_ports()
        if ports: self.port_combo.current(0)

        self.btn_connect = ttk.Button(control_frame, text="Hubungkan", command=self.toggle_connection)
        self.btn_connect.pack(anchor=tk.W, pady=8, fill=tk.X)

        ttk.Separator(control_frame, orient='horizontal').pack(fill=tk.X, pady=10)

        ttk.Label(control_frame, text="Setpoint RPM:").pack(anchor=tk.W, pady=2)
        self.entry_setpoint = ttk.Entry(control_frame, width=20)
        self.entry_setpoint.insert(0, "120")
        self.entry_setpoint.pack(anchor=tk.W, pady=5)
        
        btn_send = ttk.Button(control_frame, text="Kirim Setpoint", command=self.send_setpoint)
        btn_send.pack(anchor=tk.W, pady=5, fill=tk.X)

        # 2. Sub-Panel Metrik Real-Time
        metric_frame = ttk.LabelFrame(left_frame, text=" Analisis Nilai Real-Time ", padding=12)
        metric_frame.pack(fill=tk.X, pady=10)

        self.lbl_peak = ttk.Label(metric_frame, text="Peak RPM            : 0.00", font=("Consolas", 10))
        self.lbl_peak.pack(anchor=tk.W, pady=3)
        
        self.lbl_min = ttk.Label(metric_frame, text="Min RPM             : 0.00", font=("Consolas", 10))
        self.lbl_min.pack(anchor=tk.W, pady=3)
        
        self.lbl_amp = ttk.Label(metric_frame, text="Amplitudo (P-Min)   : 0.00", font=("Consolas", 10))
        self.lbl_amp.pack(anchor=tk.W, pady=3)
        
        self.lbl_period = ttk.Label(metric_frame, text="Periode Siklus      : 0.00 s", font=("Consolas", 10, "bold"), foreground="blue")
        self.lbl_period.pack(anchor=tk.W, pady=3)
        
        self.lbl_fall = ttk.Label(metric_frame, text="Durasi Turun (Fall) : 0.000 s", font=("Consolas", 10, "bold"), foreground="green")
        self.lbl_fall.pack(anchor=tk.W, pady=3)

        # --- PANEL GRAFIK DUA SUBPLOT (KANAN) ---
        plot_frame = ttk.Frame(root)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Membuat 2 subplot (Atas: Global, Bawah: Close-Up / Zoom Siklus)
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(7, 7), dpi=100)
        
        self.x_data, self.setpoint_data, self.rpm_data = [], [], []
        
        # Plot Atas (Global Trend)
        self.line_setpoint, = self.ax1.plot([], [], label='Setpoint', color='blue', linestyle='--')
        self.line_rpm, = self.ax1.plot([], [], label='Actual RPM (Global)', color='orange')
        self.ax1.set_title("Grafik Tren Keseluruhan (Real-Time)")
        self.ax1.set_ylabel("Kecepatan (RPM)")
        self.ax1.legend(loc="upper right")
        self.ax1.grid(True)

        # Plot Bawah (Close-Up Zoom 1-2 Siklus Terakhir)
        self.line_zoom_sp, = self.ax2.plot([], [], label='Setpoint', color='blue', linestyle='--')
        self.line_zoom_rpm, = self.ax2.plot([], [], label='Close-Up (Siklus Terakhir)', color='green', linewidth=2)
        self.ax2.set_title("Close-Up Sinyal (Fokus Waktu Turun / Fall Time)")
        self.ax2.set_xlabel("Waktu (detik)")
        self.ax2.set_ylabel("RPM")
        self.ax2.legend(loc="upper right")
        self.ax2.grid(True)

        self.fig.tight_layout()

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.root.after(100, self.process_queue_data)

    def get_serial_ports(self):
        return [port.device for port in serial.tools.list_ports.comports()]

    def toggle_connection(self):
        if not self.is_running:
            port = self.port_combo.get()
            try:
                self.serial_conn = serial.Serial(port, 115200, timeout=0.1)
                self.is_running = True
                self.current_t = 0.0 
                self.x_data.clear()
                self.setpoint_data.clear()
                self.rpm_data.clear()
                
                self.btn_connect.config(text="Putuskan")
                
                self.thread = Thread(target=self.read_serial_worker, daemon=True)
                self.thread.start()
            except Exception as e:
                messagebox.showerror("Error", f"Gagal terhubung: {e}")
        else:
            self.is_running = False
            if self.serial_conn and self.serial_conn.is_open:
                self.serial_conn.close()
            self.btn_connect.config(text="Hubungkan")

    def read_serial_worker(self):
        while self.is_running:
            if self.serial_conn and self.serial_conn.in_waiting > 0:
                try:
                    line = self.serial_conn.readline().decode('utf-8', errors='ignore').strip()
                    parts = line.split(',')
                    if len(parts) >= 2:
                        sp_val = float(parts[0].split(':')[1] if ':' in parts[0] else parts[0])
                        rpm_val = float(parts[1].split(':')[1] if ':' in parts[1] else parts[1])
                        self.data_queue.put((sp_val, rpm_val))
                except Exception:
                    pass
            else:
                time.sleep(0.01)

    def process_queue_data(self):
        updated = False

        while not self.data_queue.empty():
            sp, rpm = self.data_queue.get()
            self.current_t += 0.02  
            
            self.x_data.append(self.current_t)
            self.setpoint_data.append(sp)
            self.rpm_data.append(rpm)
            
            if len(self.x_data) > 150:
                self.x_data.pop(0)
                self.setpoint_data.pop(0)
                self.rpm_data.pop(0)
            updated = True

        if updated:
            if len(self.rpm_data) > 10:
                recent_rpm = self.rpm_data[-100:] if len(self.rpm_data) >= 100 else self.rpm_data
                peak_val = max(recent_rpm)
                min_val = min(recent_rpm)
                amp_val = peak_val - min_val

                # 1. Deteksi Periode Siklus
                peaks_t = []
                for i in range(1, len(self.rpm_data) - 1):
                    if self.rpm_data[i] > self.rpm_data[i-1] and self.rpm_data[i] >= self.rpm_data[i+1]:
                        if self.rpm_data[i] > (min_val + 0.7 * amp_val):  
                            peaks_t.append(self.x_data[i])

                period_val = 0.0
                if len(peaks_t) >= 2:
                    period_val = peaks_t[-1] - peaks_t[-2]

                # 2. Deteksi Fall Time
                if len(self.rpm_data) >= 3:
                    curr = self.rpm_data[-1]
                    prev = self.rpm_data[-2]
                    prev2 = self.rpm_data[-3]

                    if prev > curr and prev >= prev2 and prev >= (peak_val - 10):
                        self.peak_time = self.x_data[-2]
                        self.in_falling = True

                    if self.in_falling and prev < curr and prev <= (min_val + 15):
                        min_time = self.x_data[-2]
                        if min_time > self.peak_time:
                            self.fall_duration_val = min_time - self.peak_time
                        self.in_falling = False

                # Update Label GUI
                self.lbl_peak.config(text=f"Peak RPM            : {peak_val:.2f}")
                self.lbl_min.config(text=f"Min RPM             : {min_val:.2f}")
                self.lbl_amp.config(text=f"Amplitudo (P-Min)   : {amp_val:.2f}")
                self.lbl_period.config(text=f"Periode Siklus      : {period_val:.2f} s")
                self.lbl_fall.config(text=f"Durasi Turun (Fall) : {self.fall_duration_val:.3f} s")

            # --- UPDATE PLOT ATAS (Global) ---
            self.line_setpoint.set_data(self.x_data, self.setpoint_data)
            self.line_rpm.set_data(self.x_data, self.rpm_data)
            self.ax1.relim()
            self.ax1.autoscale_view()

            # --- UPDATE PLOT BAWAH (Close-Up 30 Titik / ~0.6 Detik Terakhir) ---
            zoom_limit = 35
            zoom_x = self.x_data[-zoom_limit:] if len(self.x_data) >= zoom_limit else self.x_data
            zoom_rpm = self.rpm_data[-zoom_limit:] if len(self.rpm_data) >= zoom_limit else self.rpm_data
            zoom_sp = self.setpoint_data[-zoom_limit:] if len(self.setpoint_data) >= zoom_limit else self.setpoint_data

            self.line_zoom_sp.set_data(zoom_x, zoom_sp)
            self.line_zoom_rpm.set_data(zoom_x, zoom_rpm)
            self.ax2.relim()
            self.ax2.autoscale_view()

            self.canvas.draw_idle()

        self.root.after(100, self.process_queue_data)

    def send_setpoint(self):
        if self.serial_conn and self.serial_conn.is_open:
            val = self.entry_setpoint.get()
            self.serial_conn.write(f"{val}\n".encode('utf-8'))

if __name__ == "__main__":
    root = tk.Tk()
    app = FastControlGUI(root)
    root.mainloop()