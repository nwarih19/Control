"""
Aplikasi Desktop Tkinter Real-Time PID Position Control Monitor
Mata Kuliah: Sistem Kendali Digital
Fitur: Pilihan Mode Kontroler (P, PI, PD, PID, MANUAL), Sinkronisasi Ziegler-Nichols Loop Terbuka,
       Input Gain Manual (Kp, Ki, Kd), Dynamic Setpoint, Step Metrics, Discrete Time (Ts = 0.01s),
       Sliding Rolling X-Axis, Auto-Start from t=0, Anti-Lag.
"""

import sys
import time
import tkinter as tk
from tkinter import messagebox, ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import serial

# --- KONFIGURASI PORT ---
DEFAULT_PORT = 'COM12'
BAUD_RATE = 115200


class PIDMonitorApp:

  def __init__(self, root):
    self.root = root
    self.root.title(
        'Sistem Kendali Digital - Real-Time PID Position Control Monitor (Z-N Open-Loop)'
    )
    self.root.geometry('1180x810')
    self.root.configure(bg='#EDF2F7')

    self.ser = None
    self.is_running = False

    # Parameter Waktu Sampling Diskrit & Kapasitas Buffer Data
    self.TS = 0.01  # Sesuai waktu pensampelan Arduino (10 ms)
    self.sample_index = 0
    self.MAX_LEN = 3000
    self.time_buffer = []
    self.setpoint_buffer = []
    self.angle_buffer = []
    self.pwm_buffer = []
    self.warmup_count = 0

    # Pelacakan Sinkronisasi Mode & Gain Aktif dari Arduino
    self.active_mode_str = None
    self.active_gains = None

    # Variabel Pelacakan Metrik Step Response
    self.step_start_time = None
    self.step_start_angle = 0.0
    self.step_target_angle = None
    self.step_t_list = []
    self.step_y_list = []

    self.create_widgets()

  def create_widgets(self):
    # Header Frame
    header_frame = tk.Frame(self.root, bg='#2B6CB0', height=52)
    header_frame.pack(fill=tk.X, side=tk.TOP)

    title_label = tk.Label(
        header_frame,
        text='REAL-TIME CLOSED-LOOP POSITION CONTROL MONITOR',
        bg='#2B6CB0',
        fg='white',
        font=('Arial', 14, 'bold'),
    )
    title_label.pack(pady=11)

    # --- BARIS KONTROL 1: KONEKSI, TARGET SUDUT & RESET METRIK ---
    control_frame1 = tk.Frame(self.root, bg='#CBD5E0', height=48)
    control_frame1.pack(fill=tk.X, padx=15, pady=(8, 3))

    tk.Label(
        control_frame1,
        text='Port COM:',
        bg='#CBD5E0',
        font=('Arial', 10, 'bold'),
    ).pack(side=tk.LEFT, padx=5)
    self.port_entry = ttk.Entry(control_frame1, width=10)
    self.port_entry.insert(0, DEFAULT_PORT)
    self.port_entry.pack(side=tk.LEFT, padx=4)

    self.btn_connect = ttk.Button(
        control_frame1, text='Mulai Monitoring', command=self.toggle_connection
    )
    self.btn_connect.pack(side=tk.LEFT, padx=8)

    tk.Label(
        control_frame1,
        text='Target Sudut (°):',
        bg='#CBD5E0',
        font=('Arial', 10, 'bold'),
    ).pack(side=tk.LEFT, padx=(12, 4))
    self.target_entry = ttk.Entry(control_frame1, width=8)
    self.target_entry.insert(0, '90.0')
    self.target_entry.pack(side=tk.LEFT, padx=4)
    self.target_entry.bind('<Return>', lambda event: self.send_target())

    self.btn_set_target = ttk.Button(
        control_frame1, text='Kirim Target', command=self.send_target
    )
    self.btn_set_target.pack(side=tk.LEFT, padx=4)

    self.btn_reset_metrics = ttk.Button(
        control_frame1, text='Reset Metrik', command=self.reset_step_metrics
    )
    self.btn_reset_metrics.pack(side=tk.LEFT, padx=6)

    self.status_label = tk.Label(
        control_frame1,
        text='Status: Terputus',
        bg='#CBD5E0',
        fg='#C53030',
        font=('Arial', 10, 'bold'),
    )
    self.status_label.pack(side=tk.RIGHT, padx=12)

    # --- BARIS KONTROL 2: PILIHAN MODE KONTROLER & PENGATURAN GAIN MANUAL ---
    control_frame2 = tk.Frame(self.root, bg='#E2E8F0', height=48)
    control_frame2.pack(fill=tk.X, padx=15, pady=(2, 5))

    tk.Label(
        control_frame2,
        text='Model Kontroler:',
        bg='#E2E8F0',
        font=('Arial', 10, 'bold'),
    ).pack(side=tk.LEFT, padx=5)

    self.mode_var = tk.StringVar(value='PID')
    self.mode_combo = ttk.Combobox(
        control_frame2,
        textvariable=self.mode_var,
        values=['P', 'PI', 'PD', 'PID', 'MANUAL'],
        state='readonly',
        width=9,
    )
    self.mode_combo.pack(side=tk.LEFT, padx=4)
    self.mode_combo.bind('<<ComboboxSelected>>', self.on_mode_selected)

    tk.Label(
        control_frame2, text='Kp:', bg='#E2E8F0', font=('Arial', 10, 'bold')
    ).pack(side=tk.LEFT, padx=(12, 2))
    self.kp_entry = ttk.Entry(control_frame2, width=8)
    self.kp_entry.insert(0, '1.4166')
    self.kp_entry.pack(side=tk.LEFT, padx=2)

    tk.Label(
        control_frame2, text='Ki:', bg='#E2E8F0', font=('Arial', 10, 'bold')
    ).pack(side=tk.LEFT, padx=(8, 2))
    self.ki_entry = ttk.Entry(control_frame2, width=8)
    self.ki_entry.insert(0, '70.8301')
    self.ki_entry.pack(side=tk.LEFT, padx=2)

    tk.Label(
        control_frame2, text='Kd:', bg='#E2E8F0', font=('Arial', 10, 'bold')
    ).pack(side=tk.LEFT, padx=(8, 2))
    self.kd_entry = ttk.Entry(control_frame2, width=8)
    self.kd_entry.insert(0, '0.0071')
    self.kd_entry.pack(side=tk.LEFT, padx=2)

    self.btn_apply_manual = ttk.Button(
        control_frame2,
        text='Terapkan Gain Manual',
        command=self.send_manual_gains,
    )
    self.btn_apply_manual.pack(side=tk.LEFT, padx=10)

    self.active_param_label = tk.Label(
        control_frame2,
        text='Aktif [PID Z-N]: Kp=1.4166 | Ki=70.8301 | Kd=0.0071',
        bg='#E2E8F0',
        fg='#2B6CB0',
        font=('Arial', 9, 'bold'),
    )
    self.active_param_label.pack(side=tk.RIGHT, padx=10)

    # Baris Telemetri Real-Time & Metrik Step Response
    metrics_frame = tk.Frame(self.root, bg='#EDF2F7')
    metrics_frame.pack(fill=tk.X, padx=18, pady=(3, 4))

    self.telemetry_label = tk.Label(
        metrics_frame,
        text='Sudut: 0.00° | Target: 90.00° | Error: 0.00° | PWM: 0',
        bg='#EDF2F7',
        fg='#1A202C',
        font=('Arial', 10, 'bold'),
    )
    self.telemetry_label.pack(side=tk.LEFT)

    self.step_metrics_label = tk.Label(
        metrics_frame,
        text='Metrik Step: Overshoot = - % | Rise Time = - s | Settling Time = - s',
        bg='#EDF2F7',
        fg='#2F855A',
        font=('Arial', 10, 'bold'),
    )
    self.step_metrics_label.pack(side=tk.RIGHT)

    # Matplotlib Figure & Canvas Frame
    plot_frame = tk.Frame(self.root, bg='white')
    plot_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=(0, 10))

    self.fig, (self.ax1, self.ax2) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True
    )
    self.fig.patch.set_facecolor('#FFFFFF')

    # Inisialisasi Objek Garis
    (self.line_sp,) = self.ax1.plot(
        [],
        [],
        color='#E53E3E',
        linestyle='--',
        linewidth=2,
        label='Setpoint Sudut (°)',
    )
    (self.line_ang,) = self.ax1.plot(
        [],
        [],
        color='#3182CE',
        linestyle='-',
        linewidth=1.5,
        label='Sudut Aktual (°)',
    )
    self.ax1.set_ylabel('Posisi Sudut (°)', fontsize=10, fontweight='bold')
    self.ax1.set_title(
        'Respon Transien & Keadaan Tunak Kontrol Posisi Sudut',
        fontsize=11,
        fontweight='bold',
    )
    self.ax1.grid(True, linestyle=':', alpha=0.6)
    self.ax1.legend(loc='upper right')

    (self.line_pwm,) = self.ax2.plot(
        [],
        [],
        color='#38A169',
        linestyle='-',
        linewidth=1.2,
        label='PWM Output',
    )
    self.ax2.set_xlabel('Waktu (Detik)', fontsize=10, fontweight='bold')
    self.ax2.set_ylabel('PWM (-255 s.d 255)', fontsize=10, fontweight='bold')
    self.ax2.grid(True, linestyle=':', alpha=0.6)
    self.ax2.legend(loc='upper right')

    self.fig.tight_layout()

    # Embed Matplotlib ke Tkinter
    self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
    self.canvas.draw()
    self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

  def on_mode_selected(self, event=None):
    """Mengirim pilihan mode (P, PI, PD, PID, MANUAL) ke Arduino"""
    selected_mode = self.mode_var.get().strip().upper()
    if self.is_running and self.ser and self.ser.is_open:
      if selected_mode == 'MANUAL':
        self.send_manual_gains()
      else:
        cmd = f'MODE:{selected_mode}\n'
        self.ser.write(cmd.encode('utf-8'))
        self.reset_step_metrics()
        print(
            f'[INFO] Mengubah mode kontroler ke: {selected_mode} (Z-N Open-Loop)'
        )
    else:
      messagebox.showwarning(
          'Peringatan',
          'Harap hubungkan port COM (Mulai Monitoring) terlebih dahulu!',
      )

  def send_manual_gains(self):
    """Mengirim nilai Kp, Ki, Kd manual ke Arduino dan mengaktifkan mode MANUAL"""
    if self.is_running and self.ser and self.ser.is_open:
      try:
        kp_val = float(self.kp_entry.get().strip())
        ki_val = float(self.ki_entry.get().strip())
        kd_val = float(self.kd_entry.get().strip())
        self.mode_var.set('MANUAL')
        cmd = f'GAIN:{kp_val},{ki_val},{kd_val}\n'
        self.ser.write(cmd.encode('utf-8'))
        self.reset_step_metrics()
        print(
            f'[INFO] Mengirim Gain Manual -> Kp={kp_val}, Ki={ki_val}, Kd={kd_val}'
        )
      except ValueError:
        messagebox.showerror(
            'Format Salah', 'Masukkan nilai angka Kp, Ki, dan Kd yang valid!'
        )
    else:
      messagebox.showwarning(
          'Peringatan',
          'Harap hubungkan port COM (Mulai Monitoring) terlebih dahulu!',
      )

  def reset_step_metrics(self):
    """Mereset perekaman metrik step saat ini"""
    if len(self.time_buffer) > 0:
      self.step_start_time = self.time_buffer[-1]
      self.step_start_angle = self.angle_buffer[-1]
      self.step_target_angle = self.setpoint_buffer[-1]
      self.step_t_list = [0.0]
      self.step_y_list = [self.step_start_angle]
    else:
      self.step_start_time = None
      self.step_target_angle = None
      self.step_t_list.clear()
      self.step_y_list.clear()

    self.step_metrics_label.config(
        text='Metrik Step: Overshoot = - % | Rise Time = - s | Settling Time = - s'
    )

  def _interp_crossing(self, t_vec, y_vec, level):
    """Mencari waktu melintasi level target secara presisi menggunakan interpolasi linear"""
    idx = np.where(y_vec >= level)[0]
    if len(idx) == 0:
      return None
    i = idx[0]
    if i == 0 or y_vec[i] == y_vec[i - 1]:
      return float(t_vec[i])
    frac = (level - y_vec[i - 1]) / (y_vec[i] - y_vec[i - 1])
    return float(t_vec[i - 1] + frac * (t_vec[i] - t_vec[i - 1]))

  def compute_step_metrics(self):
    """Menghitung Overshoot (%), Rise Time Interpolasi (10%-90%), dan Settling Time (±2%)"""
    if self.step_target_angle is None or len(self.step_t_list) < 3:
      return

    delta = self.step_target_angle - self.step_start_angle
    if abs(delta) < 1.0:
      return

    t_arr = np.array(self.step_t_list)
    y_arr = np.array(self.step_y_list)
    direction = np.sign(delta)
    step_mag = abs(delta)

    # Normalisasi respons: 0.0 pada posisi awal, 1.0 pada target setpoint
    y_norm = (y_arr - self.step_start_angle) * direction / step_mag

    # 1. Overshoot (%)
    peak_norm = np.max(y_norm)
    overshoot_pct = max(0.0, (peak_norm - 1.0) * 100.0)

    # 2. Rise Time (10% -> 90%) dengan Interpolasi Linear
    t_10 = self._interp_crossing(t_arr, y_norm, 0.10)
    t_90 = self._interp_crossing(t_arr, y_norm, 0.90)

    if t_10 is not None and t_90 is not None and t_90 >= t_10:
      rise_time = t_90 - t_10
      rt_str = f'{rise_time:.3f} s'
    else:
      rt_str = '- s'

    # 3. Settling Time (Pita toleransi ±2% atau minimal ±1.8° untuk resolusi encoder)
    tol_norm = max(0.02, 1.8 / step_mag)
    outside_idx = np.where(np.abs(y_norm - 1.0) > tol_norm)[0]

    if len(outside_idx) == 0:
      ts_str = '0.00 s'
    else:
      last_outside = outside_idx[-1]
      if (
          last_outside < len(t_arr) - 1
          and (t_arr[-1] - t_arr[last_outside]) >= 0.4
      ):
        settling_time = t_arr[last_outside + 1]
        ts_str = f'{settling_time:.2f} s'
      else:
        ts_str = '- s'

    self.step_metrics_label.config(
        text=(
            f'Metrik Step: Overshoot = {overshoot_pct:.1f} % | '
            f'Rise Time = {rt_str} | Settling Time = {ts_str}'
        )
    )

  def toggle_connection(self):
    if not self.is_running:
      port = self.port_entry.get().strip()
      try:
        self.ser = serial.Serial(port, BAUD_RATE, timeout=0.01)
        time.sleep(2)
        self.ser.reset_input_buffer()
        self.is_running = True
        self.sample_index = 0
        self.warmup_count = 0
        self.active_mode_str = None
        self.active_gains = None
        self.time_buffer.clear()
        self.setpoint_buffer.clear()
        self.angle_buffer.clear()
        self.pwm_buffer.clear()

        self.step_start_time = None
        self.step_target_angle = None
        self.step_t_list.clear()
        self.step_y_list.clear()

        self.btn_connect.config(text='Hentikan Monitoring')
        self.status_label.config(
            text=f'Status: Terhubung ({port})', fg='#2F855A'
        )
        self.port_entry.config(state='disabled')
        self.step_metrics_label.config(
            text='Metrik Step: Overshoot = - % | Rise Time = - s | Settling Time = - s'
        )

        # Sinkronkan mode/gain terpilih saat koneksi dimulai
        selected_mode = self.mode_var.get().strip().upper()
        if selected_mode == 'MANUAL':
          self.send_manual_gains()
        else:
          self.ser.write(f'MODE:{selected_mode}\n'.encode('utf-8'))

        self.root.after(10, self.update_data)
      except Exception as e:
        messagebox.showerror(
            'Koneksi Gagal', f'Tidak dapat membuka port {port}\nError: {e}'
        )
    else:
      self.is_running = False
      if self.ser and self.ser.is_open:
        self.ser.close()
      self.btn_connect.config(text='Mulai Monitoring')
      self.status_label.config(text='Status: Terputus', fg='#C53030')
      self.port_entry.config(state='normal')

  def send_target(self):
    """Fungsi untuk mengirim nilai target sudut baru ke Arduino via Serial"""
    if self.is_running and self.ser and self.ser.is_open:
      try:
        target_val = float(self.target_entry.get().strip())
        command_str = f'TARGET:{target_val}\n'
        self.ser.write(command_str.encode('utf-8'))
        print(f'[INFO] Mengirim target sudut baru: {target_val}°')
      except ValueError:
        messagebox.showerror(
            'Format Salah', 'Masukkan nilai angka sudut yang valid!'
        )
    else:
      messagebox.showwarning(
          'Peringatan',
          'Harap hubungkan port COM (Mulai Monitoring) terlebih dahulu!',
      )

  def update_data(self):
    if not self.is_running:
      return

    try:
      if self.ser and self.ser.in_waiting > 0:
        while self.ser.in_waiting > 0:
          raw_line = self.ser.readline().decode('utf-8', errors='ignore').strip()
          tokens = raw_line.split(',')

          # Format CSV Arduino: Setpoint,SudutAktual,PWM,Mode,Kp,Ki,Kd
          if len(tokens) >= 3:
            try:
              sp = float(tokens[0])
              ang = float(tokens[1])
              pwm = float(tokens[2])

              if len(tokens) >= 7:
                mode_rx = tokens[3].strip().upper()
                kp_rx = float(tokens[4])
                ki_rx = float(tokens[5])
                kd_rx = float(tokens[6])

                if mode_rx != self.active_mode_str or (
                    self.active_gains is None
                    or any(
                        abs(a - b) > 1e-6
                        for a, b in zip(
                            self.active_gains, (kp_rx, ki_rx, kd_rx)
                        )
                    )
                ):
                  self.active_mode_str = mode_rx
                  self.active_gains = (kp_rx, ki_rx, kd_rx)
                  if mode_rx in ('P', 'PI', 'PD', 'PID', 'MANUAL'):
                    self.mode_var.set(mode_rx)

                  tag = (
                      'MANUAL' if mode_rx == 'MANUAL' else f'{mode_rx} Z-N'
                  )
                  self.active_param_label.config(
                      text=(
                          f'Aktif [{tag}]: Kp={kp_rx:.4f} | '
                          f'Ki={ki_rx:.4f} | Kd={kd_rx:.4f}'
                      )
                  )
                  if mode_rx != 'MANUAL':
                    self.kp_entry.delete(0, tk.END)
                    self.kp_entry.insert(0, f'{kp_rx:.4f}')
                    self.ki_entry.delete(0, tk.END)
                    self.ki_entry.insert(0, f'{ki_rx:.4f}')
                    self.kd_entry.delete(0, tk.END)
                    self.kd_entry.insert(0, f'{kd_rx:.4f}')

              # Lewati 3 sampel pertama agar sisa transien reset serial tidak merusak baseline grafik
              if self.warmup_count < 3:
                self.warmup_count += 1
                continue

              t_curr = self.sample_index * self.TS
              self.sample_index += 1

              # Deteksi awal monitoring atau perubahan setpoint baru
              if (
                  self.step_target_angle is None
                  or abs(sp - self.step_target_angle) > 0.01
              ):
                self.step_start_time = t_curr
                self.step_start_angle = (
                    self.angle_buffer[-1] if len(self.angle_buffer) > 0 else ang
                )
                self.step_target_angle = sp
                self.step_t_list = [0.0]
                self.step_y_list = [self.step_start_angle]
              else:
                self.step_t_list.append(t_curr - self.step_start_time)
                self.step_y_list.append(ang)

              self.time_buffer.append(t_curr)
              self.setpoint_buffer.append(sp)
              self.angle_buffer.append(ang)
              self.pwm_buffer.append(pwm)

              if len(self.time_buffer) > self.MAX_LEN:
                self.time_buffer.pop(0)
                self.setpoint_buffer.pop(0)
                self.angle_buffer.pop(0)
                self.pwm_buffer.pop(0)

            except ValueError:
              continue

        if len(self.time_buffer) > 0:
          last_sp = self.setpoint_buffer[-1]
          last_ang = self.angle_buffer[-1]
          last_pwm = int(self.pwm_buffer[-1])
          last_err = last_sp - last_ang

          # Perbarui teks telemetri dan metrik step
          self.telemetry_label.config(
              text=(
                  f'Sudut: {last_ang:.2f}° | Target: {last_sp:.2f}° | '
                  f'Error: {last_err:.2f}° | PWM: {last_pwm}'
              )
          )
          self.compute_step_metrics()

          self.line_sp.set_data(self.time_buffer, self.setpoint_buffer)
          self.line_ang.set_data(self.time_buffer, self.angle_buffer)
          self.line_pwm.set_data(self.time_buffer, self.pwm_buffer)

          current_t = self.time_buffer[-1]

          # Sumbu X Sliding Window (10 detik terakhir berjalan)
          window_duration = 10.0
          if current_t <= window_duration:
            min_x = 0
            max_x = window_duration + 1.0
          else:
            min_x = current_t - window_duration
            max_x = current_t + 1.0

          self.ax1.set_xlim(min_x, max_x)
          self.ax1.set_ylim(
              min(self.angle_buffer) - 20,
              max(max(self.setpoint_buffer), max(self.angle_buffer)) + 20,
          )

          self.ax2.set_xlim(min_x, max_x)
          self.ax2.set_ylim(-270, 270)

          self.canvas.draw()

    except Exception as e:
      print(f'[Error Serial Read]: {e}')

    if self.is_running:
      self.root.after(10, self.update_data)


if __name__ == '__main__':
  root = tk.Tk()
  app = PIDMonitorApp(root)
  root.mainloop()