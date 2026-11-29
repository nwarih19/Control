from datetime import datetime
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
import serial

# --- KONFIGURASI SERIAL & ANALISIS ---
SERIAL_PORT = "COM12"  # Sesuaikan port COM Arduino Anda
BAUD_RATE = 115200
TS = 0.01  # Waktu pensampelan 10 ms
SETTLING_TOL = 0.05  # Toleransi Settling Time ±4% (0.04 = ±4%)

try:
  ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.01)
  print(f"Berhasil terhubung ke {SERIAL_PORT}")
except Exception as e:
  ser = None
  print(f"Gagal membuka port serial: {e}.")


class RealtimePIDApp(QtWidgets.QMainWindow):

  def __init__(self):
    super().__init__()
    self.setWindowTitle(
        "Analisis Respon Sistem Kendali Kecepatan Motor DC (P, PI, PD, PID &"
        " Manual)"
    )
    self.resize(1280, 900)

    central_widget = QtWidgets.QWidget()
    self.setCentralWidget(central_widget)
    main_layout = QtWidgets.QVBoxLayout(central_widget)
    main_layout.setSpacing(8)

    # --- 1. PANEL KONTROL MODE KONTROLER & SETPOINT ---
    ctrl_group = QtWidgets.QGroupBox(
        "Panel Kontrol Mode Kontroler (P, PI, PD, PID & Manual Tuning) dan"
        " Target RPM"
    )
    ctrl_group.setStyleSheet(
        "QGroupBox { font-weight: bold; font-size: 13px; color: #f1f5f9;"
        " border: 1px solid #334155; border-radius: 6px; padding-top: 10px;"
        " background-color: #1e293b; }"
    )
    ctrl_layout = QtWidgets.QHBoxLayout(ctrl_group)

    ctrl_layout.addWidget(
        self._make_label("Mode Kontroler:", "#e2e8f0", bold=True)
    )
    self.combo_mode = QtWidgets.QComboBox()
    self.combo_mode.addItems([
        "1 - P (Ziegler-Nichols)",
        "2 - PI (Ziegler-Nichols)",
        "3 - PD (Ziegler-Nichols / CHR)",
        "4 - PID (Ziegler-Nichols)",
        "5 - Manual Tuning",
    ])
    self.combo_mode.setCurrentIndex(3)  # Default: 4 - PID
    self.combo_mode.setStyleSheet(
        "background-color: #0f172a; color: #ffffff; border: 1px solid"
        " #475569; padding: 5px 8px; font-weight: bold; border-radius: 4px;"
    )
    self.combo_mode.currentIndexChanged.connect(self.on_mode_changed)
    ctrl_layout.addWidget(self.combo_mode)

    ctrl_layout.addWidget(
        self._make_label("Target RPM:", "#e2e8f0", bold=True)
    )
    self.input_sp = QtWidgets.QLineEdit("150.0")
    self.input_sp.setFixedWidth(75)
    self.input_sp.setStyleSheet(self._input_style())
    ctrl_layout.addWidget(self.input_sp)

    self.btn_send_sp = QtWidgets.QPushButton("Set Target RPM")
    self.btn_send_sp.setStyleSheet(self._btn_style("#0284c7"))
    self.btn_send_sp.clicked.connect(self.send_setpoint)
    ctrl_layout.addWidget(self.btn_send_sp)

    # Kotak Kp, Ki, Kd (otomatis terisi dari header Arduino saat mode berubah)
    ctrl_layout.addWidget(self._make_label("Kp:", "#93c5fd", bold=True))
    self.input_kp = QtWidgets.QLineEdit("-")
    self.input_kp.setFixedWidth(75)
    self.input_kp.setStyleSheet(self._input_style())
    ctrl_layout.addWidget(self.input_kp)

    ctrl_layout.addWidget(self._make_label("Ki:", "#93c5fd", bold=True))
    self.input_ki = QtWidgets.QLineEdit("-")
    self.input_ki.setFixedWidth(75)
    self.input_ki.setStyleSheet(self._input_style())
    ctrl_layout.addWidget(self.input_ki)

    ctrl_layout.addWidget(self._make_label("Kd:", "#93c5fd", bold=True))
    self.input_kd = QtWidgets.QLineEdit("-")
    self.input_kd.setFixedWidth(80)
    self.input_kd.setStyleSheet(self._input_style())
    ctrl_layout.addWidget(self.input_kd)

    self.btn_apply_manual = QtWidgets.QPushButton("Terapkan Manual (Mode 5)")
    self.btn_apply_manual.setStyleSheet(self._btn_style("#0d9488"))
    self.btn_apply_manual.clicked.connect(self.send_manual_params)
    ctrl_layout.addWidget(self.btn_apply_manual)

    main_layout.addWidget(ctrl_group)

    # --- 2. PANEL KARTU PARAMETER KINERJA (tr, %OS, ts ±4%, ess) ---
    tol_pct_label = int(SETTLING_TOL * 100)
    metrics_group = QtWidgets.QGroupBox(
        f"Parameter Kinerja Kecepatan Real-Time (tr, %OS, ts ±{tol_pct_label}%,"
        " ess)"
    )
    metrics_group.setStyleSheet(
        "QGroupBox { font-weight: bold; font-size: 13px; color: #f1f5f9;"
        " border: 1px solid #334155; border-radius: 6px; padding-top: 10px;"
        " background-color: #1e293b; }"
    )
    metrics_layout = QtWidgets.QHBoxLayout(metrics_group)

    self.card_tr, self.lbl_val_tr = self._make_metric_card(
        "Rise Time (tr 10-90%)", "0.000 s", "#38bdf8"
    )
    self.card_os, self.lbl_val_os = self._make_metric_card(
        "Overshoot (%OS)", "0.00 %", "#f87171"
    )
    self.card_ts, self.lbl_val_ts = self._make_metric_card(
        f"Settling Time (ts ±{tol_pct_label}%)", "0.000 s", "#34d399"
    )
    self.card_ess, self.lbl_val_ess = self._make_metric_card(
        "Steady-State Error (ess)", "0.00 RPM", "#facc15"
    )

    metrics_layout.addWidget(self.card_tr)
    metrics_layout.addWidget(self.card_os)
    metrics_layout.addWidget(self.card_ts)
    metrics_layout.addWidget(self.card_ess)

    main_layout.addWidget(metrics_group)

    # --- 3. PANEL LABEL INFORMASI LIVE ---
    self.info_label = QtWidgets.QLabel(
        "Status: Menunggu Data Serial... | Tipe Respon: - | Peak: - | tr: - |"
        " %OS: - | ts: - | Steady-State Error: -"
    )
    self.info_label.setStyleSheet(
        "color: #000000; font-size: 13px; font-weight: bold; padding: 8px; "
        "background-color: #e8f4f8; border: 2px solid #2b7a78; border-radius:"
        " 5px;"
    )
    main_layout.addWidget(self.info_label)

    # --- 4. GRAFIK 1: REAL-TIME MONITORING ---
    main_layout.addWidget(
        QtWidgets.QLabel(
            "<b>Grafik 1: Monitoring Real-Time (Live Stream)</b>"
        )
    )
    self.plot_realtime = pg.PlotWidget()
    main_layout.addWidget(self.plot_realtime, stretch=2)

    self.plot_realtime.setLabel("left", "Kecepatan Motor", units="RPM")
    self.plot_realtime.setLabel("bottom", "Sampel Waktu (10 ms)")
    self.plot_realtime.addLegend()
    self.plot_realtime.showGrid(x=True, y=True)
    self.plot_realtime.setYRange(0, 500)

    self.curve_rt_sp = self.plot_realtime.plot(
        pen=pg.mkPen(color="r", width=2, style=QtCore.Qt.DashLine),
        name="Setpoint",
    )
    self.curve_rt_rpm = self.plot_realtime.plot(
        pen=pg.mkPen(color="b", width=2), name="Actual RPM"
    )

    self.peak_scatter_rt = pg.ScatterPlotItem(
        size=10,
        brush=pg.mkBrush(255, 0, 0, 255),
        symbol="o",
        name="Peak RPM",
    )
    self.plot_realtime.addItem(self.peak_scatter_rt)

    # --- 5. GRAFIK 2: CAPTURED / SNAPSHOT ---
    main_layout.addWidget(
        QtWidgets.QLabel(
            "<b>Grafik 2: Captured Snapshot (Hasil Analisis Rise Time, Settling"
            f" Time ±{tol_pct_label}%, Overshoot, & e_ss)</b>"
        )
    )
    self.plot_capture = pg.PlotWidget()
    main_layout.addWidget(self.plot_capture, stretch=2)

    self.plot_capture.setLabel("left", "Kecepatan Motor", units="RPM")
    self.plot_capture.setLabel("bottom", "Sampel Snapshot")
    self.plot_capture.addLegend()
    self.plot_capture.showGrid(x=True, y=True)
    self.plot_capture.setYRange(0, 500)

    self.curve_cap_sp = self.plot_capture.plot(
        pen=pg.mkPen(color="r", width=2, style=QtCore.Qt.DashLine),
        name="Captured Setpoint",
    )
    self.curve_cap_rpm = self.plot_capture.plot(
        pen=pg.mkPen(color="g", width=2), name="Captured RPM"
    )

    self.peak_scatter_cap = pg.ScatterPlotItem(
        size=10,
        brush=pg.mkBrush(255, 0, 0, 255),
        symbol="o",
        name="Captured Peak",
    )
    self.plot_capture.addItem(self.peak_scatter_cap)

    # --- 6. PANEL LABEL HASIL ANALISIS DETAIL SNAPSHOT ---
    self.analysis_label = QtWidgets.QLabel(
        "<b>Hasil Analisis Snapshot:</b> Belum ada data yang ditangkap. Klik"
        " tombol 'Tangkap & Bekukan' untuk melihat Rise Time, Settling Time"
        f" (±{tol_pct_label}%), dan Error."
    )
    self.analysis_label.setStyleSheet(
        "color: #000000; font-size: 12px; padding: 8px; background-color:"
        " #fff3cd; border: 1px solid #ffeeba; border-radius: 4px;"
    )
    main_layout.addWidget(self.analysis_label)

    # --- 7. PANEL TOMBOL KONTROL ---
    btn_layout = QtWidgets.QHBoxLayout()

    self.btn_snapshot = QtWidgets.QPushButton(
        "Tangkap & Bekukan Grafik (Capture Snapshot)"
    )
    self.btn_snapshot.setStyleSheet(
        "background-color: #2b7a78; color: #ffffff; font-weight: bold;"
        " font-size: 13px; padding: 8px;"
    )
    self.btn_snapshot.clicked.connect(self.take_snapshot)
    btn_layout.addWidget(self.btn_snapshot)

    self.btn_reset_all = QtWidgets.QPushButton(
        "Reset Arduino & Bersihkan Semua Grafik"
    )
    self.btn_reset_all.setStyleSheet(
        "background-color: #d97706; color: #ffffff; font-weight: bold;"
        " font-size: 13px; padding: 8px;"
    )
    self.btn_reset_all.clicked.connect(self.trigger_arduino_reset)
    btn_layout.addWidget(self.btn_reset_all)

    self.btn_clear = QtWidgets.QPushButton("Bersihkan Snapshot Saja")
    self.btn_clear.setStyleSheet(
        "background-color: #aa3333; color: #ffffff; font-weight: bold;"
        " font-size: 13px; padding: 8px;"
    )
    self.btn_clear.clicked.connect(self.clear_snapshot)
    btn_layout.addWidget(self.btn_clear)

    self.btn_save = QtWidgets.QPushButton("Simpan Laporan (TXT / CSV)")
    self.btn_save.setStyleSheet(
        "background-color: #1d4ed8; color: #ffffff; font-weight: bold;"
        " font-size: 13px; padding: 8px;"
    )
    self.btn_save.clicked.connect(self.save_report)
    btn_layout.addWidget(self.btn_save)

    main_layout.addLayout(btn_layout)

    # Buffer Data Real-Time
    self.x_data = []
    self.sp_data = []
    self.rpm_data = []
    self.counter = 0
    self.last_header_info = ""
    self.last_snapshot_metrics = None

    # Minta header aktif dari Arduino saat aplikasi mulai
    QtCore.QTimer.singleShot(400, lambda: self._send_serial_cmd("RESET"))

    # Timer pembaruan data (10 ms)
    self.timer = QtCore.QTimer()
    self.timer.timeout.connect(self.update_plot)
    self.timer.start(10)

  def _make_label(self, text, color="#ffffff", bold=False):
    lbl = QtWidgets.QLabel(text)
    weight = "bold" if bold else "normal"
    lbl.setStyleSheet(
        f"color: {color}; font-size: 12px; font-weight: {weight};"
        " background: transparent;"
    )
    return lbl

  def _input_style(self):
    return (
        "background-color: #0f172a; color: #ffffff; border: 1px solid"
        " #475569; padding: 5px; font-weight: bold; border-radius: 4px;"
    )

  def _btn_style(self, bg_hex):
    return (
        f"background-color: {bg_hex}; color: #ffffff; font-weight: bold;"
        f" font-size: 12px; padding: 7px 10px; border-radius: 4px;"
    )

  def _make_metric_card(self, title, initial_val, val_color):
    frame = QtWidgets.QFrame()
    frame.setStyleSheet(
        "QFrame { background-color: #0f172a; border: 1px solid #334155;"
        " border-radius: 6px; padding: 6px; }"
    )
    v_lay = QtWidgets.QVBoxLayout(frame)
    v_lay.setContentsMargins(6, 4, 6, 4)
    v_lay.setSpacing(2)

    t_lbl = QtWidgets.QLabel(title)
    t_lbl.setAlignment(QtCore.Qt.AlignCenter)
    t_lbl.setStyleSheet(
        "color: #cbd5e1; font-size: 11px; font-weight: bold; border: none;"
    )

    v_lbl = QtWidgets.QLabel(initial_val)
    v_lbl.setAlignment(QtCore.Qt.AlignCenter)
    v_lbl.setStyleSheet(
        f"color: {val_color}; font-size: 16px; font-weight: bold; border:"
        " none;"
    )

    v_lay.addWidget(t_lbl)
    v_lay.addWidget(v_lbl)
    return frame, v_lbl

  def _send_serial_cmd(self, cmd):
    if ser and ser.is_open:
      try:
        ser.write((cmd + "\n").encode("utf-8"))
      except Exception as e:
        print(f"Gagal mengirim perintah serial: {e}")

  def _sync_header_from_arduino(self, line):
    """Mengambil nilai Mode, SP, Kp, Ki, Kd langsung dari header Arduino."""
    self.last_header_info = line
    try:
      if "Mode Aktif:" in line:
        mode_part = line.split("Mode Aktif:")[1].split("(")[0].strip()
        mode_num = int(mode_part)
        if 1 <= mode_num <= 5:
          self.combo_mode.blockSignals(True)
          self.combo_mode.setCurrentIndex(mode_num - 1)
          self.combo_mode.blockSignals(False)

          is_manual = mode_num == 5
          self.input_kp.setReadOnly(not is_manual)
          self.input_ki.setReadOnly(not is_manual)
          self.input_kd.setReadOnly(not is_manual)

      if "SP:" in line:
        sp_val = float(line.split("SP:")[1].split("|")[0].strip())
        self.input_sp.setText(f"{sp_val:.1f}")

      if "Kp:" in line and "Ki:" in line and "Kd:" in line:
        kp_val = float(line.split("Kp:")[1].split("|")[0].strip())
        ki_val = float(line.split("Ki:")[1].split("|")[0].strip())
        kd_val = float(line.split("Kd:")[1].strip())
        self.input_kp.setText(f"{kp_val:.4f}")
        self.input_ki.setText(f"{ki_val:.4f}")
        self.input_kd.setText(f"{kd_val:.5f}")
    except Exception as e:
      print(f"Gagal parsing header Arduino: {e}")

  def on_mode_changed(self, index):
    mode_num = index + 1
    is_manual = mode_num == 5
    self.input_kp.setReadOnly(not is_manual)
    self.input_ki.setReadOnly(not is_manual)
    self.input_kd.setReadOnly(not is_manual)

    if is_manual:
      for box, default_txt in (
          (self.input_kp, "0.7000"),
          (self.input_ki, "1.0000"),
          (self.input_kd, "0.00000"),
      ):
        try:
          float(box.text())
        except ValueError:
          box.setText(default_txt)
      self.send_manual_params()
    else:
      self.reset_all_graphs(
          f"Mengirim Mode {mode_num} ke Arduino (menunggu konfirmasi Kp/Ki/Kd)..."
      )
      self._send_serial_cmd(f"MODE:{mode_num}")

  def send_setpoint(self):
    try:
      sp_val = float(self.input_sp.text().strip())
      if sp_val < 0:
        raise ValueError
      self.reset_all_graphs(f"Mengirim Target RPM {sp_val:.1f} ke Arduino...")
      self._send_serial_cmd(f"SP:{sp_val:.2f}")
    except ValueError:
      QtWidgets.QMessageBox.warning(
          self, "Input Tidak Valid", "Masukkan nilai Target RPM >= 0."
      )

  def send_manual_params(self):
    try:
      kp = float(self.input_kp.text().strip())
      ki = float(self.input_ki.text().strip())
      kd = float(self.input_kd.text().strip())
      self.combo_mode.blockSignals(True)
      self.combo_mode.setCurrentIndex(4)  # Mode 5 - Manual Tuning
      self.combo_mode.blockSignals(False)
      self.input_kp.setReadOnly(False)
      self.input_ki.setReadOnly(False)
      self.input_kd.setReadOnly(False)
      self.reset_all_graphs(
          f"Mengirim Manual Tuning (Kp={kp}, Ki={ki}, Kd={kd}) ke Arduino..."
      )
      self._send_serial_cmd(f"MANUAL:{kp},{ki},{kd}")
    except ValueError:
      QtWidgets.QMessageBox.warning(
          self, "Input Tidak Valid", "Masukkan angka valid untuk Kp, Ki, dan Kd."
      )

  def compute_metrics(self, sp_arr, rpm_arr, dt=TS):
    n = len(rpm_arr)
    current_sp = float(sp_arr[-1])
    max_rpm = float(np.max(rpm_arr))
    max_idx = int(np.argmax(rpm_arr))

    tail_len = min(25, max(5, n // 4))
    steady_rpm = float(np.mean(rpm_arr[-tail_len:]))
    ess = abs(current_sp - steady_rpm)
    overshoot_pct = (
        ((max_rpm - current_sp) / current_sp) * 100.0 if current_sp > 0 else 0.0
    )

    # Rise Time (tr 10% - 90% dari steady-state)
    y_10 = 0.1 * steady_rpm
    y_90 = 0.9 * steady_rpm
    t_10, t_90 = None, None
    for i, val in enumerate(rpm_arr):
      if t_10 is None and val >= y_10:
        t_10 = i * dt
      if t_90 is None and val >= y_90:
        t_90 = i * dt
        break
    rise_time = (
        (t_90 - t_10) if (t_10 is not None and t_90 is not None) else 0.0
    )

    # Settling Time (ts ±4% dari steady-state sesuai SETTLING_TOL)
    band = SETTLING_TOL * abs(steady_rpm) if abs(steady_rpm) > 1e-6 else 2.0
    settling_idx = n - 1
    for i in range(n - 1, -1, -1):
      if abs(rpm_arr[i] - steady_rpm) > band:
        settling_idx = min(i + 1, n - 1)
        break
    settling_time = settling_idx * dt

    if overshoot_pct > 3.0:
      resp_type = f"Underdamped (Overshoot: {overshoot_pct:.1f}%)"
      short_type = "Underdamped"
    elif current_sp > 0 and steady_rpm < current_sp * 0.85 and n > 80:
      resp_type = "Overdamped (Lambat)"
      short_type = "Overdamped"
    else:
      resp_type = "Critically Damped / Stabil"
      short_type = "Critically Damped"

    return {
        "sp": current_sp,
        "max_rpm": max_rpm,
        "max_idx": max_idx,
        "steady_rpm": steady_rpm,
        "ess": ess,
        "overshoot_pct": overshoot_pct,
        "rise_time": rise_time,
        "settling_time": settling_time,
        "resp_type": resp_type,
        "short_type": short_type,
    }

  def reset_all_graphs(self, info_msg="Arduino Direset - Memulai Ulang..."):
    self.x_data.clear()
    self.sp_data.clear()
    self.rpm_data.clear()
    self.counter = 0

    self.curve_rt_sp.setData([], [])
    self.curve_rt_rpm.setData([], [])
    self.peak_scatter_rt.setData([], [])

    self.lbl_val_tr.setText("0.000 s")
    self.lbl_val_os.setText("0.00 %")
    self.lbl_val_ts.setText("0.000 s")
    self.lbl_val_ess.setText("0.00 RPM")

    self.clear_snapshot()
    self.info_label.setText(
        f"Status: {info_msg} | Tipe Respon: - | Peak: - | tr: - | %OS: - | ts:"
        " - | Steady-State Error: -"
    )

  def trigger_arduino_reset(self):
    self.reset_all_graphs("Mereset Arduino...")
    if ser and ser.is_open:
      ser.setDTR(False)
      QtCore.QThread.msleep(100)
      ser.reset_input_buffer()
      ser.setDTR(True)

  def update_plot(self):
    while ser and ser.in_waiting > 0:
      try:
        line = ser.readline().decode("utf-8", errors="ignore").strip()
      except Exception:
        break

      if not line:
        continue

      if "Mode Aktif" in line or "Mode:" in line:
        self._sync_header_from_arduino(line)
        self.reset_all_graphs(f"Tersinkronisasi dari Arduino ({line})")
        continue

      if "," in line:
        try:
          parts = line.split(",")
          sp = float(parts[0])
          rpm = float(parts[1])

          self.counter += 1
          self.x_data.append(self.counter)
          self.sp_data.append(sp)
          self.rpm_data.append(rpm)

          if len(self.x_data) > 600:
            self.x_data.pop(0)
            self.sp_data.pop(0)
            self.rpm_data.pop(0)
        except ValueError:
          pass

    if len(self.x_data) > 0:
      self.curve_rt_sp.setData(self.x_data, self.sp_data)
      self.curve_rt_rpm.setData(self.x_data, self.rpm_data)

      if len(self.rpm_data) > 15:
        m = self.compute_metrics(self.sp_data, self.rpm_data, dt=TS)
        self.peak_scatter_rt.setData(
            [self.x_data[m["max_idx"]]], [m["max_rpm"]]
        )

        self.lbl_val_tr.setText(f"{m['rise_time']:.3f} s")
        self.lbl_val_os.setText(f"{m['overshoot_pct']:.2f} %")
        self.lbl_val_ts.setText(f"{m['settling_time']:.3f} s")
        self.lbl_val_ess.setText(f"{m['ess']:.2f} RPM")

        self.info_label.setText(
            f"Status: Berjalan | Tipe Respon: <span style='color:#0044cc;'>{m['resp_type']}</span> | "
            f"Peak: <span style='color:#cc0000;'>{m['max_rpm']:.1f} RPM</span> | "
            f"tr: {m['rise_time']:.3f}s | %OS: {m['overshoot_pct']:.2f}% | "
            f"ts: {m['settling_time']:.3f}s | "
            f"ess: <span style='color:#006600;'>{m['ess']:.2f} RPM</span>"
        )

  def take_snapshot(self):
    """Menyalin data grafik real-time dan menghitung Rise Time, Settling Time (±4%), Overshoot, e_ss"""
    if len(self.rpm_data) > 20:
      self.curve_cap_sp.setData(self.x_data, self.sp_data)
      self.curve_cap_rpm.setData(self.x_data, self.rpm_data)

      m = self.compute_metrics(self.sp_data, self.rpm_data, dt=TS)
      self.peak_scatter_cap.setData(
          [self.x_data[m["max_idx"]]], [m["max_rpm"]]
      )
      self.last_snapshot_metrics = m
      tol_pct_label = int(SETTLING_TOL * 100)

      analysis_text = (
          f"<b>Hasil Analisis Snapshot Terperinci:</b><br>"
          f"• <b>Mode Aktif:</b> {self.combo_mode.currentText()} "
          f"(Kp={self.input_kp.text()}, Ki={self.input_ki.text()}, Kd={self.input_kd.text()}) | "
          f"<b>Tipe Respon:</b> {m['short_type']}<br>"
          f"• <b>Rise Time (tr 10%-90%):</b> <span style='color:#0044cc;'><b>{m['rise_time']:.3f} detik</b></span> | "
          f"• <b>Settling Time (ts ±{tol_pct_label}%):</b> <span style='color:#0044cc;'><b>{m['settling_time']:.3f} detik</b></span><br>"
          f"• <b>Overshoot (%OS):</b> <span style='color:#cc0000;'><b>{m['overshoot_pct']:.2f}%</b></span> (Peak: {m['max_rpm']:.1f} RPM) | "
          f"• <b>Steady-State Error (e_ss):</b> <span style='color:#006600;'><b>{m['ess']:.2f} RPM</b></span>"
      )
      self.analysis_label.setText(analysis_text)
    else:
      QtWidgets.QMessageBox.warning(
          self, "Peringatan", "Data belum cukup untuk dianalisis!"
      )

  def clear_snapshot(self):
    self.curve_cap_sp.setData([], [])
    self.curve_cap_rpm.setData([], [])
    self.peak_scatter_cap.setData([], [])
    self.last_snapshot_metrics = None
    self.analysis_label.setText(
        "<b>Hasil Analisis Snapshot:</b> Dibersihkan. Silakan tangkap ulang"
        " grafik."
    )

  def save_report(self):
    if len(self.rpm_data) == 0:
      QtWidgets.QMessageBox.warning(
          self, "Peringatan", "Tidak ada data untuk disimpan."
      )
      return

    m = (
        self.last_snapshot_metrics
        if self.last_snapshot_metrics
        else self.compute_metrics(self.sp_data, self.rpm_data, dt=TS)
    )
    tol_pct_label = int(SETTLING_TOL * 100)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    txt_name = f"laporan_pid_{stamp}.txt"
    csv_name = f"data_pid_{stamp}.csv"

    with open(txt_name, "w", encoding="utf-8") as f:
      f.write("LAPORAN ANALISIS RESPON KONTROL KECEPATAN MOTOR DC\n")
      f.write("==================================================\n")
      f.write(f"Waktu Cetak      : {datetime.now()}\n")
      f.write(f"Mode Kontroler   : {self.combo_mode.currentText()}\n")
      f.write(
          f"Gain Aktif       : Kp={self.input_kp.text()},"
          f" Ki={self.input_ki.text()}, Kd={self.input_kd.text()}\n"
      )
      f.write(f"Header Arduino   : {self.last_header_info}\n")
      f.write(f"Target Setpoint  : {m['sp']:.2f} RPM\n")
      f.write(f"Peak RPM         : {m['max_rpm']:.2f} RPM\n")
      f.write(f"Rise Time (tr)   : {m['rise_time']:.3f} s\n")
      f.write(f"Overshoot (%OS)  : {m['overshoot_pct']:.2f} %\n")
      f.write(f"Settling Time(ts ±{tol_pct_label}%): {m['settling_time']:.3f} s\n")
      f.write(f"Steady-State Err : {m['ess']:.2f} RPM\n")
      f.write(f"Tipe Respon      : {m['resp_type']}\n")

    with open(csv_name, "w", encoding="utf-8") as f:
      f.write("sample,time_s,setpoint_rpm,actual_rpm\n")
      for idx, (x, sp, rpm) in enumerate(
          zip(self.x_data, self.sp_data, self.rpm_data)
      ):
        f.write(f"{x},{idx * TS:.3f},{sp:.2f},{rpm:.2f}\n")

    QtWidgets.QMessageBox.information(
        self,
        "Laporan Tersimpan",
        f"Laporan berhasil disimpan sebagai:\n- {txt_name}\n- {csv_name}",
    )

  def closeEvent(self, event):
    if ser and ser.is_open:
      ser.close()
    event.accept()


if __name__ == "__main__":
  app = QtWidgets.QApplication([])
  window = RealtimePIDApp()
  window.show()
  app.exec_()