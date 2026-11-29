import datetime
import re
import sys
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
import serial

# --- KONFIGURASI SERIAL & PARAMETER PLANT ---
SERIAL_PORT = "COM12"
BAUD_RATE = 115200

TS = 0.01
K_PLANT = 3.4731
TAU = 0.0410
ALPHA = 0.85

A1 = np.exp(-TS / TAU)
B0 = K_PLANT * (1.0 - A1)


def open_serial_port(port, baud):
    try:
        s = serial.Serial(port, baud, timeout=0.01)
        print(f"Berhasil terhubung ke {port}")
        return s
    except Exception as e:
        print(f"Peringatan Serial ({port}): {e}. Aplikasi tetap dibuka.")
        return None


ser = open_serial_port(SERIAL_PORT, BAUD_RATE)


class RealtimePIDApp(QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            "Analisis Respon & Kestabilan Root Locus (Bidang-Z + LPF) Motor DC"
        )
        self.resize(1280, 960)

        self.target_rpm_val = 200.0
        self.kp_val = 0.5666
        self.ki_val = 28.3320
        self.kd_val = 0.00283
        self.current_max_z = 0.0
        self.current_z_note = "Stabil"

        self.last_emp_summary = "Belum dianalisis"
        self.last_rl_summary = "Belum dianalisis"
        self.last_snap_summary = "Belum ada snapshot"

        central_widget = QtWidgets.QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QtWidgets.QVBoxLayout(central_widget)

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setStyleSheet(
            "QTabBar::tab { font-size: 13px; font-weight: bold; padding: 8px 16px; }"
        )
        main_layout.addWidget(self.tabs)

        self.tab_monitoring = QtWidgets.QWidget()
        self.tab_stability = QtWidgets.QWidget()
        self.tabs.addTab(self.tab_monitoring, "Tab 1: Monitoring Real-Time & Eksekusi PID")
        self.tabs.addTab(self.tab_stability, "Tab 2: Analisis Kestabilan (Root Locus)")

        self.setup_tab_monitoring()
        self.setup_tab_stability()

        self.x_data = []
        self.sp_data = []
        self.rpm_data = []
        self.counter = 0

        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_plot)
        self.timer.start(10)

        self.update_root_locus_plot()

    def _create_metric_card(self, title_text, initial_value, value_color, border_color):
        card = QtWidgets.QFrame()
        card.setStyleSheet(
            f"QFrame {{ background-color: #ffffff; border: 2px solid {border_color}; "
            f"border-radius: 7px; padding: 4px 8px; }}"
        )
        v_lay = QtWidgets.QVBoxLayout(card)
        v_lay.setContentsMargins(4, 2, 4, 2)
        v_lay.setSpacing(1)

        lbl_title = QtWidgets.QLabel(title_text)
        lbl_title.setAlignment(QtCore.Qt.AlignCenter)
        lbl_title.setStyleSheet(
            "color: #0f172a; font-size: 11px; font-weight: bold; border: none;"
        )

        lbl_val = QtWidgets.QLabel(initial_value)
        lbl_val.setAlignment(QtCore.Qt.AlignCenter)
        lbl_val.setStyleSheet(
            f"color: {value_color}; font-size: 15px; font-weight: bold; border: none;"
        )

        v_lay.addWidget(lbl_title)
        v_lay.addWidget(lbl_val)
        return card, lbl_val

    def _compute_transient_metrics(self, sp_series, rpm_series):
        n = len(rpm_series)
        if n < 5:
            return 0.0, 0.0, 0.0, 0.0

        sp = float(sp_series[-1])
        y = np.array(rpm_series, dtype=float)
        tail_len = min(25, n)
        ss_val = float(np.mean(y[-tail_len:]))

        max_rpm = float(np.max(y))
        if sp > 0:
            overshoot_pct = max(0.0, ((max_rpm - sp) / sp) * 100.0)
        else:
            overshoot_pct = 0.0

        # Rise Time (10% - 90% menuju nilai tunak/setpoint referensi)
        ref_val = sp if sp > 0 else ss_val
        y_10 = 0.1 * ref_val
        y_90 = 0.9 * ref_val
        t_10, t_90 = None, None
        for i, val in enumerate(y):
            if t_10 is None and val >= y_10:
                t_10 = i * TS
            if t_90 is None and val >= y_90:
                t_90 = i * TS
                break
        rise_time = (
            max(0.0, float(t_90 - t_10))
            if (t_10 is not None and t_90 is not None)
            else 0.0
        )

        # Settling Time (±2% di sekitar nilai steady-state)
        tol_base = abs(ss_val) if abs(ss_val) > 1e-6 else abs(sp)
        band = max(0.02 * tol_base, 1e-6)
        settling_idx = n - 1
        for i in range(n - 1, -1, -1):
            if abs(y[i] - ss_val) > band:
                settling_idx = min(i + 1, n - 1)
                break
        settling_time = float(settling_idx * TS)

        ess = abs(sp - ss_val)
        return rise_time, overshoot_pct, settling_time, ess

    def setup_tab_monitoring(self):
        layout = QtWidgets.QVBoxLayout(self.tab_monitoring)

        ctrl_group = QtWidgets.QGroupBox(
            "Panel Kontrol Manual PID, Target RPM & Prediksi Kestabilan Root Locus (Model + LPF)"
        )
        ctrl_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 12.5px; }")
        ctrl_vbox = QtWidgets.QVBoxLayout(ctrl_group)

        input_row = QtWidgets.QHBoxLayout()

        input_row.addWidget(QtWidgets.QLabel("<b>Target RPM:</b>"))
        self.in_t1_rpm = QtWidgets.QLineEdit(str(self.target_rpm_val))
        self.in_t1_rpm.setMaximumWidth(85)
        input_row.addWidget(self.in_t1_rpm)

        input_row.addWidget(QtWidgets.QLabel("<b>Kp:</b>"))
        self.in_t1_kp = QtWidgets.QLineEdit(str(self.kp_val))
        self.in_t1_kp.setMaximumWidth(85)
        input_row.addWidget(self.in_t1_kp)

        input_row.addWidget(QtWidgets.QLabel("<b>Ki:</b>"))
        self.in_t1_ki = QtWidgets.QLineEdit(str(self.ki_val))
        self.in_t1_ki.setMaximumWidth(85)
        input_row.addWidget(self.in_t1_ki)

        input_row.addWidget(QtWidgets.QLabel("<b>Kd:</b>"))
        self.in_t1_kd = QtWidgets.QLineEdit(str(self.kd_val))
        self.in_t1_kd.setMaximumWidth(85)
        input_row.addWidget(self.in_t1_kd)

        self.btn_exec_pid = QtWidgets.QPushButton(
            "Kirim ke Arduino & Eksekusi Prediksi Root Locus"
        )
        self.btn_exec_pid.setStyleSheet(
            "background-color: #0f766e; color: #ffffff; font-weight: bold;"
            " font-size: 12px; padding: 7px 14px;"
        )
        self.btn_exec_pid.clicked.connect(self.execute_manual_pid_and_predict)
        input_row.addWidget(self.btn_exec_pid)

        self.btn_jump_rl = QtWidgets.QPushButton("Lihat Grafik Root Locus ->")
        self.btn_jump_rl.setStyleSheet(
            "background-color: #334155; color: #ffffff; font-weight: bold;"
            " font-size: 11.5px; padding: 7px 10px;"
        )
        self.btn_jump_rl.clicked.connect(lambda: self.tabs.setCurrentIndex(1))
        input_row.addWidget(self.btn_jump_rl)

        input_row.addStretch()
        ctrl_vbox.addLayout(input_row)

        self.t1_rl_pred_label = QtWidgets.QLabel(
            "<b>Prediksi Kestabilan Root Locus:</b> Menunggu eksekusi..."
        )
        self.t1_rl_pred_label.setStyleSheet(
            "color: #0f172a; font-size: 12px; padding: 6px 8px; "
            "background-color: #f1f5f9; border: 1px solid #94a3b8; border-radius: 4px;"
        )
        ctrl_vbox.addWidget(self.t1_rl_pred_label)

        layout.addWidget(ctrl_group)

        # --- Panel Kartu Parameter Kinerja Real-Time (tr, %OS, ts, ess, |z|_max) ---
        metrics_group = QtWidgets.QGroupBox(
            "Parameter Kinerja Kecepatan Real-Time (tr, %OS, ts, ess, |z|_max)"
        )
        metrics_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 12px; }")
        metrics_row = QtWidgets.QHBoxLayout(metrics_group)
        metrics_row.setContentsMargins(6, 4, 6, 6)
        metrics_row.setSpacing(8)

        card_tr, self.lbl_card_tr = self._create_metric_card(
            "Rise Time (tr 10-90%)", "0.000 s", "#1d4ed8", "#2563eb"
        )
        card_os, self.lbl_card_os = self._create_metric_card(
            "Overshoot (%OS)", "0.00 %", "#dc2626", "#ef4444"
        )
        card_ts, self.lbl_card_ts = self._create_metric_card(
            "Settling Time (ts ±2%)", "0.000 s", "#0f766e", "#14b8a6"
        )
        card_ess, self.lbl_card_ess = self._create_metric_card(
            "Steady-State Error (ess)", "0.00 RPM", "#15803d", "#22c55e"
        )
        card_zmax, self.lbl_card_zmax = self._create_metric_card(
            "Pole Maksimum (|z|_max)", "0.0000 (Stabil)", "#d97706", "#8b5cf6"
        )

        metrics_row.addWidget(card_tr)
        metrics_row.addWidget(card_os)
        metrics_row.addWidget(card_ts)
        metrics_row.addWidget(card_ess)
        metrics_row.addWidget(card_zmax)

        layout.addWidget(metrics_group)

        self.info_label = QtWidgets.QLabel(
            "Status: Menunggu Data Serial... | Tipe Respon: - | Peak: - | "
            "tr: 0.000s | %OS: 0.00% | ts: 0.000s | ess: 0.00 RPM"
        )
        self.info_label.setStyleSheet(
            "color: #000000; font-size: 12.5px; font-weight: bold; padding: 7px; "
            "background-color: #e8f4f8; border: 2px solid #2b7a78; border-radius:"
            " 5px;"
        )
        layout.addWidget(self.info_label)

        layout.addWidget(
            QtWidgets.QLabel("<b>Grafik 1: Monitoring Real-Time (Live Stream)</b>")
        )
        self.plot_realtime = pg.PlotWidget()
        layout.addWidget(self.plot_realtime, stretch=2)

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

        layout.addWidget(
            QtWidgets.QLabel(
                "<b>Grafik 2: Captured Snapshot (Hasil Analisis Rise Time, Settling"
                " Time, Overshoot, & e_ss)</b>"
            )
        )
        self.plot_capture = pg.PlotWidget()
        layout.addWidget(self.plot_capture, stretch=2)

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

        self.analysis_label = QtWidgets.QLabel(
            "<b>Hasil Analisis Snapshot:</b> Belum ada data yang ditangkap. Klik"
            " tombol 'Tangkap & Bekukan' untuk melihat Rise Time, Settling Time, dan"
            " Error."
        )
        self.analysis_label.setStyleSheet(
            "color: #000000; font-size: 12px; padding: 7px; background-color:"
            " #fff3cd; border: 1px solid #ffeeba; border-radius: 4px;"
        )
        layout.addWidget(self.analysis_label)

        btn_layout = QtWidgets.QHBoxLayout()

        self.btn_snapshot = QtWidgets.QPushButton(
            "Tangkap & Bekukan Grafik (Capture Snapshot)"
        )
        self.btn_snapshot.setStyleSheet(
            "background-color: #2b7a78; color: #ffffff; font-weight: bold;"
            " font-size: 12px; padding: 8px;"
        )
        self.btn_snapshot.clicked.connect(self.take_snapshot)
        btn_layout.addWidget(self.btn_snapshot)

        self.btn_reset_all = QtWidgets.QPushButton(
            "Reset Arduino & Bersihkan Semua Grafik"
        )
        self.btn_reset_all.setStyleSheet(
            "background-color: #d97706; color: #ffffff; font-weight: bold;"
            " font-size: 12px; padding: 8px;"
        )
        self.btn_reset_all.clicked.connect(self.trigger_arduino_reset)
        btn_layout.addWidget(self.btn_reset_all)

        self.btn_clear = QtWidgets.QPushButton("Bersihkan Snapshot Saja")
        self.btn_clear.setStyleSheet(
            "background-color: #aa3333; color: #ffffff; font-weight: bold;"
            " font-size: 12px; padding: 8px;"
        )
        self.btn_clear.clicked.connect(self.clear_snapshot)
        btn_layout.addWidget(self.btn_clear)

        self.btn_save_report_t1 = QtWidgets.QPushButton(
            "Simpan Laporan (TXT & CSV)"
        )
        self.btn_save_report_t1.setStyleSheet(
            "background-color: #1e40af; color: #ffffff; font-weight: bold;"
            " font-size: 12px; padding: 8px;"
        )
        self.btn_save_report_t1.clicked.connect(self.save_report_files)
        btn_layout.addWidget(self.btn_save_report_t1)

        layout.addLayout(btn_layout)

    def setup_tab_stability(self):
        layout = QtWidgets.QVBoxLayout(self.tab_stability)

        grp_emp = QtWidgets.QGroupBox(
            "1. Analisis Kestabilan Empiris Berdasarkan Grafik Respon Kecepatan (Domain Waktu)"
        )
        grp_emp.setStyleSheet("QGroupBox { font-weight: bold; font-size: 13px; }")
        emp_layout = QtWidgets.QVBoxLayout(grp_emp)

        self.emp_stability_label = QtWidgets.QLabel(
            "<b>Status Kestabilan Respon Aktual:</b> Menunggu data grafik (minimal 40 sampel)..."
        )
        self.emp_stability_label.setStyleSheet(
            "color: #000000; font-size: 12px; padding: 6px; background-color: #e8f5e9; "
            "border: 1px solid #a5d6a7; border-radius: 4px;"
        )
        emp_layout.addWidget(self.emp_stability_label)

        self.plot_osc = pg.PlotWidget()
        self.plot_osc.setLabel("left", "Kecepatan", units="RPM")
        self.plot_osc.setLabel("bottom", "Waktu", units="detik")
        self.plot_osc.setTitle("Deteksi Osilasi Puncak & Amplop Redaman (Damping Envelope)")
        self.plot_osc.addLegend()
        self.plot_osc.showGrid(x=True, y=True)
        self.plot_osc.setMinimumHeight(175)
        self.plot_osc.setMaximumHeight(220)

        self.curve_osc_sp = self.plot_osc.plot(
            pen=pg.mkPen(color="r", width=1.5, style=QtCore.Qt.DashLine), name="Setpoint"
        )
        self.curve_osc_rpm = self.plot_osc.plot(
            pen=pg.mkPen(color="b", width=2), name="Respon RPM"
        )
        self.curve_osc_env = self.plot_osc.plot(
            pen=pg.mkPen(color="#d97706", width=2, style=QtCore.Qt.DotLine),
            name="Amplop Puncak (Envelope)",
        )
        self.scatter_osc_peaks = pg.ScatterPlotItem(
            size=10, brush=pg.mkBrush(220, 38, 38, 255), symbol="t", name="Puncak Lokal"
        )
        self.plot_osc.addItem(self.scatter_osc_peaks)
        emp_layout.addWidget(self.plot_osc, stretch=1)

        emp_btn_row = QtWidgets.QHBoxLayout()
        btn_analyze_emp = QtWidgets.QPushButton(
            "Analisis Kestabilan dari Data Grafik Saat Ini"
        )
        btn_analyze_emp.setStyleSheet(
            "background-color: #1d4ed8; color: white; font-weight: bold; padding: 6px;"
        )
        btn_analyze_emp.clicked.connect(self.analyze_empirical_stability)
        emp_btn_row.addWidget(btn_analyze_emp)

        btn_save_report_t2 = QtWidgets.QPushButton(
            "Simpan Laporan Analisis (TXT & CSV)"
        )
        btn_save_report_t2.setStyleSheet(
            "background-color: #0f766e; color: white; font-weight: bold; padding: 6px;"
        )
        btn_save_report_t2.clicked.connect(self.save_report_files)
        emp_btn_row.addWidget(btn_save_report_t2)
        emp_layout.addLayout(emp_btn_row)

        layout.addWidget(grp_emp, stretch=2)

        grp_rl = QtWidgets.QGroupBox(
            f"2. Analisis Kestabilan Model Matematis: Root Locus (Bidang-Z + LPF alpha={ALPHA})"
        )
        grp_rl.setStyleSheet("QGroupBox { font-weight: bold; font-size: 13px; }")
        rl_layout = QtWidgets.QVBoxLayout(grp_rl)

        param_bar = QtWidgets.QHBoxLayout()
        param_bar.addWidget(QtWidgets.QLabel("<b>Kp:</b>"))
        self.in_kp = QtWidgets.QLineEdit(str(self.kp_val))
        self.in_kp.setMaximumWidth(90)
        param_bar.addWidget(self.in_kp)

        param_bar.addWidget(QtWidgets.QLabel("<b>Ki:</b>"))
        self.in_ki = QtWidgets.QLineEdit(str(self.ki_val))
        self.in_ki.setMaximumWidth(90)
        param_bar.addWidget(self.in_ki)

        param_bar.addWidget(QtWidgets.QLabel("<b>Kd:</b>"))
        self.in_kd = QtWidgets.QLineEdit(str(self.kd_val))
        self.in_kd.setMaximumWidth(90)
        param_bar.addWidget(self.in_kd)

        btn_calc_rl = QtWidgets.QPushButton("Hitung & Plot Root Locus")
        btn_calc_rl.setStyleSheet(
            "background-color: #0f766e; color: white; font-weight: bold; padding: 6px 14px;"
        )
        btn_calc_rl.clicked.connect(self.on_manual_pid_update)
        param_bar.addWidget(btn_calc_rl)
        param_bar.addStretch()
        rl_layout.addLayout(param_bar)

        self.rl_summary_label = QtWidgets.QLabel("")
        self.rl_summary_label.setStyleSheet(
            "color: #000000; font-size: 12px; padding: 6px; background-color: #f1f5f9; "
            "border: 1px solid #cbd5e1; border-radius: 4px;"
        )
        rl_layout.addWidget(self.rl_summary_label)

        rl_content_row = QtWidgets.QHBoxLayout()

        self.plot_rl = pg.PlotWidget()
        self.plot_rl.setTitle("Root Locus Sistem Diskrit + LPF (Bidang-Z)")
        self.plot_rl.setLabel("left", "Sumbu Imajiner Im(z)")
        self.plot_rl.setLabel("bottom", "Sumbu Real Re(z)")
        self.plot_rl.setAspectLocked(True)
        self.plot_rl.setXRange(-1.45, 1.45)
        self.plot_rl.setYRange(-1.45, 1.45)
        self.plot_rl.showGrid(x=True, y=True)
        self.plot_rl.addLegend(offset=(10, 10))

        self.plot_rl.addLine(x=0, pen=pg.mkPen("#94a3b8", width=1))
        self.plot_rl.addLine(y=0, pen=pg.mkPen("#94a3b8", width=1))

        th = np.linspace(0, 2 * np.pi, 300)
        self.plot_rl.plot(
            np.cos(th),
            np.sin(th),
            pen=pg.mkPen("#dc2626", width=2, style=QtCore.Qt.DashLine),
            name="Batas Stabilitas (|z| = 1)",
        )

        self.rl_locus_scatter = pg.ScatterPlotItem(
            size=4,
            brush=pg.mkBrush(59, 130, 246, 130),
            pen=None,
            name="Lintasan Pole (Gain 0 -> 2.2x)",
        )
        self.rl_poles_scatter = pg.ScatterPlotItem(
            size=14,
            brush=pg.mkBrush(220, 38, 38, 255),
            pen=pg.mkPen("#ffffff", width=1.5),
            symbol="x",
            name="Pole Loop Tertutup Aktif",
        )
        self.plot_rl.addItem(self.rl_locus_scatter)
        self.plot_rl.addItem(self.rl_poles_scatter)

        rl_content_row.addWidget(self.plot_rl, stretch=3)

        right_panel = QtWidgets.QVBoxLayout()

        self.pole_detail_box = QtWidgets.QTextEdit()
        self.pole_detail_box.setReadOnly(True)
        self.pole_detail_box.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 12px; "
            "background-color: #0f172a; color: #f8fafc; padding: 8px; border-radius: 4px;"
        )
        self.pole_detail_box.setMaximumHeight(185)
        right_panel.addWidget(self.pole_detail_box)

        self.rl_explanation_box = QtWidgets.QLabel(
            "<b>Penjelasan Lengkap Cara Membaca Root Locus (Bidang-Z + LPF):</b><br><br>"
            "<b>1. Syarat Kestabilan (Lingkaran Satuan |z| = 1):</b><br>"
            "- <b>STABIL (|z| &lt; 1):</b> Seluruh tanda <b>X merah</b> (pole loop tertutup) berada "
            "<b>di dalam</b> lingkaran putus-putus merah.<br>"
            "- <b>STABIL MARGINAL (|z| = 1):</b> Minimal satu pole menyentuh lingkaran satuan.<br>"
            "- <b>TIDAK STABIL (|z| &gt; 1):</b> Minimal satu pole keluar dari lingkaran satuan.<br><br>"
            "<b>2. Efek Low-Pass Filter (alpha = 0.85) pada Prediksi:</b><br>"
            "- Filter RPM menambahkan dinamika kutub di sekitar z = 0.85 sehingga prediksi "
            "lebih realistis dibanding model tanpa filter. Pada sinyal besar, saturasi PWM (0-255) "
            "dan gesekan motor tetap membatasi amplitudo aktual."
        )
        self.rl_explanation_box.setStyleSheet(
            "color: #1e293b; font-size: 11.5px; padding: 9px; background-color: #fefce8; "
            "border: 1px solid #fde047; border-radius: 4px;"
        )
        self.rl_explanation_box.setWordWrap(True)
        right_panel.addWidget(self.rl_explanation_box, stretch=1)

        rl_content_row.addLayout(right_panel, stretch=3)
        rl_layout.addLayout(rl_content_row, stretch=1)

        layout.addWidget(grp_rl, stretch=4)

    def execute_manual_pid_and_predict(self):
        try:
            rpm_sp = float(self.in_t1_rpm.text())
            kp = float(self.in_t1_kp.text())
            ki = float(self.in_t1_ki.text())
            kd = float(self.in_t1_kd.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(
                self, "Input Error", "Pastikan Target RPM, Kp, Ki, dan Kd berupa angka valid!"
            )
            return

        if rpm_sp < 0:
            QtWidgets.QMessageBox.warning(
                self, "Input Error", "Target RPM tidak boleh negatif."
            )
            return

        self.target_rpm_val = rpm_sp
        self.kp_val = kp
        self.ki_val = ki
        self.kd_val = kd

        self.in_kp.setText(str(kp))
        self.in_ki.setText(str(ki))
        self.in_kd.setText(str(kd))

        y_upper = max(500.0, rpm_sp * 1.45)
        self.plot_realtime.setYRange(0, y_upper)
        self.plot_capture.setYRange(0, y_upper)

        self.update_root_locus_plot()

        self.reset_all_graphs(
            f"Eksekusi Manual: Target={rpm_sp:.0f} RPM | Kp={kp}, Ki={ki}, Kd={kd}"
        )

        if ser and ser.is_open:
            cmd = f"SET,{rpm_sp:.2f},{kp:.6f},{ki:.6f},{kd:.6f}\n"
            try:
                ser.write(cmd.encode("utf-8"))
                ser.flush()
            except Exception as e:
                QtWidgets.QMessageBox.warning(
                    self, "Serial Error", f"Gagal mengirim data ke Arduino: {e}"
                )
        else:
            self.info_label.setText(
                f"Status: Simulasi Prediksi (Serial Offline) | Target={rpm_sp:.0f} RPM | "
                f"Kp={kp}, Ki={ki}, Kd={kd}"
            )

    def analyze_empirical_stability(self):
        if len(self.rpm_data) < 40:
            self.emp_stability_label.setText(
                "<b>Status Kestabilan Respon Aktual:</b> Data belum mencukupi (tunggu minimal 0.4 detik)."
            )
            return

        t = np.arange(len(self.rpm_data)) * TS
        y = np.array(self.rpm_data, dtype=float)
        sp = np.array(self.sp_data, dtype=float)
        target_sp = sp[-1]

        self.curve_osc_sp.setData(t, sp)
        self.curve_osc_rpm.setData(t, y)

        peak_indices = []
        for i in range(2, len(y) - 2):
            if y[i] > y[i - 1] and y[i] >= y[i + 1] and y[i] > target_sp * 0.5:
                if len(peak_indices) == 0 or (i - peak_indices[-1]) >= 4:
                    peak_indices.append(i)

        if len(peak_indices) > 0:
            t_peaks = t[peak_indices]
            y_peaks = y[peak_indices]
            self.scatter_osc_peaks.setData(t_peaks, y_peaks)
            self.curve_osc_env.setData(t_peaks, y_peaks)
        else:
            self.scatter_osc_peaks.setData([], [])
            self.curve_osc_env.setData([], [])

        y_tail = y[-25:]
        std_tail = float(np.std(y_tail))
        y_ss = float(np.mean(y_tail))
        ess = abs(target_sp - y_ss)

        if np.max(y) > target_sp * 2.2 or std_tail > 25.0:
            if len(peak_indices) >= 3 and (y[peak_indices[-1]] > y[peak_indices[0]] * 1.05):
                status_plain = "TIDAK STABIL (Amplitudo Osilasi Membesar / Divergen)"
                status_html = "<span style='color:#dc2626;'>TIDAK STABIL (Amplitudo Osilasi Membesar / Divergen)</span>"
                zeta_str = "zeta < 0 (Tidak Teredam)"
            else:
                status_plain = "STABIL MARGINAL / OSILASI BERKELANJUTAN (Limit Cycle)"
                status_html = "<span style='color:#d97706;'>STABIL MARGINAL / OSILASI BERKELANJUTAN (Limit Cycle)</span>"
                zeta_str = "zeta ~ 0 (Osilasi Konstan)"
        elif len(peak_indices) >= 2:
            a1 = abs(y[peak_indices[0]] - y_ss)
            a2 = abs(y[peak_indices[1]] - y_ss)
            t_osc = (peak_indices[1] - peak_indices[0]) * TS
            f_osc = 1.0 / t_osc if t_osc > 0 else 0.0

            if a1 > 1.0 and a2 > 0.1 and a1 > a2:
                delta = np.log(a1 / a2)
                zeta = delta / np.sqrt((2.0 * np.pi) ** 2 + delta ** 2)
                status_plain = "STABIL ASIMTOTIK (Underdamped Teredam)"
                status_html = "<span style='color:#15803d;'>STABIL ASIMTOTIK (Underdamped Teredam)</span>"
                zeta_str = f"zeta = {zeta:.3f} | T_osc = {t_osc:.3f} s (f = {f_osc:.2f} Hz)"
            elif a2 >= a1 * 0.95 and a1 > 3.0:
                status_plain = "STABIL MARGINAL (Amplitudo Puncak Tidak Mengecil)"
                status_html = "<span style='color:#d97706;'>STABIL MARGINAL (Amplitudo Puncak Tidak Mengecil)</span>"
                zeta_str = f"zeta ~ 0 | T_osc = {t_osc:.3f} s (f = {f_osc:.2f} Hz)"
            else:
                status_plain = "STABIL ASIMTOTIK (Teredam Baik)"
                status_html = "<span style='color:#15803d;'>STABIL ASIMTOTIK (Teredam Baik)</span>"
                zeta_str = "zeta > 0.7 (Overdamped / Critically Damped)"
        else:
            if ess < target_sp * 0.25 and std_tail < 5.0:
                status_plain = "STABIL ASIMTOTIK (Monotonik / Tanpa Osilasi)"
                status_html = "<span style='color:#15803d;'>STABIL ASIMTOTIK (Monotonik / Tanpa Osilasi)</span>"
                zeta_str = "zeta >= 1.0 (Overdamped / Critically Damped)"
            else:
                status_plain = "STABIL TERBATAS / BIBO (Terdapat Steady-State Error)"
                status_html = "<span style='color:#15803d;'>STABIL TERBATAS / BIBO (Terdapat Steady-State Error)</span>"
                zeta_str = "Respon lambat / teredam penuh"

        self.last_emp_summary = (
            f"Status: {status_plain} | {zeta_str} | StdDev SS: {std_tail:.2f} RPM | e_ss: {ess:.2f} RPM"
        )

        self.emp_stability_label.setText(
            f"<b>Status Kestabilan Respon Aktual:</b> {status_html}<br>"
            f"- <b>Karakteristik Redaman:</b> {zeta_str} | "
            f"- <b>Fluktuasi Steady-State (Std Dev):</b> {std_tail:.2f} RPM | "
            f"- <b>Steady-State Error (e_ss):</b> {ess:.2f} RPM"
        )

    def on_manual_pid_update(self):
        try:
            self.kp_val = float(self.in_kp.text())
            self.ki_val = float(self.in_ki.text())
            self.kd_val = float(self.in_kd.text())

            self.in_t1_kp.setText(str(self.kp_val))
            self.in_t1_ki.setText(str(self.ki_val))
            self.in_t1_kd.setText(str(self.kd_val))

            self.update_root_locus_plot()
        except ValueError:
            QtWidgets.QMessageBox.warning(
                self, "Input Error", "Masukkan angka valid untuk Kp, Ki, dan Kd."
            )

    def compute_closed_loop_poly(self, kp, ki, kd):
        b0_eff = B0 * (1.0 - ALPHA)
        if np.isclose(ki, 0.0) and np.isclose(kd, 0.0):
            p_plant_lpf = np.convolve([1.0, -A1], [1.0, -ALPHA])
            poly = p_plant_lpf.copy()
            poly[-1] += kp * b0_eff
            return poly
        elif np.isclose(kd, 0.0):
            den = np.convolve(np.convolve([1.0, -1.0], [1.0, -A1]), [1.0, -ALPHA])
            num = np.array([0.0, 0.0, (kp + ki * TS) * b0_eff, -kp * b0_eff])
            return den + num
        else:
            c2 = kp + ki * TS + (kd / TS)
            c1 = -(kp + 2.0 * (kd / TS))
            c0 = kd / TS
            den = np.convolve(
                np.convolve(np.convolve([1.0, 0.0], [1.0, -1.0]), [1.0, -A1]),
                [1.0, -ALPHA],
            )
            num = np.array([0.0, 0.0, c2 * b0_eff, c1 * b0_eff, c0 * b0_eff])
            return den + num

    def update_root_locus_plot(self):
        kp, ki, kd = self.kp_val, self.ki_val, self.kd_val
        poly_z = self.compute_closed_loop_poly(kp, ki, kd)
        roots = np.roots(poly_z)
        magnitudes = np.abs(roots)
        max_z = float(np.max(magnitudes)) if len(roots) > 0 else 0.0
        self.current_max_z = max_z

        locus_pts = []
        for k_s in np.linspace(0.01, 2.2, 120):
            ratio = k_s / kp if kp > 1e-6 else k_s
            r_k = np.roots(self.compute_closed_loop_poly(k_s, ki * ratio, kd * ratio))
            for r in r_k:
                locus_pts.append({"pos": (r.real, r.imag)})

        self.rl_locus_scatter.setData(locus_pts)
        self.rl_poles_scatter.setData([{"pos": (r.real, r.imag)} for r in roots])

        if max_z < 0.995:
            status_plain = "STABIL (Semua Pole di Dalam Lingkaran Satuan |z| < 1)"
            status_html = "<span style='color:#15803d;'><b>STABIL</b> (|z|_max &lt; 1)</span>"
            bg_pred = "#dcfce7"
            border_pred = "#22c55e"
            self.current_z_note = "Stabil"
            z_card_color = "#15803d"
        elif max_z <= 1.005:
            status_plain = "STABIL MARGINAL (Pole Tepat di Lingkaran Satuan |z| ≈ 1)"
            status_html = "<span style='color:#d97706;'><b>STABIL MARGINAL</b> (|z|_max ≈ 1)</span>"
            bg_pred = "#fef3c7"
            border_pred = "#f59e0b"
            self.current_z_note = "Osilasi / Marginal"
            z_card_color = "#d97706"
        else:
            status_plain = "TIDAK STABIL (Ada Pole di Luar Lingkaran Satuan |z| > 1)"
            status_html = "<span style='color:#dc2626;'><b>TIDAK STABIL</b> (|z|_max &gt; 1)</span>"
            bg_pred = "#fee2e2"
            border_pred = "#ef4444"
            self.current_z_note = "Tidak Stabil"
            z_card_color = "#dc2626"

        self.lbl_card_zmax.setText(f"{max_z:.4f} ({self.current_z_note})")
        self.lbl_card_zmax.setStyleSheet(
            f"color: {z_card_color}; font-size: 14px; font-weight: bold; border: none;"
        )

        has_imag = any(abs(r.imag) > 1e-4 for r in roots)
        has_neg_real = any(r.real < -1e-4 for r in roots)
        if max_z >= 1.005:
            char_pred = "Respon divergen / osilasi membesar"
        elif has_neg_real:
            char_pred = "Terdapat osilasi frekuensi tinggi (ringing)"
        elif has_imag:
            char_pred = "Underdamped (ada overshoot & osilasi teredam)"
        else:
            char_pred = "Overdamped / Monotonik (tanpa osilasi)"

        detail_lines = [
            f"POLE LOOP TERTUTUP + LPF (alpha={ALPHA}, Kp={kp}, Ki={ki}, Kd={kd})",
            "-" * 58,
        ]
        for idx, (r, mag) in enumerate(zip(roots, magnitudes), start=1):
            ang_deg = np.degrees(np.angle(r))
            posisi = (
                "DALAM (Stabil)"
                if mag < 0.995
                else ("BATAS (Marginal)" if mag <= 1.005 else "LUAR (Tidak Stabil)")
            )
            detail_lines.append(
                f"Pole z{idx}: {r.real:+.4f} {r.imag:+.4f}j | |z|={mag:.4f} | Sudut={ang_deg:+6.1f} deg -> {posisi}"
            )
        detail_lines.append("-" * 58)
        detail_lines.append(f"Prediksi Karakteristik: {char_pred}")
        self.pole_detail_box.setPlainText("\n".join(detail_lines))

        self.last_rl_summary = (
            f"{status_plain} | |z|_max = {max_z:.4f} | Prediksi: {char_pred} "
            f"(Kp={kp}, Ki={ki}, Kd={kd}, alpha={ALPHA})"
        )

        summary_html = (
            f"<b>Prediksi Kestabilan Root Locus (+LPF):</b> {status_html} | "
            f"<b>|z|_max:</b> {max_z:.4f} | "
            f"<b>Prediksi Karakteristik Respon:</b> {char_pred} "
            f"<i>(Kp={kp}, Ki={ki}, Kd={kd})</i>"
        )

        self.rl_summary_label.setText(summary_html)
        self.t1_rl_pred_label.setText(summary_html)
        self.t1_rl_pred_label.setStyleSheet(
            f"color: #0f172a; font-size: 12px; padding: 6px 8px; "
            f"background-color: {bg_pred}; border: 1.5px solid {border_pred}; border-radius: 4px;"
        )

    def save_report_files(self):
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default_base = f"laporan_root_locus_pid_{stamp}"
        file_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Simpan Laporan Praktikum (Menghasilkan .TXT dan .CSV)",
            default_base,
            "Report Files (*.txt *.csv);;All Files (*)",
        )
        if not file_path:
            return

        base = re.sub(r"\.(txt|csv)$", "", file_path, flags=re.IGNORECASE)
        txt_path = f"{base}.txt"
        csv_path = f"{base}.csv"

        try:
            with open(txt_path, "w", encoding="utf-8") as f_txt:
                f_txt.write("=== LAPORAN ANALISIS RESPON & KESTABILAN ROOT LOCUS (BIDANG-Z + LPF) ===\n")
                f_txt.write(f"Waktu Cetak : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f_txt.write(
                    f"Parameter   : Target={self.target_rpm_val} RPM, "
                    f"Kp={self.kp_val}, Ki={self.ki_val}, Kd={self.kd_val}, Ts={TS}s, alpha={ALPHA}\n\n"
                )
                f_txt.write("[1] RINGKASAN SNAPSHOT TRANSIEN & STEADY-STATE\n")
                f_txt.write(self.last_snap_summary + "\n\n")
                f_txt.write("[2] ANALISIS KESTABILAN EMPIRIS (GRAFIK RESPON AKTUAL)\n")
                f_txt.write(self.last_emp_summary + "\n\n")
                f_txt.write("[3] ANALISIS KESTABILAN ROOT LOCUS (BIDANG-Z + LPF)\n")
                f_txt.write(self.last_rl_summary + "\n")
                f_txt.write(self.pole_detail_box.toPlainText() + "\n")

            with open(csv_path, "w", encoding="utf-8") as f_csv:
                f_csv.write("sample,time_s,setpoint_rpm,actual_rpm\n")
                for idx, (sp_v, rpm_v) in enumerate(zip(self.sp_data, self.rpm_data)):
                    f_csv.write(f"{idx + 1},{idx * TS:.3f},{sp_v},{rpm_v}\n")

            QtWidgets.QMessageBox.information(
                self,
                "Berhasil Disimpan",
                f"Laporan tersimpan di:\n- {txt_path}\n- {csv_path}",
            )
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, "Gagal Menyimpan", f"Error: {e}")

    def reset_all_graphs(self, info_msg="Arduino Direset - Memulai Ulang..."):
        self.x_data.clear()
        self.sp_data.clear()
        self.rpm_data.clear()
        self.counter = 0

        self.curve_rt_sp.setData([], [])
        self.curve_rt_rpm.setData([], [])
        self.peak_scatter_rt.setData([], [])

        self.lbl_card_tr.setText("0.000 s")
        self.lbl_card_os.setText("0.00 %")
        self.lbl_card_ts.setText("0.000 s")
        self.lbl_card_ess.setText("0.00 RPM")

        self.clear_snapshot()
        self.info_label.setText(
            f"Status: {info_msg} | Tipe Respon: - | Peak: - | "
            f"tr: 0.000s | %OS: 0.00% | ts: 0.000s | ess: 0.00 RPM"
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
                self.reset_all_graphs(f"Arduino Reset Terdeteksi ({line})")
                m_kp = re.search(r"Kp:\s*([-+]?\d*\.?\d+)", line)
                m_ki = re.search(r"Ki:\s*([-+]?\d*\.?\d+)", line)
                m_kd = re.search(r"Kd:\s*([-+]?\d*\.?\d+)", line)
                if m_kp and m_ki and m_kd:
                    self.kp_val = float(m_kp.group(1))
                    self.ki_val = float(m_ki.group(1))
                    self.kd_val = float(m_kd.group(1))
                    self.in_kp.setText(str(self.kp_val))
                    self.in_ki.setText(str(self.ki_val))
                    self.in_kd.setText(str(self.kd_val))
                    self.in_t1_kp.setText(str(self.kp_val))
                    self.in_t1_ki.setText(str(self.ki_val))
                    self.in_t1_kd.setText(str(self.kd_val))
                    self.update_root_locus_plot()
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
                current_sp = self.sp_data[-1]
                max_rpm = max(self.rpm_data)
                max_idx = self.rpm_data.index(max_rpm)
                self.peak_scatter_rt.setData([self.x_data[max_idx]], [max_rpm])

                steady_rpm = np.mean(self.rpm_data[-25:])
                rise_time, overshoot_pct, settling_time, ess = self._compute_transient_metrics(
                    self.sp_data, self.rpm_data
                )

                self.lbl_card_tr.setText(f"{rise_time:.3f} s")
                self.lbl_card_os.setText(f"{overshoot_pct:.2f} %")
                self.lbl_card_ts.setText(f"{settling_time:.3f} s")
                self.lbl_card_ess.setText(f"{ess:.2f} RPM")

                if overshoot_pct > 3.0:
                    resp_type = f"Underdamped (Overshoot: {overshoot_pct:.1f}%)"
                elif steady_rpm < current_sp * 0.85 and self.counter > 80:
                    resp_type = "Overdamped (Lambat)"
                else:
                    resp_type = "Critically Damped / Stabil"

                self.info_label.setText(
                    f"Status: Berjalan | Tipe Respon: <span style='color:#0044cc;'>{resp_type}</span> | "
                    f"Peak: <span style='color:#cc0000;'>{max_rpm:.1f} RPM</span> | "
                    f"tr: <span style='color:#1d4ed8;'>{rise_time:.3f}s</span> | "
                    f"%OS: <span style='color:#dc2626;'>{overshoot_pct:.2f}%</span> | "
                    f"ts: <span style='color:#0f766e;'>{settling_time:.3f}s</span> | "
                    f"ess: <span style='color:#15803d;'>{ess:.2f} RPM</span>"
                )

                if self.tabs.currentIndex() == 1 and self.counter % 20 == 0:
                    self.analyze_empirical_stability()

    def take_snapshot(self):
        if len(self.rpm_data) > 20:
            self.curve_cap_sp.setData(self.x_data, self.sp_data)
            self.curve_cap_rpm.setData(self.x_data, self.rpm_data)

            max_rpm = max(self.rpm_data)
            max_idx = self.rpm_data.index(max_rpm)
            self.peak_scatter_cap.setData([self.x_data[max_idx]], [max_rpm])

            sp = self.sp_data[-1]
            ss_val = np.mean(self.rpm_data[-25:])
            rise_time, overshoot_pct, settling_time, ess = self._compute_transient_metrics(
                self.sp_data, self.rpm_data
            )

            resp_label = (
                "Underdamped"
                if overshoot_pct > 3
                else ("Overdamped" if ss_val < sp * 0.85 else "Critically Damped")
            )

            self.last_snap_summary = (
                f"Tipe Respon: {resp_label} | Tr (10-90%): {rise_time:.3f}s | "
                f"Ts (±2%): {settling_time:.3f}s | Overshoot: {overshoot_pct:.2f}% "
                f"(Peak: {max_rpm:.1f} RPM) | e_ss: {ess:.2f} RPM"
            )

            analysis_text = (
                f"<b>Hasil Analisis Snapshot Terperinci:</b><br>"
                f"- <b>Tipe Respon:</b> {resp_label}<br>"
                f"- <b>Rise Time (Tr 10%-90%):</b> <span style='color:#0044cc;'><b>{rise_time:.3f} detik</b></span> | "
                f"- <b>Settling Time (Ts ±2%):</b> <span style='color:#0044cc;'><b>{settling_time:.3f} detik</b></span><br>"
                f"- <b>Overshoot:</b> <span style='color:#cc0000;'><b>{overshoot_pct:.2f}%</b></span> (Peak: {max_rpm:.1f} RPM) | "
                f"- <b>Steady-State Error (e_ss):</b> <span style='color:#006600;'><b>{ess:.2f} RPM</b></span>"
            )
            self.analysis_label.setText(analysis_text)
            self.analyze_empirical_stability()
        else:
            QtWidgets.QMessageBox.warning(
                self, "Peringatan", "Data belum cukup untuk dianalisis!"
            )

    def clear_snapshot(self):
        self.curve_cap_sp.setData([], [])
        self.curve_cap_rpm.setData([], [])
        self.peak_scatter_cap.setData([], [])
        self.analysis_label.setText(
            "<b>Hasil Analisis Snapshot:</b> Dibersihkan. Silakan tangkap ulang"
            " grafik."
        )

    def closeEvent(self, event):
        if ser and ser.is_open:
            ser.close()
        event.accept()


if __name__ == "__main__":
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv)
    window = RealtimePIDApp()
    window.show()
    sys.exit(app.exec_())