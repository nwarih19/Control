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
ALPHA_LPF = 0.85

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


class RealtimeLeadLagApp(QtWidgets.QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            "Analisis Respon & Kestabilan Root Locus Kompensator Lead-Lag (Bidang-Z + LPF)"
        )
        self.resize(1320, 960)

        # Parameter default Kompensator Lead-Lag
        self.target_rpm_val = 200.0
        self.kc_val = 1.50
        self.t1_val = TAU
        self.alpha_val = 0.35
        self.t2_val = 0.1200
        self.beta_val = 8.0

        # Parameter Auto-Tuning (Frekuensi & Phase Margin)
        self.wc_target_val = 18.0   # rad/s (frekuensi crossover target)
        self.pm_target_val = 65.0   # derajat (phase margin target -> respons teredam & cepat)
        self.auto_mode_val = "LEADLAG"

        # Nilai metrik real-time & Root Locus terbaru
        self.current_max_z = 0.0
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
        self.tabs.addTab(self.tab_monitoring, "Tab 1: Monitoring Real-Time & Eksekusi Lead-Lag")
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

    @staticmethod
    def calculate_step_metrics(sp_list, rpm_list, dt=TS):
        """Menghitung metrik kinerja transien & steady-state: tr, %OS, ts, ess, ss_val, max_rpm."""
        sp = float(sp_list[-1])
        rpm_arr = np.array(rpm_list, dtype=float)
        max_rpm = float(np.max(rpm_arr))
        max_idx = int(np.argmax(rpm_arr))

        tail_len = min(25, len(rpm_arr))
        ss_val = float(np.mean(rpm_arr[-tail_len:]))
        ess = abs(sp - ss_val)

        overshoot_pct = ((max_rpm - sp) / sp) * 100.0 if sp > 0 else 0.0
        if overshoot_pct < 0.0:
            overshoot_pct = 0.0

        # Rise Time (10% - 90% terhadap nilai steady-state)
        if ss_val > 1.0:
            y_10 = 0.1 * ss_val
            y_90 = 0.9 * ss_val
            t_10, t_90 = None, None
            for i, val in enumerate(rpm_arr):
                if t_10 is None and val >= y_10:
                    t_10 = i * dt
                if t_90 is None and val >= y_90:
                    t_90 = i * dt
                    break
            rise_time = (t_90 - t_10) if (t_10 is not None and t_90 is not None) else 0.0
        else:
            rise_time = 0.0

        # Settling Time (pita toleransi +-2% terhadap nilai steady-state)
        band = max(0.02 * abs(ss_val), 0.5)
        settling_idx = len(rpm_arr) - 1
        for i in range(len(rpm_arr) - 1, -1, -1):
            if abs(rpm_arr[i] - ss_val) > band:
                settling_idx = min(i + 1, len(rpm_arr) - 1)
                break
        settling_time = settling_idx * dt

        return {
            "sp": sp,
            "max_rpm": max_rpm,
            "max_idx": max_idx,
            "ss_val": ss_val,
            "tr": rise_time,
            "os_pct": overshoot_pct,
            "ts": settling_time,
            "ess": ess,
        }

    def setup_tab_monitoring(self):
        layout = QtWidgets.QVBoxLayout(self.tab_monitoring)

        ctrl_group = QtWidgets.QGroupBox(
            "Panel Kontrol Kompensator Lead-Lag, Auto-Tuning (wc & PM) & Prediksi Root Locus"
        )
        ctrl_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 12.5px; }")
        ctrl_vbox = QtWidgets.QVBoxLayout(ctrl_group)

        # Baris 1: Preset Cepat & Auto-Tuning Sistematis
        auto_row = QtWidgets.QHBoxLayout()
        auto_row.addWidget(QtWidgets.QLabel("<b>Preset Cepat:</b>"))

        btn_preset_lead = QtWidgets.QPushButton("Lead")
        btn_preset_lead.setStyleSheet("background-color: #2563eb; color: white; font-weight: bold; padding: 4px 10px;")
        btn_preset_lead.clicked.connect(lambda: self.apply_preset("LEAD"))
        auto_row.addWidget(btn_preset_lead)

        btn_preset_lag = QtWidgets.QPushButton("Lag")
        btn_preset_lag.setStyleSheet("background-color: #7c3aed; color: white; font-weight: bold; padding: 4px 10px;")
        btn_preset_lag.clicked.connect(lambda: self.apply_preset("LAG"))
        auto_row.addWidget(btn_preset_lag)

        btn_preset_leadlag = QtWidgets.QPushButton("Lead-Lag")
        btn_preset_leadlag.setStyleSheet("background-color: #059669; color: white; font-weight: bold; padding: 4px 10px;")
        btn_preset_leadlag.clicked.connect(lambda: self.apply_preset("LEADLAG"))
        auto_row.addWidget(btn_preset_leadlag)

        auto_row.addWidget(QtWidgets.QLabel("   |   <b>Auto-Tune wc (rad/s):</b>"))
        self.in_wc = QtWidgets.QLineEdit(str(self.wc_target_val))
        self.in_wc.setMaximumWidth(60)
        auto_row.addWidget(self.in_wc)

        auto_row.addWidget(QtWidgets.QLabel("<b>Target PM (deg):</b>"))
        self.in_pm = QtWidgets.QLineEdit(str(self.pm_target_val))
        self.in_pm.setMaximumWidth(60)
        auto_row.addWidget(self.in_pm)

        self.combo_auto_type = QtWidgets.QComboBox()
        self.combo_auto_type.addItems(["LEADLAG", "LEAD", "LAG"])
        self.combo_auto_type.setCurrentText(self.auto_mode_val)
        auto_row.addWidget(self.combo_auto_type)

        btn_auto_tune = QtWidgets.QPushButton("Hitung Otomatis Lead-Lag")
        btn_auto_tune.setStyleSheet(
            "background-color: #b45309; color: #ffffff; font-weight: bold; padding: 5px 12px;"
        )
        btn_auto_tune.clicked.connect(self.auto_tune_lead_lag)
        auto_row.addWidget(btn_auto_tune)

        auto_row.addStretch()
        ctrl_vbox.addLayout(auto_row)

        # Baris 2: Input Parameter Kompensator
        input_row = QtWidgets.QHBoxLayout()

        input_row.addWidget(QtWidgets.QLabel("<b>Target RPM:</b>"))
        self.in_t1_rpm = QtWidgets.QLineEdit(str(self.target_rpm_val))
        self.in_t1_rpm.setMaximumWidth(65)
        input_row.addWidget(self.in_t1_rpm)

        input_row.addWidget(QtWidgets.QLabel("<b>Kc:</b>"))
        self.in_t1_kc = QtWidgets.QLineEdit(str(self.kc_val))
        self.in_t1_kc.setMaximumWidth(60)
        input_row.addWidget(self.in_t1_kc)

        input_row.addWidget(QtWidgets.QLabel("<b>T1 (Lead):</b>"))
        self.in_t1_t1 = QtWidgets.QLineEdit(str(self.t1_val))
        self.in_t1_t1.setMaximumWidth(65)
        input_row.addWidget(self.in_t1_t1)

        input_row.addWidget(QtWidgets.QLabel("<b>alpha (&lt;1):</b>"))
        self.in_t1_alpha = QtWidgets.QLineEdit(str(self.alpha_val))
        self.in_t1_alpha.setMaximumWidth(55)
        input_row.addWidget(self.in_t1_alpha)

        input_row.addWidget(QtWidgets.QLabel("<b>T2 (Lag):</b>"))
        self.in_t1_t2 = QtWidgets.QLineEdit(str(self.t2_val))
        self.in_t1_t2.setMaximumWidth(65)
        input_row.addWidget(self.in_t1_t2)

        input_row.addWidget(QtWidgets.QLabel("<b>beta (&gt;1):</b>"))
        self.in_t1_beta = QtWidgets.QLineEdit(str(self.beta_val))
        self.in_t1_beta.setMaximumWidth(55)
        input_row.addWidget(self.in_t1_beta)

        self.btn_exec_comp = QtWidgets.QPushButton(
            "Kirim ke Arduino & Eksekusi Prediksi Root Locus"
        )
        self.btn_exec_comp.setStyleSheet(
            "background-color: #0f766e; color: #ffffff; font-weight: bold;"
            " font-size: 12px; padding: 7px 12px;"
        )
        self.btn_exec_comp.clicked.connect(self.execute_compensator_and_predict)
        input_row.addWidget(self.btn_exec_comp)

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

        # Panel Kartu Metrik Real-Time (tr, %OS, ts, ess, |z|_max) di Tab 1
        metrics_group = QtWidgets.QGroupBox(
            "Parameter Kinerja Sistem Real-Time (tr, %OS, ts, ess, & |z|_max)"
        )
        metrics_group.setStyleSheet("QGroupBox { font-weight: bold; font-size: 12px; }")
        metrics_grid = QtWidgets.QHBoxLayout(metrics_group)

        def make_metric_card(title, default_val, accent_color):
            frame = QtWidgets.QFrame()
            frame.setStyleSheet(
                f"QFrame {{ background-color: #ffffff; border: 1.5px solid {accent_color}; border-radius: 6px; }}"
            )
            vbox = QtWidgets.QVBoxLayout(frame)
            vbox.setContentsMargins(8, 5, 8, 5)
            vbox.setSpacing(2)
            lbl_title = QtWidgets.QLabel(title)
            lbl_title.setAlignment(QtCore.Qt.AlignCenter)
            lbl_title.setStyleSheet("color: #475569; font-size: 11px; font-weight: bold; border: none;")
            lbl_val = QtWidgets.QLabel(default_val)
            lbl_val.setAlignment(QtCore.Qt.AlignCenter)
            lbl_val.setStyleSheet(f"color: {accent_color}; font-size: 15px; font-weight: bold; border: none;")
            vbox.addWidget(lbl_title)
            vbox.addWidget(lbl_val)
            return frame, lbl_val

        card_tr, self.lbl_metric_tr = make_metric_card("Rise Time (tr 10-90%)", "- s", "#1d4ed8")
        card_os, self.lbl_metric_os = make_metric_card("Overshoot (%OS)", "- %", "#dc2626")
        card_ts, self.lbl_metric_ts = make_metric_card("Settling Time (ts ±2%)", "- s", "#0f766e")
        card_ess, self.lbl_metric_ess = make_metric_card("Steady-State Error (ess)", "- RPM", "#15803d")
        card_zmax, self.lbl_metric_zmax = make_metric_card("Pole Maksimum (|z|_max)", "- (Stabil < 1)", "#7c3aed")

        metrics_grid.addWidget(card_tr)
        metrics_grid.addWidget(card_os)
        metrics_grid.addWidget(card_ts)
        metrics_grid.addWidget(card_ess)
        metrics_grid.addWidget(card_zmax)

        layout.addWidget(metrics_group)

        self.info_label = QtWidgets.QLabel(
            "Status: Menunggu Data Serial... | Tipe Respon: - | tr: - | %OS: - | ts: - | ess: - | |z|_max: -"
        )
        self.info_label.setStyleSheet(
            "color: #000000; font-size: 12.5px; font-weight: bold; padding: 6px; "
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
                " Time, Overshoot, e_ss, & |z|_max)</b>"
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
            " tombol 'Tangkap & Bekukan' untuk melihat tr, %OS, ts, ess, dan |z|_max."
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
            f"2. Analisis Kestabilan Model Matematis: Root Locus Kompensator Lead-Lag (Bidang-Z + LPF alpha={ALPHA_LPF})"
        )
        grp_rl.setStyleSheet("QGroupBox { font-weight: bold; font-size: 13px; }")
        rl_layout = QtWidgets.QVBoxLayout(grp_rl)

        param_bar = QtWidgets.QHBoxLayout()
        param_bar.addWidget(QtWidgets.QLabel("<b>Kc:</b>"))
        self.in_kc = QtWidgets.QLineEdit(str(self.kc_val))
        self.in_kc.setMaximumWidth(70)
        param_bar.addWidget(self.in_kc)

        param_bar.addWidget(QtWidgets.QLabel("<b>T1:</b>"))
        self.in_t1 = QtWidgets.QLineEdit(str(self.t1_val))
        self.in_t1.setMaximumWidth(75)
        param_bar.addWidget(self.in_t1)

        param_bar.addWidget(QtWidgets.QLabel("<b>alpha:</b>"))
        self.in_alpha = QtWidgets.QLineEdit(str(self.alpha_val))
        self.in_alpha.setMaximumWidth(65)
        param_bar.addWidget(self.in_alpha)

        param_bar.addWidget(QtWidgets.QLabel("<b>T2:</b>"))
        self.in_t2 = QtWidgets.QLineEdit(str(self.t2_val))
        self.in_t2.setMaximumWidth(75)
        param_bar.addWidget(self.in_t2)

        param_bar.addWidget(QtWidgets.QLabel("<b>beta:</b>"))
        self.in_beta = QtWidgets.QLineEdit(str(self.beta_val))
        self.in_beta.setMaximumWidth(65)
        param_bar.addWidget(self.in_beta)

        btn_calc_rl = QtWidgets.QPushButton("Hitung & Plot Root Locus")
        btn_calc_rl.setStyleSheet(
            "background-color: #0f766e; color: white; font-weight: bold; padding: 6px 14px;"
        )
        btn_calc_rl.clicked.connect(self.on_manual_comp_update)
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
        self.plot_rl.setTitle("Root Locus Sistem Diskrit Kompensator Lead-Lag + LPF (Bidang-Z)")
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
            name="Lintasan Pole (Kc: 0 -> 3.0x)",
        )
        self.rl_zeros_scatter = pg.ScatterPlotItem(
            size=11,
            brush=pg.mkBrush(16, 185, 129, 220),
            pen=pg.mkPen("#065f46", width=1.5),
            symbol="o",
            name="Zero Kompensator (z-plane)",
        )
        self.rl_poles_scatter = pg.ScatterPlotItem(
            size=14,
            brush=pg.mkBrush(220, 38, 38, 255),
            pen=pg.mkPen("#ffffff", width=1.5),
            symbol="x",
            name="Pole Loop Tertutup Aktif",
        )
        self.plot_rl.addItem(self.rl_locus_scatter)
        self.plot_rl.addItem(self.rl_zeros_scatter)
        self.plot_rl.addItem(self.rl_poles_scatter)

        rl_content_row.addWidget(self.plot_rl, stretch=3)

        right_panel = QtWidgets.QVBoxLayout()

        self.pole_detail_box = QtWidgets.QTextEdit()
        self.pole_detail_box.setReadOnly(True)
        self.pole_detail_box.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 12px; "
            "background-color: #0f172a; color: #f8fafc; padding: 8px; border-radius: 4px;"
        )
        self.pole_detail_box.setMaximumHeight(195)
        right_panel.addWidget(self.pole_detail_box)

        self.rl_explanation_box = QtWidgets.QLabel(
            "<b>Penjelasan Membaca Root Locus Kompensator Lead-Lag (Bidang-Z + LPF):</b><br><br>"
            "<b>1. Syarat Kestabilan (Lingkaran Satuan |z| = 1):</b><br>"
            "- <b>STABIL (|z| &lt; 1):</b> Seluruh tanda <b>X merah</b> (pole loop tertutup) berada "
            "<b>di dalam</b> lingkaran putus-putus merah.<br>"
            "- <b>TIDAK STABIL (|z| &gt; 1):</b> Minimal satu pole keluar dari lingkaran satuan.<br><br>"
            "<b>2. Pengaruh Parameter Lead-Lag pada Bidang-Z:</b><br>"
            "- <b>Blok Lead (alpha &lt; 1):</b> Mempercepat respons transien &amp; menambah phase margin.<br>"
            "- <b>Blok Lag (beta &gt; 1):</b> Meningkatkan gain frekuensi rendah untuk menekan e_ss."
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

    def auto_tune_lead_lag(self):
        try:
            wc = float(self.in_wc.text())
            pm_deg = float(self.in_pm.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(
                self, "Input Error", "Masukkan nilai angka valid untuk wc (rad/s) dan Target PM (deg)."
            )
            return

        if wc <= 0.5 or pm_deg <= 10.0 or pm_deg >= 120.0:
            QtWidgets.QMessageBox.warning(
                self, "Input Error", "Gunakan wc > 0.5 rad/s dan Target PM antara 10 hingga 120 derajat."
            )
            return

        mode = self.combo_auto_type.currentText()

        # Evaluasi respons frekuensi plant + LPF pada frekuensi wc
        s_jw = 1j * wc
        gp_jw = K_PLANT / (TAU * s_jw + 1.0)
        z_jw = np.exp(s_jw * TS)
        lpf_jw = ((1.0 - ALPHA_LPF) * z_jw) / (z_jw - ALPHA_LPF)
        plant_total_jw = gp_jw * lpf_jw

        phase_plant_deg = np.degrees(np.angle(plant_total_jw))
        # PM = 180 + angle(L(jw)) -> sudut kompensator yang dibutuhkan:
        needed_phase_deg = pm_deg - 180.0 - phase_plant_deg + 8.0

        # Konstanta waktu Lead: T1 = TAU (pole-zero cancellation plant)
        t1 = TAU

        if mode == "LEAD":
            phi_lead_deg = float(np.clip(needed_phase_deg, 5.0, 55.0))
            sin_phi = np.sin(np.radians(phi_lead_deg))
            alpha = float(np.clip((1.0 - sin_phi) / (1.0 + sin_phi), 0.12, 0.90))
            t2 = 0.1200
            beta = 1.0
        elif mode == "LAG":
            alpha = 1.0
            t2 = float(np.clip(8.0 / wc, 0.05, 0.50))
            beta = float(np.clip(1.0 + max(0.0, needed_phase_deg) * 0.25, 4.0, 15.0))
        else:  # LEADLAG
            phi_lead_deg = float(np.clip(needed_phase_deg + 6.0, 10.0, 52.0))
            sin_phi = np.sin(np.radians(phi_lead_deg))
            alpha = float(np.clip((1.0 - sin_phi) / (1.0 + sin_phi), 0.15, 0.85))
            t2 = float(np.clip(8.0 / wc, 0.05, 0.40))
            beta = 8.0

        # Hitung magnitudo kompensator tanpa Kc pada wc
        lead_jw = (t1 * s_jw + 1.0) / (alpha * t1 * s_jw + 1.0)
        lag_jw = (t2 * s_jw + 1.0) / (beta * t2 * s_jw + 1.0)
        mag_unscaled = abs(lead_jw * lag_jw * plant_total_jw)

        if mag_unscaled > 1e-6:
            kc = float(np.clip(1.0 / mag_unscaled, 0.25, 3.0))
        else:
            kc = 1.2

        self.kc_val = round(kc, 4)
        self.t1_val = round(t1, 4)
        self.alpha_val = round(alpha, 4)
        self.t2_val = round(t2, 4)
        self.beta_val = round(beta, 4)

        self.sync_inputs_from_state()
        self.update_root_locus_plot()

        QtWidgets.QMessageBox.information(
            self,
            "Auto-Tuning Lead-Lag Selesai",
            f"Mode: {mode} | wc={wc:.1f} rad/s, Target PM={pm_deg:.1f}°\n"
            f"Hasil Parameter:\n"
            f"  Kc    = {self.kc_val}\n"
            f"  T1    = {self.t1_val}\n"
            f"  alpha = {self.alpha_val}\n"
            f"  T2    = {self.t2_val}\n"
            f"  beta  = {self.beta_val}\n\n"
            f"Klik 'Kirim ke Arduino & Eksekusi Prediksi Root Locus' untuk menjalankan ke motor.",
        )

    def apply_preset(self, mode):
        if mode == "LEAD":
            self.kc_val, self.t1_val, self.alpha_val, self.t2_val, self.beta_val = 1.60, TAU, 0.35, 0.1200, 1.0
        elif mode == "LAG":
            self.kc_val, self.t1_val, self.alpha_val, self.t2_val, self.beta_val = 1.40, TAU, 1.00, 0.1200, 8.0
        else:  # LEADLAG
            self.kc_val, self.t1_val, self.alpha_val, self.t2_val, self.beta_val = 1.50, TAU, 0.35, 0.1200, 8.0

        self.sync_inputs_from_state()
        self.update_root_locus_plot()

    def sync_inputs_from_state(self):
        self.in_t1_kc.setText(str(self.kc_val))
        self.in_t1_t1.setText(str(self.t1_val))
        self.in_t1_alpha.setText(str(self.alpha_val))
        self.in_t1_t2.setText(str(self.t2_val))
        self.in_t1_beta.setText(str(self.beta_val))

        self.in_kc.setText(str(self.kc_val))
        self.in_t1.setText(str(self.t1_val))
        self.in_alpha.setText(str(self.alpha_val))
        self.in_t2.setText(str(self.t2_val))
        self.in_beta.setText(str(self.beta_val))

    def execute_compensator_and_predict(self):
        try:
            rpm_sp = float(self.in_t1_rpm.text())
            kc = float(self.in_t1_kc.text())
            t1 = float(self.in_t1_t1.text())
            alpha = float(self.in_t1_alpha.text())
            t2 = float(self.in_t1_t2.text())
            beta = float(self.in_t1_beta.text())
        except ValueError:
            QtWidgets.QMessageBox.warning(
                self, "Input Error", "Pastikan semua parameter berupa angka valid!"
            )
            return

        if rpm_sp < 0 or kc < 0 or t1 < 0 or alpha <= 0 or t2 < 0 or beta <= 0:
            QtWidgets.QMessageBox.warning(
                self, "Input Error", "Pastikan RPM/Kc/T1/T2 >= 0 serta alpha dan beta > 0."
            )
            return

        self.target_rpm_val = rpm_sp
        self.kc_val = kc
        self.t1_val = t1
        self.alpha_val = alpha
        self.t2_val = t2
        self.beta_val = beta

        self.sync_inputs_from_state()

        y_upper = max(500.0, rpm_sp * 1.45)
        self.plot_realtime.setYRange(0, y_upper)
        self.plot_capture.setYRange(0, y_upper)

        self.update_root_locus_plot()

        self.reset_all_graphs(
            f"Eksekusi Lead-Lag: Target={rpm_sp:.0f} RPM | Kc={kc}, T1={t1}, alpha={alpha}, T2={t2}, beta={beta}"
        )

        if ser and ser.is_open:
            cmd = f"SET,{rpm_sp:.2f},{kc:.6f},{t1:.6f},{alpha:.6f},{t2:.6f},{beta:.6f}\n"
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
                f"Kc={kc}, alpha={alpha}, beta={beta} | |z|_max={self.current_max_z:.4f}"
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

    def on_manual_comp_update(self):
        try:
            self.kc_val = float(self.in_kc.text())
            self.t1_val = float(self.in_t1.text())
            self.alpha_val = float(self.in_alpha.text())
            self.t2_val = float(self.in_t2.text())
            self.beta_val = float(self.in_beta.text())

            self.sync_inputs_from_state()
            self.update_root_locus_plot()
        except ValueError:
            QtWidgets.QMessageBox.warning(
                self, "Input Error", "Masukkan angka valid untuk Kc, T1, alpha, T2, dan beta."
            )

    @staticmethod
    def tustin_block_coeffs(ta, tb, ts=TS):
        den = (2.0 * tb) + ts
        b0 = ((2.0 * ta) + ts) / den
        b1 = (ts - (2.0 * ta)) / den
        a1 = (ts - (2.0 * tb)) / den
        return np.array([b0, b1]), np.array([1.0, a1])

    def compute_closed_loop_poly(self, kc, t1, alpha, t2, beta):
        num_lead, den_lead = self.tustin_block_coeffs(t1, alpha * t1, TS)
        num_lag, den_lag = self.tustin_block_coeffs(t2, beta * t2, TS)

        num_comp = kc * np.convolve(num_lead, num_lag)
        den_comp = np.convolve(den_lead, den_lag)

        b0_eff = B0 * (1.0 - ALPHA_LPF)
        num_open = np.append(b0_eff * num_comp, 0.0)

        den_plant_lpf = np.convolve([1.0, -A1], [1.0, -ALPHA_LPF])
        den_open = np.convolve(den_comp, den_plant_lpf)

        poly_cl = den_open.copy()
        poly_cl[1:] += num_open
        return poly_cl, num_comp

    def update_root_locus_plot(self):
        kc, t1, alpha, t2, beta = (
            self.kc_val,
            self.t1_val,
            self.alpha_val,
            self.t2_val,
            self.beta_val,
        )
        poly_z, num_comp = self.compute_closed_loop_poly(kc, t1, alpha, t2, beta)
        roots = np.roots(poly_z)
        zeros_comp = np.roots(num_comp)
        magnitudes = np.abs(roots)
        max_z = float(np.max(magnitudes)) if len(roots) > 0 else 0.0
        self.current_max_z = max_z

        locus_pts = []
        k_max_sweep = max(3.0, kc * 2.5)
        for k_s in np.linspace(0.01, k_max_sweep, 140):
            p_k, _ = self.compute_closed_loop_poly(k_s, t1, alpha, t2, beta)
            for r in np.roots(p_k):
                locus_pts.append({"pos": (r.real, r.imag)})

        self.rl_locus_scatter.setData(locus_pts)
        self.rl_zeros_scatter.setData([{"pos": (z.real, z.imag)} for z in zeros_comp])
        self.rl_poles_scatter.setData([{"pos": (r.real, r.imag)} for r in roots])

        if max_z < 0.995:
            status_plain = "STABIL (Semua Pole di Dalam Lingkaran Satuan |z| < 1)"
            status_html = "<span style='color:#15803d;'><b>STABIL</b> (|z|_max &lt; 1)</span>"
            z_badge = f"{max_z:.4f} (Stabil)"
            z_color = "#15803d"
            bg_pred = "#dcfce7"
            border_pred = "#22c55e"
        elif max_z <= 1.005:
            status_plain = "STABIL MARGINAL (Pole Tepat di Lingkaran Satuan |z| ≈ 1)"
            status_html = "<span style='color:#d97706;'><b>STABIL MARGINAL</b> (|z|_max ≈ 1)</span>"
            z_badge = f"{max_z:.4f} (Marginal)"
            z_color = "#d97706"
            bg_pred = "#fef3c7"
            border_pred = "#f59e0b"
        else:
            status_plain = "TIDAK STABIL (Ada Pole di Luar Lingkaran Satuan |z| > 1)"
            status_html = "<span style='color:#dc2626;'><b>TIDAK STABIL</b> (|z|_max &gt; 1)</span>"
            z_badge = f"{max_z:.4f} (Tidak Stabil)"
            z_color = "#dc2626"
            bg_pred = "#fee2e2"
            border_pred = "#ef4444"

        # Perbarui kartu metrik |z|_max langsung di Tab 1
        if hasattr(self, "lbl_metric_zmax"):
            self.lbl_metric_zmax.setText(z_badge)
            self.lbl_metric_zmax.setStyleSheet(
                f"color: {z_color}; font-size: 15px; font-weight: bold; border: none;"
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
            f"POLE LOOP TERTUTUP LEAD-LAG + LPF (alpha_lpf={ALPHA_LPF})",
            f"Kc={kc}, T1={t1}, alpha={alpha}, T2={t2}, beta={beta}",
            "-" * 60,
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
        detail_lines.append("-" * 60)
        detail_lines.append(f"Zero Kompensator: {', '.join([f'{z.real:+.4f}' for z in zeros_comp])}")
        detail_lines.append(f"Prediksi Karakteristik: {char_pred}")
        self.pole_detail_box.setPlainText("\n".join(detail_lines))

        self.last_rl_summary = (
            f"{status_plain} | |z|_max = {max_z:.4f} | Prediksi: {char_pred} "
            f"(Kc={kc}, T1={t1}, alpha={alpha}, T2={t2}, beta={beta})"
        )

        summary_html = (
            f"<b>Prediksi Kestabilan Root Locus (+LPF):</b> {status_html} | "
            f"<b>|z|_max:</b> {max_z:.4f} | "
            f"<b>Prediksi Karakteristik Respon:</b> {char_pred} "
            f"<i>(Kc={kc}, alpha={alpha}, beta={beta})</i>"
        )

        self.rl_summary_label.setText(summary_html)
        self.t1_rl_pred_label.setText(summary_html)
        self.t1_rl_pred_label.setStyleSheet(
            f"color: #0f172a; font-size: 12px; padding: 6px 8px; "
            f"background-color: {bg_pred}; border: 1.5px solid {border_pred}; border-radius: 4px;"
        )

    def save_report_files(self):
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default_base = f"laporan_root_locus_lead_lag_{stamp}"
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
                f_txt.write("=== LAPORAN ANALISIS RESPON & KESTABILAN KOMPENSATOR LEAD-LAG (BIDANG-Z + LPF) ===\n")
                f_txt.write(f"Waktu Cetak : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f_txt.write(
                    f"Parameter   : Target={self.target_rpm_val} RPM, "
                    f"Kc={self.kc_val}, T1={self.t1_val}, alpha={self.alpha_val}, "
                    f"T2={self.t2_val}, beta={self.beta_val}, Ts={TS}s, alpha_lpf={ALPHA_LPF}\n\n"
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

        self.lbl_metric_tr.setText("- s")
        self.lbl_metric_os.setText("- %")
        self.lbl_metric_ts.setText("- s")
        self.lbl_metric_ess.setText("- RPM")

        self.clear_snapshot()
        self.info_label.setText(
            f"Status: {info_msg} | Tipe Respon: - | tr: - | %OS: - | ts: - | ess: - | |z|_max: {self.current_max_z:.4f}"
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
                m_kc = re.search(r"Kc:\s*([-+]?\d*\.?\d+)", line)
                m_t1 = re.search(r"T1:\s*([-+]?\d*\.?\d+)", line)
                m_al = re.search(r"alpha:\s*([-+]?\d*\.?\d+)", line)
                m_t2 = re.search(r"T2:\s*([-+]?\d*\.?\d+)", line)
                m_be = re.search(r"beta:\s*([-+]?\d*\.?\d+)", line)
                if m_kc and m_t1 and m_al and m_t2 and m_be:
                    self.kc_val = float(m_kc.group(1))
                    self.t1_val = float(m_t1.group(1))
                    self.alpha_val = float(m_al.group(1))
                    self.t2_val = float(m_t2.group(1))
                    self.beta_val = float(m_be.group(1))
                    self.sync_inputs_from_state()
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
                metrics = self.calculate_step_metrics(self.sp_data, self.rpm_data, TS)
                current_sp = metrics["sp"]
                max_rpm = metrics["max_rpm"]
                max_idx = metrics["max_idx"]
                steady_rpm = metrics["ss_val"]
                rise_time = metrics["tr"]
                overshoot_pct = metrics["os_pct"]
                settling_time = metrics["ts"]
                ess = metrics["ess"]

                self.peak_scatter_rt.setData([self.x_data[max_idx]], [max_rpm])

                # Perbarui 4 kartu metrik domain waktu secara live di Tab 1
                self.lbl_metric_tr.setText(f"{rise_time:.3f} s")
                self.lbl_metric_os.setText(f"{overshoot_pct:.2f} %")
                self.lbl_metric_ts.setText(f"{settling_time:.3f} s")
                self.lbl_metric_ess.setText(f"{ess:.2f} RPM")

                if overshoot_pct > 3.0:
                    resp_type = f"Underdamped ({overshoot_pct:.1f}%)"
                elif steady_rpm < current_sp * 0.85 and self.counter > 80:
                    resp_type = "Overdamped (Lambat)"
                else:
                    resp_type = "Critically Damped / Stabil"

                self.info_label.setText(
                    f"Status: Berjalan | Tipe: <span style='color:#0044cc;'>{resp_type}</span> | "
                    f"tr: <span style='color:#1d4ed8;'>{rise_time:.3f}s</span> | "
                    f"%OS: <span style='color:#cc0000;'>{overshoot_pct:.2f}%</span> | "
                    f"ts: <span style='color:#0f766e;'>{settling_time:.3f}s</span> | "
                    f"ess: <span style='color:#006600;'>{ess:.2f} RPM</span> | "
                    f"|z|_max: <span style='color:#7c3aed;'>{self.current_max_z:.4f}</span>"
                )

                if self.tabs.currentIndex() == 1 and self.counter % 20 == 0:
                    self.analyze_empirical_stability()

    def take_snapshot(self):
        if len(self.rpm_data) > 20:
            self.curve_cap_sp.setData(self.x_data, self.sp_data)
            self.curve_cap_rpm.setData(self.x_data, self.rpm_data)

            metrics = self.calculate_step_metrics(self.sp_data, self.rpm_data, TS)
            sp = metrics["sp"]
            max_rpm = metrics["max_rpm"]
            max_idx = metrics["max_idx"]
            ss_val = metrics["ss_val"]
            rise_time = metrics["tr"]
            overshoot_pct = metrics["os_pct"]
            settling_time = metrics["ts"]
            ess = metrics["ess"]
            max_z = self.current_max_z

            self.peak_scatter_cap.setData([self.x_data[max_idx]], [max_rpm])

            resp_label = (
                "Underdamped"
                if overshoot_pct > 3
                else ("Overdamped" if ss_val < sp * 0.85 else "Critically Damped")
            )

            self.last_snap_summary = (
                f"Tipe Respon: {resp_label} | Tr (10-90%): {rise_time:.3f}s | "
                f"Ts (±2%): {settling_time:.3f}s | Overshoot: {overshoot_pct:.2f}% "
                f"(Peak: {max_rpm:.1f} RPM) | e_ss: {ess:.2f} RPM | |z|_max: {max_z:.4f}"
            )

            analysis_text = (
                f"<b>Hasil Analisis Snapshot Terperinci:</b><br>"
                f"- <b>Tipe Respon:</b> {resp_label} | "
                f"- <b>|z|_max (Root Locus):</b> <span style='color:#7c3aed;'><b>{max_z:.4f}</b></span><br>"
                f"- <b>Rise Time (tr 10%-90%):</b> <span style='color:#0044cc;'><b>{rise_time:.3f} detik</b></span> | "
                f"- <b>Settling Time (ts ±2%):</b> <span style='color:#0044cc;'><b>{settling_time:.3f} detik</b></span><br>"
                f"- <b>Overshoot (%OS):</b> <span style='color:#cc0000;'><b>{overshoot_pct:.2f}%</b></span> (Peak: {max_rpm:.1f} RPM) | "
                f"- <b>Steady-State Error (ess):</b> <span style='color:#006600;'><b>{ess:.2f} RPM</b></span>"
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
    window = RealtimeLeadLagApp()
    window.show()
    sys.exit(app.exec_())
