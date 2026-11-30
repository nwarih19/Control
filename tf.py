import tkinter as tk
from tkinter import messagebox, ttk
import serial
import serial.tools.list_ports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

def get_serial_ports():
    """Mendeteksi daftar port COM yang aktif di komputer"""
    ports = serial.tools.list_ports.comports()
    return [port.device for port in ports]

def run_test_and_analyze():
    selected_port = port_combo.get()
    selected_order = order_combo.get()
    
    if not selected_port:
        messagebox.showerror("Error", "Silakan pilih Port Serial terlebih dahulu!")
        return

    data_list = []
    try:
        print(f"Menghubungkan ke Arduino pada port {selected_port}...")
        ser = serial.Serial(selected_port, 115200, timeout=2)
        import time
        time.sleep(2) # Jeda waktu agar Arduino siap setelah reset
        
        # Kirim sinyal 'S' ke Arduino untuk memulai uji motor
        ser.write(b'S')
        print("Pengujian dimulai, membaca data secara live...")
        
        while True:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if not line:
                continue
            if "END" in line:
                print("Pengujian selesai diterima dari Arduino.")
                break
            if "Time_ms" in line:
                continue # Lewati baris header
                
            parts = line.split(',')
            if len(parts) == 3:
                try:
                    t_ms = float(parts[0])
                    pwm = float(parts[1])
                    rpm = float(parts[2])
                    data_list.append([t_ms, pwm, rpm])
                except ValueError:
                    continue
                    
        ser.close()
    except Exception as e:
        messagebox.showerror("Error Koneksi", f"Gagal terhubung ke port {selected_port}:\n{e}")
        return

    if len(data_list) == 0:
        messagebox.showwarning("Peringatan", "Tidak ada data yang diterima dari Arduino!")
        return

    # Masukkan data ke DataFrame Pandas secara langsung di memori
    df = pd.DataFrame(data_list, columns=["time_ms", "pwm", "rpm"])
    
    # Preprocessing Data
    t = df["time_ms"].values / 1000.0
    t = t - t[0]
    rpm = df["rpm"].values
    rpm_smooth = pd.Series(rpm).rolling(window=3, center=True, min_periods=1).mean().values

    pwm_active = df[df["pwm"] > 0]
    pwm = pwm_active["pwm"].iloc[0] if not pwm_active.empty else 150

    # Hitung Steady-State & Gain (K) umum
    steady_state_slice = rpm_smooth[int(len(rpm_smooth) * 0.8) :]
    omega_ss = np.mean(steady_state_slice)
    K = omega_ss / pwm

    # --- ANALISIS BERDASARKAN PILIHAN ORDE ---
    if selected_order == "Orde 1 (First-Order)":
        # Metode Titik 63.2%
        target_val = 0.632 * omega_ss
        idx_tau = np.argmin(np.abs(rpm_smooth - target_val))
        tau = t[idx_tau]

        print("=" * 50)
        print("  ANALISIS TRANSFER FUNCTION - ORDE 1")
        print("=" * 50)
        print(f"Kecepatan Steady-State (Omega_ss) : {omega_ss:.2f} RPM")
        print(f"Penguatan Sistem (Gain / K)       : {K:.4f} RPM/PWM")
        print(f"Konstanta Waktu (tau)             : {tau:.4f} detik")
        print("-" * 50)
        print(f"G(s) =          {K:.4f}")
        print(f"       ---------------------")
        print(f"       {tau:.4f}s + 1")
        print("=" * 50)

        # Plotting Orde 1
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
        
        # Full View
        ax1.plot(t, rpm, label="RPM Aktual", color="lightblue", alpha=0.6)
        ax1.plot(t, rpm_smooth, label="RPM Filtered (Orde 1)", color="blue", linewidth=2)
        ax1.axhline(y=omega_ss, color="red", linestyle="--", label=f"Steady-State = {omega_ss:.1f} RPM")
        ax1.axhline(y=target_val, color="green", linestyle=":", label=f"63.2% Target = {target_val:.1f} RPM")
        ax1.set_title("Respon Sistem - Model Orde 1", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Waktu (detik)")
        ax1.set_ylabel("Kecepatan (RPM)")
        ax1.grid(True, linestyle=":", alpha=0.7)
        ax1.legend(loc="lower right")

        # Zoom Transien
        start_step_idx = df[df['pwm'] > 0].index[0] if not df[df['pwm'] > 0].empty else 0
        t_step = t[start_step_idx] if start_step_idx < len(t) else 0
        ax2.plot(t, rpm_smooth, color="blue", linewidth=2)
        ax2.axhline(y=omega_ss, color="red", linestyle="--")
        ax2.axhline(y=target_val, color="green", linestyle=":")
        ax2.axvline(x=tau, color="purple", linestyle="-.", label=f"tau = {tau:.3f} s")
        ax2.scatter([tau], [target_val], color="darkorange", s=100, zorder=5)
        ax2.set_xlim(max(0, t_step - 0.1), t_step + 0.8)
        ax2.set_ylim(-50, omega_ss * 1.2)
        ax2.set_title("Zoom Transien Orde 1 (Titik Waktu tau)", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Waktu (detik)")
        ax2.set_ylabel("Kecepatan (RPM)")
        ax2.grid(True, linestyle=":", alpha=0.7)
        ax2.legend(loc="lower right")

        plt.tight_layout()
        plt.show()

    elif selected_order == "Orde 2 (Second-Order)":
        # Curve Fitting untuk Orde 2 Underdamped
        def response_orde2(time_arr, K_val, zeta, omega_n):
            # Mencegah error matematika jika zeta >= 1
            if zeta >= 1.0:
                zeta = 0.99
            omega_d = omega_n * np.sqrt(1.0 - zeta**2)
            # Persamaan step response standar orde 2
            res = K_val * pwm * (1.0 - (np.exp(-zeta * omega_n * time_arr) / np.sqrt(1.0 - zeta**2)) * 
                                 np.sin(omega_d * time_arr + np.arccos(zeta)))
            return res

        # Estimasi tebakan awal (Initial guess) untuk curve_fit
        p0 = [K / pwm if pwm > 0 else 0.1, 0.7, 15.0]
        try:
            popt, _ = curve_fit(response_orde2, t, rpm_smooth, p0=p0, bounds=([0, 0, 1], [10, 1.0, 100]))
            K_fitted, zeta_fitted, omega_n_fitted = popt
        except Exception as e:
            messagebox.showwarning("Peringatan Fitting", f> "Gagal melakukan curve fitting orde 2 secara otomatis:\n{e}\nMenggunakan nilai perkiraan.")
            K_fitted, zeta_fitted, omega_n_fitted = K, 0.7, 10.0

        # Kurva hasil fitting orde 2
        rpm_fitted = response_orde2(t, K_fitted, zeta_fitted, omega_n_fitted)

        print("=" * 50)
        print("  ANALISIS TRANSFER FUNCTION - ORDE 2")
        print("=" * 50)
        print(f"Penguatan Sistem (Gain / K)       : {K_fitted:.4f}")
        print(f"Rasio Redaman (Damping Ratio, zeta): {zeta_fitted:.4f}")
        print(f"Frekuensi Natural (omega_n)       : {omega_n_fitted:.4f} rad/s")
        print("-" * 50)
        num_str = f"{K_fitted * (omega_n_fitted**2):.4f}"
        den_str = f"s^2 + {2*zeta_fitted*omega_n_fitted:.4f}s + {omega_n_fitted**2:.4f}"
        print(f"G(s) =         {num_str}")
        print(f"       ---------------------")
        print(f"             {den_str}")
        print("=" * 50)

        # Plotting Orde 2
        plt.figure(figsize=(10, 6))
        plt.plot(t, rpm, label="RPM Aktual (Mentah)", color="lightblue", alpha=0.6)
        plt.plot(t, rpm_smooth, label="RPM Filtered (Data Asli)", color="blue", linewidth=2)
        plt.plot(t, rpm_fitted, label=f"Kurva Fitting Orde 2 ($\zeta$={zeta_fitted:.2f}, $\omega_n$={omega_n_fitted:.1f})", color="red", linestyle="--", linewidth=2)
        plt.axhline(y=omega_ss, color="gray", linestyle=":", label=f"Steady-State = {omega_ss:.1f} RPM")
        plt.title("Analisis & Kurva Fitting Transfer Function Orde 2", fontsize=12, fontweight="bold")
        plt.xlabel("Waktu (detik)")
        plt.ylabel("Kecepatan (RPM)")
        plt.grid(True, linestyle=":", alpha=0.7)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.show()

def refresh_ports():
    ports = get_serial_ports()
    port_combo['values'] = ports
    if ports:
        port_combo.current(0)
    else:
        port_combo.set('')

# --- ANTARMUKA GUI TKINTER ---
root = tk.Tk()
root.title("Identifikasi Motor DC JGA25-370 (Orde 1 & Orde 2)")
root.geometry("440x300")

label = tk.Label(root, text="Praktikum Sistem Kendali Digital\nAnalisis Transfer Function Motor DC", font=("Arial", 11, "bold"))
label.pack(pady=12)

# Frame Port Serial
frame_port = tk.Frame(root)
frame_port.pack(pady=5)
tk.Label(frame_port, text="Pilih Port Serial:", font=("Arial", 10), width=15, anchor="w").pack(side=tk.LEFT, padx=5)
port_combo = ttk.Combobox(frame_port, width=15, state="readonly", font=("Arial", 10))
port_combo.pack(side=tk.LEFT, padx=5)
tk.Button(frame_port, text="Refresh", command=refresh_ports, font=("Arial", 9)).pack(side=tk.LEFT, padx=5)

# Frame Pilihan Orde Sistem
frame_order = tk.Frame(root)
frame_order.pack(pady=5)
tk.Label(frame_order, text="Pilih Model Orde:", font=("Arial", 10), width=15, anchor="w").pack(side=tk.LEFT, padx=5)
order_combo = ttk.Combobox(frame_order, width=15, state="readonly", font=("Arial", 10))
order_combo['values'] = ("Orde 1 (First-Order)", "Orde 2 (Second-Order)")
order_combo.current(0) # Default ke Orde 1
order_combo.pack(side=tk.LEFT, padx=5)

# Tombol Mulai Uji
btn_start = tk.Button(root, text="Mulai Uji & Analisis", command=run_test_and_analyze, bg="forestgreen", fg="white", font=("Arial", 11, "bold"), padx=10, pady=6)
btn_start.pack(pady=18)

refresh_ports()
root.mainloop()