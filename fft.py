import tkinter as tk
from tkinter import ttk, messagebox
import serial
import serial.tools.list_ports
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt

class FFTApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Modul Praktikum FFT & DFT - Skala 5V")
        self.root.geometry("950x750")

        self.ser = None
        self.is_running = False
        self.samples = 128
        self.fs = 1280.0
        self.peak_annotations = []

        control_frame = ttk.LabelFrame(root, text=" Konfigurasi Perangkat & Kontrol ")
        control_frame.pack(fill="x", padx=10, pady=10)

        ttk.Label(control_frame, text="Port Serial:").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        self.port_combo = ttk.Combobox(control_frame, values=self.get_serial_ports(), width=15)
        self.port_combo.grid(row=0, column=1, padx=5, pady=5)
        if self.port_combo['values']:
            self.port_combo.current(0)

        self.btn_connect = ttk.Button(control_frame, text="Hubungkan", command=self.toggle_connection)
        self.btn_connect.grid(row=0, column=2, padx=5, pady=5)

        self.btn_start = ttk.Button(control_frame, text="Mulai Akuisisi & FFT", command=self.toggle_acquisition, state="disabled")
        self.btn_start.grid(row=0, column=3, padx=5, pady=5)

        self.lbl_peak = ttk.Label(control_frame, text="Frekuensi Puncak: - Hz", font=("Arial", 11, "bold"))
        self.lbl_peak.grid(row=0, column=4, padx=20, pady=5)

        self.fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6.5))
        self.fig.tight_layout(pad=3.5)

        self.line_time, = ax1.plot([], [], 'b-', lw=1.5)
        ax1.set_title("Sinyal Domain Waktu (Tegangan)")
        ax1.set_xlabel("Sampel")
        ax1.set_ylabel("Tegangan (Volt)")
        ax1.set_ylim(0, 10.0)
        ax1.grid(True)

        self.line_freq, = ax2.plot([], [], 'r-', lw=1.5)
        ax2.set_title("Spektrum Frekuensi (FFT) - Skala Puncak 5V")
        ax2.set_xlabel("Frekuensi (Hz)")
        ax2.set_ylabel("Magnitudo Puncak (V)")
        ax2.set_ylim(0, 6.0)
        ax2.grid(True)

        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    def get_serial_ports(self):
        ports = serial.tools.list_ports.comports()
        return [port.device for port in ports]

    def toggle_connection(self):
        if not self.ser:
            port = self.port_combo.get()
            try:
                self.ser = serial.Serial(port, 115200, timeout=2)
                self.btn_connect.config(text="Putuskan")
                self.btn_start.config(state="normal")
                self.port_combo.config(state="disabled")
                messagebox.showinfo("Sukses", f"Berhasil terhubung ke {port}")
            except Exception as e:
                messagebox.showerror("Error", f"Gagal terhubung: {e}")
        else:
            self.stop_acquisition()
            self.ser.close()
            self.ser = None
            self.btn_connect.config(text="Hubungkan")
            self.btn_start.config(state="disabled", text="Mulai Akuisisi & FFT")
            self.port_combo.config(state="normal")

    def toggle_acquisition(self):
        if not self.is_running:
            self.is_running = True
            self.btn_start.config(text="Hentikan Akuisisi")
            self.update_plot()
        else:
            self.stop_acquisition()

    def stop_acquisition(self):
        self.is_running = False
        self.btn_start.config(text="Mulai Akuisisi & FFT")

    def update_plot(self):
        if self.is_running and self.ser and self.ser.is_open:
            try:
                line = self.ser.readline().decode('utf-8').strip()
                if line:
                    data_raw = np.array([float(x) for x in line.split(',')])
                    if len(data_raw) == self.samples:
                        voltage_data = data_raw / 100.0

                        self.line_time.set_data(np.arange(self.samples), voltage_data)
                        self.ax1 = self.line_time.axes
                        self.ax1.set_xlim(0, self.samples)
                        
                        signal_ac = voltage_data - np.mean(voltage_data) 
                        windowed = signal_ac * np.hanning(self.samples)  
                        
                        fft_out = np.fft.fft(windowed)
                        freqs = np.fft.fftfreq(self.samples, 1/self.fs)
                        
                        half_n = self.samples // 2
                        freqs_pos = freqs[:half_n]
                        
                        # Faktor pengali disesuaikan ke 4.0 agar nilai puncak merefleksikan skala 5V penuh
                        magnitudes = (np.abs(fft_out[:half_n]) * 2 / self.samples) * 4.0

                        self.line_freq.set_data(freqs_pos, magnitudes)
                        self.ax2 = self.line_freq.axes
                        self.ax2.set_xlim(0, self.fs / 2)

                        for txt in self.peak_annotations:
                            txt.remove()
                        self.peak_annotations.clear()

                        threshold = 0.02 * np.max(magnitudes) if np.max(magnitudes) > 0 else 0.02
                        peak_indices = np.where((magnitudes[1:-1] > magnitudes[:-2]) & 
                                                (magnitudes[1:-1] > magnitudes[2:]) & 
                                                (magnitudes[1:-1] > threshold))[0] + 1

                        global_peak_idx = np.argmax(magnitudes)
                        if global_peak_idx not in peak_indices and magnitudes[global_peak_idx] > threshold:
                            peak_indices = np.append(peak_indices, global_peak_idx)

                        peak_indices = np.sort(peak_indices)

                        for idx in peak_indices:
                            f_val = freqs_pos[idx]
                            m_val = magnitudes[idx]
                            
                            annotation = self.ax2.annotate(
                                f"{f_val:.1f} Hz\n({m_val:.2f}V)",
                                xy=(f_val, m_val),
                                xytext=(0, 15), textcoords='offset points',
                                ha='center', fontsize=8, fontweight='bold', color='darkred',
                                arrowprops=dict(arrowstyle="->", color='red', lw=0.8)
                            )
                            self.peak_annotations.append(annotation)

                        peak_freq = freqs_pos[global_peak_idx] if len(freqs_pos) > 0 else 0
                        self.lbl_peak.config(text=f"Frekuensi Puncak: {peak_freq:.1f} Hz")

                        self.canvas.draw()
            except Exception as e:
                print(f"Error pembacaan: {e}")

            self.root.after(10, self.update_plot)

if __name__ == "__main__":
    root = tk.Tk()
    app = FFTApp(root)
    root.mainloop()