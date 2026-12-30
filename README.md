# Handpose Photo Filter

Aplikasi kamera real-time: bentuk di antara jari tanganmu jadi jendela berisi foto dan filter.
Dibuat dengan Python, OpenCV, MediaPipe Hands, dan NumPy.

## Fitur
- Bentuk geometri dari jari yang terbuka, bisa terpelintir saat tangan dibalik
- Foto utuh yang diulang mengisi bentuk, tembus pandang 75%, ganti tiap 0,3 detik
- 8 filter: Normal, Dual-Tone, Thermal, Invert, Pixelate, Sketch, Glitch, Retro
- Ganti filter dengan mode TIMER, MOTION, atau HYBRID
- Kerangka tangan bisa ditampilkan atau disembunyikan
- Rekam video (tanpa suara) dan snapshot

## Kebutuhan
- Windows, webcam
- Python 3.11

## Instalasi (PowerShell)
```powershell
git clone https://github.com/USERNAME/handpose-photo-filter.git
cd handpose-photo-filter
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
mkdir -Force assets\photos
```
Taruh fotomu (`.jpg`, `.jpeg`, `.png`) di `assets/photos/`, lalu:
```powershell
python app.py
```

## Kontrol
| Tombol | Fungsi |
|---|---|
| P | Jeda / lanjut ganti foto |
| T | Mode trigger filter |
| L | Foto on/off |
| K | Kerangka tangan |
| F | Kunci filter |
| H | Tampilkan / sembunyikan HUD |
| R | Rekam |
| S | Snapshot |
| Q | Keluar |

Hasil rekaman dan snapshot tersimpan di `output/`.

## Struktur
- `app.py`: kamera, deteksi tangan, bentuk, dan UI
- `filters.py`: kumpulan filter
- `cek_setup.py`: tes kamera dan MediaPipe

## Peringatan
Filter berganti cepat dan bisa mengganggu orang yang sensitif terhadap cahaya berkedip.

## Privasi
Folder foto dan hasil rekaman tidak ikut di-commit (lihat `.gitignore`).

## Kredit
Terinspirasi dari video RetroLens oleh Sy4hdan_.

Dibuat oleh Rappa.
