# İsteğe Bağlı Uzak Mac NPU Başlatma Rehberi (`sim_deosv2`)

> **Not:** Bu rehber yalnızca **isteğe bağlı** uzak Apple Silicon Mac NPU modu (`npu_host:=<IP>`) içindir. NVIDIA GPU bulunan bilgisayarlarda çıkarım süreç içi (`in-process`) olarak `sim_deosv2` üzerinden doğrudan çalışır ve bu sunucuya gerek yoktur.

Bu klasör saf **YUV420p (`I420`, `640×640`)** Mac CoreML NPU akışını korur ve ek olarak `NO_ENTRY` (`girilmez`) tabela kapısı, geçici `entry_blocks`, `durak_2` manevra koruması, `_turn_blocked_edges` tek/tüm çıkış koruması, `traffic_sign_logic` import önceliği, trafik ışığı mantık düzeltmeleri (`traffic_light_logic.py`), izole Gazebo `ogre` konum-anahtarlı trafik ışığı görsel düzeltmesi (`models/traffic_light/` + `plugins/libTrafficLightPluginYuv2.so`) ve temiz `SIGINT` (`exit 0`) kapanışını içerir.

> **Önemli Not:** Mac tarafında zaten önceki bir `mac_npu_yuv_server.py` (`192.168.83.1:5555`) çalışıyorsa kablo protokolü birebir aynı olduğu için **yeniden başlatmanıza gerek yoktur**.

---

## 1. Mac Tarafı (`mac_npu_yuv_server.py`)

### Yeni Sunucuyu Mac'e Kopyalama (İsteğe Bağlı)

Mac'te önceki `mac_npu_yuv_server.py` zaten çalışıyorsa bu adımı atlayabilirsiniz. Güncel kopyayı almak için:

```bash
H=<kullanici>@<ubuntu-ip>
D=sim_deosv2
cd ~/deos_npu_server
scp "$H:$D/mac_npu_yuv_server.py" .
```

### Günlük Başlatma (Mac Terminali)

```bash
cd ~/deos_npu_server
source .venv/bin/activate
S=mac_npu_yuv_server.py
python3 $S --host 192.168.83.1 --models-dir ./onnx
```

Çıktıda `CoreMLExecutionProvider` ve `listening on 192.168.83.1:5555` görünmelidir (`opencv` veya `pillow` gerekmez; yalnızca `onnxruntime` ve `numpy`).

### Sıfırdan İlk Kez Kurulum (Mac Terminali)

```bash
mkdir -p ~/deos_npu_server/onnx
cd ~/deos_npu_server
python3 -m venv .venv
source .venv/bin/activate
pip install "onnxruntime>=1.16.0" "numpy>=1.24.0"
```

Modelleri ve sunucuyu kopyalayın:

```bash
H=<kullanici>@<ubuntu-ip>
D=sim_deosv2
M="$D/ros2_ws/src/araba/scripts/onnx"
scp "$H:$D/mac_npu_yuv_server.py" .
scp "$H:$M/model.onnx" ./onnx/
scp "$H:$M/detection.onnx" ./onnx/
```

### Port Kontrolü (Mac Terminali)

```bash
lsof -iTCP:5555 -sTCP:LISTEN
```

---

## 2. Ubuntu Tarafı (`sim_deosv2` + Gazebo)

### Bağlantı ve Hız Testi (İsteğe Bağlı)

```bash
cd ~/sim_deosv2
C=yuv_npu_client.py
python3 $C --host 192.168.83.1
python3 $C --host 192.168.83.1 --bench
```

### Gazebo Simülasyonunu Başlatma

```bash
source /opt/ros/jazzy/setup.bash
source ~/sim_deosv2/ros2_ws/install/setup.bash
L=~/sim_deosv2
E=render_engine:=ogre
S=low_spec:=false
N=npu_host:=192.168.83.1
W=show_window:=true
ros2 launch "$L/sim_deosv2.launch.py" $E $S $N $W
```

### İsteğe Bağlı Argümanlar

- `draw_scale:=1.0` (varsayılan tam 1280×720 çizim) veya `0.5`
- `low_spec:=true` (CPU yükünü düşürür: `set_physics` ile RTF `0.35` / `35` Hz; `low_spec:=false` varsayılanında RTF `0.5` / `50` Hz uygulanır)
- `show_window:=false` (OpenCV önizleme penceresini kapatır)
- NPU'suz yerel CPU testi:

```bash
L=~/sim_deosv2
E=render_engine:=ogre
S=low_spec:=true
N=npu_host:=
W=show_window:=true
ros2 launch "$L/sim_deosv2.launch.py" $E $S $N $W
```

---

## 3. Kısa Sorun Giderme

- **`ConnectionRefusedError`:** Mac'te sunucu kapalıdır veya IP `192.168.83.1` değildir (`ifconfig | grep -B1 192.168.83`).
- **HUD'da `NPU-YUV-FB` uyarısı:** Mac'te eski RGB/JPEG sunucusu açıktır; `mac_npu_yuv_server.py` ile yeniden başlatın.
- **Gazebo açılmıyorsa:** VMware içinde `render_engine:=ogre` verin.
- **Trafik ışıkları `ogre` ile hep yeşil görünüyorsa:** `sim_deosv2.launch.py`, `sim_deosv2/models` ve `sim_deosv2/plugins` yollarını otomatik olarak başa ekler; başka dizinden manuel `gz sim` çalıştırıyorsanız `GZ_SIM_RESOURCE_PATH` ve `GZ_SIM_SYSTEM_PLUGIN_PATH` başına bu yolları koyun.
- **Bağlantı anlık koparsa:** Düğümler otomatik olarak yerel CPU ONNX'e düşer ve ~5 sn sonra yeniden bağlanmayı dener.
