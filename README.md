# DEOS Otonom Araç Simülasyon Mimarisi (`sim_deosv2`) — Kapsamlı Kurulum ve Dosya Rehberi

Bu rehber, `sim_deosv2` çalışma dizinindeki tüm kaynak kodlar, launch dosyaları, yapılandırmalar, URDF/SDF modelleri, haritalar, yardımcı araçlar ve testler incelenerek hazırlanmıştır. Projenin **nasıl kurulacağını**, **nasıl çalıştırılacağını** ve **her klasör/dosyanın tam olarak ne işe yaradığını** açıklar.

- Hızlı başlatma özeti: [başlatma_rehberi.md](başlatma_rehberi.md)
- İsteğe bağlı uzak Mac NPU rehberi: [npu başlatma.md](npu%20başlatma.md)
- Geliştirme süreci ve yapılan tüm değişiklikler: [Simulasyon_rapor.md](Simulasyon_rapor.md)

---

## 1. Proje Özeti ve Sistem Mimarisi

`sim_deosv2`, **ROS 2 (Jazzy)** ve **Gazebo Harmonic (`gz-sim 8`)** üzerinde çalışan, TEKNOFEST Robotaksi / otonom sürüş parkuru için geliştirilmiş uçtan uca bir otonom araç simülasyon paketidir. Kök dizinde çalışan algı/planlama/başlatma katmanı (`sim_deosv2/`) ile gömülü ROS 2 çalışma alanından (`ros2_ws/src/araba/`) oluşur.

Çıkarım (ONNX Runtime) varsayılan olarak süreç içi (`in-process`) **TensorRT FP16 → CUDA → CPU** (`gpu_session.py`) sırasıyla çalışır; isteğe bağlı olarak `npu_host:=<IP>` verildiğinde uzak Apple Silicon Mac NPU sunucusu (`mac_npu_yuv_server.py`) üzerinden saf YUV420p (`I420`) çıkarım yapılabilir.

### Uçtan Uca Veri Akışı (`sim_deosv2.launch.py`)

```text
[Gazebo Harmonic (benim_dunyam.sdf / saha_dunyasi.sdf)]
   │  AckermannSteering + SICK LiDAR + RealSense D415 + IMU + GPS
   ▼
[ros_gz_bridge (parameter_bridge)]
   ├── /camera/image, /camera/camera_info ──► camera_perception_yuv_node.py (detection.onnx, 29 sınıf)
   │                                           (gpu_session.py: TRT/CUDA/CPU veya uzak NPU)
   │                                           └──► /perception/detections, /perception/sign_image
   │                                        ──► lane_test_yuv_node.py (model.onnx, YOLO-seg)
   │                                           (gpu_session.py: TRT/CUDA/CPU veya uzak NPU)
   │                                           └──► /perception/center_pts, /perception/lane_mask (320×180)
   ├── /lidar/scan/points ──────────────────► lidar_obstacle_node.py (yol + şerit maskeli kümeleme)
   │                                           ├──► /perception/lidar_obstacles (JSON)
   │                                           └──► /perception/pole_candidates (ışık direkleri)
   ├── /gps/fix + /imu/data + /odom ────────► final_odom_node.py (varsayılan, 50 Hz ENU)
   │                                           [veya localization:=ekf → lidarfilters + navsat + EKF]
   │                                           └──► /localization/odom/final
   ▼
[Üst Düzey Algı & Planlama]
   ├── perception_pipeline_node.py ◄── detections + lidar_obstacles + pole_candidates + imu + odom
   │     (TrafficLightLogic, TrafficSignLogic, ObstacleLogic, ParkingLogic, DecisionArbiter)
   │     └──► /perception/traffic_light_state, traffic_sign_state, obstacle_state,
   │          turn_permissions, decision_debug, park_complete
   ├── avoidance_node.py           ◄── lidar_obstacles + center_pts + final_odom (gap_avoid_logic)
   │     └──► /planning/lateral_offset (+ = SOL) & kaçınma direksiyon düzeltmesi
   └── mission_planning_node.py    ◄── missions/*.geojson + final_odom + turn_permissions
         └──► /planning/steering_ref, speed_limit, turn_active, maneuver_active, park_mode
   ▼
[Kontrol Zinciri]
   autonomous_control_node.py (/perception/center_pts + lateral_offset → /cmd_vel_lane)
         │
         ▼
   vehicle_controller_node.py (Öncelik: OVERRIDE > MANEUVER > TURN > LANE > PLAN > STOP)
         │  [veya manuel:=true → keyboard_teleop]
         ▼ (/cmd_vel_raw)
   speed_controller_node (DecisionArbiter + eğrilik hız tavanı + acil fren → /cmd_vel)
         │
         ▼
   [Gazebo AckermannSteering Plugin]
```

---

## 2. Sıfırdan Tam Kurulum Rehberi

### 2.1. İşletim Sistemi Hazırlığı (Windows için WSL2 / Doğrudan Ubuntu 24.04)

Bu proje **Ubuntu 24.04 (Noble)** ve **ROS 2 Jazzy** üzerinde çalışır.

- **Bilgisayarında doğrudan Ubuntu 24.04 kurulu olanlar:** WSL adımlarını **atlayıp** doğrudan **[Bölüm 2.2](#22-sistem-ve-ros-2-paketleri-ubuntu-2404--ros-2-jazzy)** ile devam edebilirler. NVIDIA ekran kartı kullananlar `nvidia-smi` ile sürücünün aktif olduğunu doğrulayabilir.
- **Windows 10 / 11 kullananlar:** Aşağıdaki adımlarla **WSL2 + Ubuntu 24.04** kurulumunu yapın:

1. **WSL2 ve Ubuntu 24.04 kurulumu** (PowerShell'i **Yönetici olarak** açın):
   ```powershell
   wsl --install -d Ubuntu-24.04
   ```
   Kurulum tamamlandıktan sonra bilgisayarı yeniden başlatın ve açılan Ubuntu terminalinde kullanıcı adı/şifre oluşturun.

2. **WSL sürümünü doğrulama** (PowerShell'de):
   ```powershell
   wsl -l -v
   ```
   `Ubuntu-24.04` satırında `VERSION` değerinin **`2`** olduğundan emin olun. (Gerekirse `wsl --set-version Ubuntu-24.04 2` ile yükseltin.)

3. **GPU ve GUI (WSLg) doğrulaması:**
   - Windows tarafında güncel **NVIDIA Game Ready / Studio** sürücüsünün kurulu olması yeterlidir.
   - **Önemli:** WSL2 içindeki Ubuntu'ya ayrıca Linux NVIDIA sürücüsü **kurmayın** (Windows sürücüsü GPU'yu WSL2'ye otomatik aktarır).
   - Ubuntu terminalinde `nvidia-smi` çıktısında ekran kartınızı görüyorsanız CUDA/GPU erişimi hazırdır. WSLg sayesinde Gazebo, RViz2 ve OpenCV pencereleri ek X-server kurmadan açılır.

4. **Proje konumu uyarısı:**
   - `sim_deosv2` klasörünü `/mnt/c/...` (Windows diski) yerine mutlaka Linux dosya sistemi altına (örneğin `~/sim_deosv2`) yerleştirin; `/mnt/c` altında `colcon build` ve simülasyon performansı ciddi şekilde düşer.

### 2.2. Sistem ve ROS 2 Paketleri (Ubuntu 24.04 + ROS 2 Jazzy)

`wsl_kurulum.sh`, `ros2_ws/src/araba/package.xml` ve Gazebo eklenti CMake dosyalarına göre gereken sistem/ROS 2 paketleri:

```bash
sudo apt update
sudo apt install -y \
  ros-jazzy-ros-gz \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-joint-state-publisher-gui \
  ros-jazzy-rviz2 \
  ros-jazzy-xacro \
  ros-jazzy-cv-bridge \
  ros-jazzy-tf2-ros \
  ros-jazzy-pcl-ros \
  ros-jazzy-pcl-conversions \
  ros-jazzy-robot-localization \
  python3-colcon-common-extensions \
  python3-pip \
  python3-tk \
  libgz-sim8-dev \
  cmake build-essential
```

> **Not:** `python3-tk` isteğe bağlıdır; yalnızca `show_dashboard:=true` ile Tkinter algılama paneli açılmak istendiğinde gerekir. `show_dashboard:=false` varsayılanında kurulmasa da düğüm sorunsuz çalışır. `libgz-sim8-dev`, `ros-jazzy-ros-gz` ile birlikte gelen `ros-jazzy-gz-sim-vendor` yoksa Gazebo trafik ışığı C++ eklentilerini derlemek için gereklidir.

### 2.3. Otomatik Kurulum (`wsl_kurulum.sh`)

Önerilen tek komutluk kurulum yöntemi (`./ros2_ws` çalışma alanını otomatik bulur):

```bash
cd ~/sim_deosv2
bash ./wsl_kurulum.sh
# Python/GPU paketleri zaten kuruluysa:
# bash ./wsl_kurulum.sh --skip-pip
```

Bu betik sırasıyla şu **4 adımı** uygular:
1. `ros2_ws` içinde `colcon build --symlink-install --packages-select araba` çalıştırır.
2. Her iki trafik ışığı Gazebo eklentisini yerel mimari için derler (`plugins/libTrafficLightPlugin.so` + `~/.gz/sim/plugins/libTrafficLightPlugin.so` ve `plugins/libTrafficLightPluginYuv2.so`).
3. `x86_64` mimarisinde (ve `--skip-pip` verilmediyse) `onnxruntime-gpu[cuda,cudnn]>=1.20`, `numpy<2` ve `tensorrt-cu12` paketlerini kurup kullanılabilir sağlayıcıları (`get_available_providers()`) doğrular.
4. `sim_deosv2_launcher.py --install-cmd` ile global `sim_deosv2` başlatıcı komutunu `~/.local/bin/` içine kurar.

Kurulum tamamlandıktan sonra **yeni bir terminal açın** (veya `source ~/.bashrc` çalıştırın).

### 2.4. Manuel Kurulum (Python/GPU, Gazebo Eklentileri ve Colcon)

Otomatik betik yerine adımları tek tek çalıştırmak isterseniz:

#### Python ve CUDA / TensorRT / ONNX Runtime GPU Bağımlılıkları

ROS 2 Jazzy `cv_bridge` ikili uyumluluğu (ABI) için **`numpy<2` zorunludur**.

```bash
# NVIDIA GPU (WSL2 / Ubuntu x86_64)
python3 -m pip uninstall -y onnxruntime || true
python3 -m pip install --user --break-system-packages "onnxruntime-gpu[cuda,cudnn]>=1.20" "numpy<2"
python3 -m pip install --user --break-system-packages tensorrt-cu12
```

Genel/CPU ortamlar için temel bağımlılık listesi `requirements.txt` dosyasındadır (`onnxruntime>=1.20.0`, `numpy>=1.24.0,<2`).

> **Not:** `sim_deosv2.launch.py`, `~/.local/lib/pythonX.Y/site-packages` ve sistem `site-packages` altındaki `nvidia/*/lib`, `tensorrt_libs` ve `tensorrt_cu12_libs` dizinlerini otomatik olarak `LD_LIBRARY_PATH`'e ekler. Kurulum sonrası sağlayıcıları doğrulamak için:
> ```bash
> python3 -c "import onnxruntime as o; getattr(o, 'preload_dlls', lambda: None)(); print('ORT:', o.__version__, o.get_available_providers())"
> ```

- **YOLO / Model dönüştürme (isteğe bağlı):** Yalnızca `ros2_ws/src/araba/scripts/lane_yolo_node.py` (`lane_yolo.launch.py`) ve `ros2_ws/src/araba/scripts/onnx/convert_to_onnx.py` için gerekir:
  ```bash
  python3 -m pip install --user --break-system-packages ultralytics
  ```

#### Çalışma Alanının Derlenmesi (Colcon)

```bash
source /opt/ros/jazzy/setup.bash
cd ~/sim_deosv2/ros2_ws
rm -rf build install log
colcon build --symlink-install --packages-select araba
source install/setup.bash
```

> **Neden `--symlink-install` önemlidir?**  
> `ros2_ws/src/araba/CMakeLists.txt` içinde `.py` uzantısıyla (RENAME yapılmadan) kurulan düğümler (`lane_test_node.py`, `lane_yolo_node.py`, `autonomous_control_node.py`, `lidar_obstacle_node.py`, `avoidance_node.py`, `final_odom_node.py`, `mission_planning_node.py`, `vehicle_controller_node.py` vb.) `--symlink-install` sayesinde doğrudan kaynak dosyalara sembolik bağlanır. Böylece Python kodlarındaki değişiklikler yeniden `colcon build` almadan anında geçerli olur.

#### Gazebo Trafik Işığı C++ Eklentilerinin Derlenmesi (`ogre2` + `ogre`)

`sim_deosv2.launch.py`, seçilen render motoruna göre iki farklı eklentiyi otomatik kullanır: `ogre2` için `libTrafficLightPlugin.so` (`VisualCmd`), `ogre` için `libTrafficLightPluginYuv2.so` (`Pose` tabanlı).

```bash
cd ~/sim_deosv2
mkdir -p plugins "$HOME/.gz/sim/plugins"
rm -rf models/.build_orig_tl models/traffic_light/build \
  plugins/libTrafficLightPlugin.so plugins/libTrafficLightPluginYuv2.so

# ogre2 için orijinal eklenti (libTrafficLightPlugin.so)
ORIG_TL="$PWD/ros2_ws/src/araba/models/traffic_light"
cmake -S "$ORIG_TL" -B models/.build_orig_tl -DCMAKE_BUILD_TYPE=Release
cmake --build models/.build_orig_tl -j"$(nproc)"
cp models/.build_orig_tl/libTrafficLightPlugin.so plugins/
cp models/.build_orig_tl/libTrafficLightPlugin.so "$HOME/.gz/sim/plugins/"
rm -rf models/.build_orig_tl

# ogre yedek modu için Pose tabanlı eklenti (libTrafficLightPluginYuv2.so)
cmake -S models/traffic_light -B models/traffic_light/build -DCMAKE_BUILD_TYPE=Release
cmake --build models/traffic_light/build -j"$(nproc)"
cp models/traffic_light/build/libTrafficLightPluginYuv2.so plugins/
rm -rf models/traffic_light/build

file plugins/libTrafficLightPlugin.so plugins/libTrafficLightPluginYuv2.so
```

---

## 3. Çalıştırma Komutları

### 3.1. Hızlı Terminal Başlatıcı (`sim_deosv2` / `baslat.sh`)

Tüm otonom sistemler her modda arka planda çalışır; **`1`–`4`** tuşları yalnızca hangi pencerelerin açılacağını belirler:

```bash
sim_deosv2                  # İnteraktif menü (tek tuşla 1-4 seçimi)
bash ./baslat.sh            # Klasör içinden aynı menüyü açar

sim_deosv2 1                # [1] Sadece Gazebo (tüm sistemler arka planda)
sim_deosv2 2                # [2] Gazebo + Şerit Takip
sim_deosv2 3                # [3] Gazebo + Şerit + RViz2
sim_deosv2 4                # [4] Tam Görünüm (Gazebo + Şerit + Tabela/Işık + RViz2)
sim_deosv2 --check          # ROS 2, workspace, eklenti ve ORT/NumPy tanı kontrolü
sim_deosv2 1 --dry-run      # Çalıştırılacak ros2 launch komutunu yazdır
```

Menüde WSL2 + NVIDIA GPU tespitinde `render_engine:=ogre2` ve `wsl_nvidia_adapter:=true` otomatik uygulanır (NVIDIA yoksa `ogre`). Tek tuşla değiştirilebilen ayarlar:
- `[e]` Render Motoru (`auto` / `ogre2` / `ogre`)
- `[g]` GPU Sağlayıcı (`auto` / `cuda` / `cpu`)
- `[f]` RTF (`auto` / `1.0`)
- `[d]` Algılama Dashboard (`show_dashboard`)

Ek launch argümanları doğrudan sona eklenebilir:
```bash
sim_deosv2 3 det_every_n:=2 show_dashboard:=true
```

### 3.2. Ana Simülasyon (`sim_deosv2.launch.py`)

Manuel çalıştırmadan önce ortamı yükleyin:
```bash
source /opt/ros/jazzy/setup.bash
source ~/sim_deosv2/ros2_ws/install/setup.bash
```

```bash
# Varsayılan: benim_dunyam.sdf + ogre2 + tam otonom + final_odom + TensorRT FP16/CUDA
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre2 low_spec:=false show_window:=true

# Manuel WASD sürüş (ışık/levha/engel güvenlik katmanı aktif kalır)
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py manuel:=true

# Headless mod (Gazebo GUI ve OpenCV penceresi olmadan)
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py headless:=true show_window:=false

# Çift GPU'lu WSL2 dizüstü (NVIDIA adaptörünü zorla)
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre2 show_window:=true wsl_nvidia_adapter:=true

# TensorRT derlemesini beklemeden doğrudan CUDA ile başlatma
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre2 show_window:=true gpu_provider:=cuda

# Ogre 1 ile başlatma (otomatik libTrafficLightPluginYuv2.so kullanılır)
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre show_window:=true

# Gerçek zaman hızını 1.0x olarak çalıştırma
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre2 show_window:=true real_time_factor:=1.0

# Uzak Mac NPU sunucusu ile (bkz. npu başlatma.md)
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre show_window:=true npu_host:=192.168.83.1
```

**Gerçek Yarışma Sahası Dünyasında (`saha_dunyasi.sdf`) Başlatma:**  
`mission_file`, `centerlines_file` ve `spawn_*` argümanları `auto` bırakıldığında `saha_dunyasi.sdf` için otomatik çözümlenir (`saha_deneme_gorev.geojson`, `map_islenmis.geojson`, `-38.53, -0.91, 0.10, -0.85`):
```bash
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  world:=saha_dunyasi.sdf render_engine:=ogre2 show_window:=true
```

**Desteklenen tüm `sim_deosv2.launch.py` argümanları (25 argüman):**

| Argüman | Varsayılan | Açıklama |
|---|---|---|
| `headless` | `false` | `true` ise Gazebo `-s` (yalnızca sunucu) modunda açılır |
| `gui_config` | `gz_gui_light.config` | Gazebo GUI yapılandırma dosyası (boş bırakılırsa varsayılan GUI açılır) |
| `render_engine` | `ogre2` | Gazebo render motoru (`ogre2`: orijinal `libTrafficLightPlugin.so`; `ogre` / diğer: `libTrafficLightPluginYuv2.so`) |
| `rviz` | `false` | `true` (ve `headless:=false`) ise RViz2 açılır (`config/lidar_view.rviz`) |
| `low_spec` | `false` | `true` ise sensör hızları düşürülür (`xacro`), `process_every_n=2` ve RTF `0.35 / 35 Hz` uygulanır |
| `manuel` | `false` | `true` ise `autonomous_control_node` + `vehicle_controller_node` yerine `keyboard_teleop` başlar (`start_delay_s=0.0`) |
| `show_window` | `false` | `lane_test_yuv_node.py` OpenCV/Qt5 şerit önizleme penceresini açar/kapatır |
| `show_det_window` | `false` | `camera_perception_yuv_node.py` nesne/tabela tespit penceresini açar/kapatır |
| `show_dashboard` | `false` | `perception_pipeline_node.py` 4 panelli Tkinter dashboard penceresini açar/kapatır (`python3-tk` gerekir) |
| `npu_host` | `""` | Boş ise yerel `gpu_session.py` (TRT/CUDA/CPU) kullanılır; IP verilirse uzak YUV420p NPU sunucusuna bağlanır |
| `npu_port` | `5555` | Uzak YUV420p NPU TCP portu |
| `draw_scale` | `1.0` | Şerit önizleme çizim ölçeği (`1.0`: tam `1280×720`) |
| `world` | `benim_dunyam.sdf` | `worlds/` altındaki SDF dünya dosyası (`benim_dunyam.sdf` veya `saha_dunyasi.sdf`) |
| `mission_file` | `auto` | Görev noktaları GeoJSON yolu (`auto`: `teknofest_gorev.geojson` / `saha_deneme_gorev.geojson`) |
| `centerlines_file` | `auto` | Yol ağı GeoJSON yolu (`auto`: `teknofest_centerlines.geojson` / `map_islenmis.geojson`) |
| `localization` | `final_odom` | `final_odom` (GPS+IMU+odom füzyonu) veya `ekf` (`robot_localization` + `lidarfilters.launch.py`) |
| `spawn_x`, `spawn_y`, `spawn_z`, `spawn_yaw` | `auto` | Spawn pozu (`benim_dunyam`: `45.31, 16.0, 0.10, 1.58`; `saha_dunyasi`: `-38.53, -0.91, 0.10, -0.85`) |
| `gpu_provider` | `auto` | `onnxruntime` sağlayıcı seçimi (`auto` / `trt` / `cuda` / `cpu`) |
| `trt_fp16` | `true` | TensorRT motor derlemesinde FP16 hassasiyetini açar/kapatır |
| `det_every_n` | `1` | `low_spec:=false` iken tespit sıklığı (`1`: her karede; `2`: iki karede bir) |
| `wsl_nvidia_adapter` | `false` | `true` ise `MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` ortam değişkeni ayarlanır |
| `real_time_factor` | `auto` | `set_physics` RTF ayarı (`auto` → `low_spec:=false`: `0.5 / 50 Hz`, `low_spec:=true`: `0.35 / 35 Hz`; sayı verilirse ör. `1.0` → `1.0 / 100 Hz`) |

### 3.3. Paket İçi Diğer Launch Dosyaları (`ros2_ws/src/araba/launch/`)

| Launch Dosyası | Amaç ve Kullanım |
|---|---|
| `gazebo.launch.py` | `araba` paketinin temel simülasyon launch dosyası (`ros2 launch araba gazebo.launch.py`; `sim_deosv2` kök düğümleri yerine paket içi düğümleri çalıştırır) |
| `display.launch.py` | Sadece URDF modelini `joint_state_publisher_gui` + `rviz2` ile incelemek için: `ros2 launch araba display.launch.py` |
| `lane_test.launch.py` | İzole şerit segmentasyon testi (`lane_seg.onnx` + `lane_test_node.py` + `autonomous_control_node.py`, ağır algı düğümleri yok) |
| `lane_yolo.launch.py` | Alternatif şerit testi (`2206_2model.onnx` + `ultralytics` tabanlı `lane_yolo_node.py`; `device:=cpu` veya `device:=0` destekler) |
| `data_collect.launch.py` | Model çalıştırmadan ham `/camera/image` veri toplama ortamı (Gazebo + WASD teleop). İkinci terminalde `python3 ros2_ws/src/araba/scripts/dataset_recorder.py` çalıştırılır |
| `lidarfilters.launch.py` | Statik TF (`base_link -> odom_lidar`) + `pcl_ros` Voxel Grid filtresi (`leaf_size=0.2`) + `kiss_icp_node` (`/kiss/odometry`). `localization:=ekf` tarafından dahil edilir |
| `pcl_localization.launch.py` | `pcl_localization_ros2` ile PCD haritası (`maps/benim_dunyam.pcd` veya `map_file:=...`) üzerinde NDT eşleştirme tabanlı global lokalizasyon |

### 3.4. Başka Bilgisayara Paketleme (`paketle.sh`)

Derleme artıkları, Python önbellekleri, arşivler ve yabancı mimari `.so` dosyaları dışlanarak tek bir taşınabilir arşiv oluşturulur:

```bash
cd ~/sim_deosv2
bash ./paketle.sh            # ../sim_deosv2_portable.tar.gz oluşturur
bash ./paketle.sh --zip      # ../sim_deosv2_portable.zip oluşturur
bash ./paketle.sh --dry-run  # Arşiv oluşturmadan kaynakları doğrular
```

Hedef bilgisayarda:
```bash
tar -xzf sim_deosv2_portable.tar.gz   # veya: unzip sim_deosv2_portable.zip
cd sim_deosv2 && bash ./wsl_kurulum.sh
sim_deosv2
```

---

## 4. Proje Dizin Yapısı ve Tüm Dosyaların Görevleri

### 4.1. Kök Dizin (`sim_deosv2/`) ve Klasör Ağacı

```text
sim_deosv2/
├── sim_deosv2.launch.py          # Ana launch dosyası (GPU/TRT/NPU, dinamik eklenti, SHM, BLAS)
├── sim_deosv2_launcher.py        # İnteraktif terminal başlatıcı (1-4 mod, --check, --dry-run, --install-cmd)
├── baslat.sh                     # sim_deosv2_launcher.py kısayol betiği
├── wsl_kurulum.sh                # Otomatik kurulum (colcon, eklentiler, GPU pip, global komut)
├── paketle.sh                    # Taşınabilir .tar.gz / .zip paketleyici
├── gpu_session.py                # TensorRT FP16 → CUDA → CPU ortak ONNX Runtime oturum yardımcısı
├── yuv_npu_client.py             # Saf YUV420p (I420) uzak NPU TCP istemcisi
├── mac_npu_yuv_server.py         # İsteğe bağlı Mac Apple Silicon (CoreML) YUV420p çıkarım sunucusu
├── camera_perception_yuv_node.py # Aktif nesne/tabela/ışık tespit düğümü (detection.onnx)
├── lane_test_yuv_node.py         # Aktif 3 aşamalı asenkron şerit segmentasyon düğümü (model.onnx)
├── lidar_obstacle_node.py        # Aktif LiDAR engel + ışık direği kümeleme düğümü
├── perception_pipeline_node.py   # Aktif merkezi algı füzyon + karar orkestratörü
├── mission_planning_node.py      # Aktif GeoJSON görev + yol grafı planlayıcısı
├── traffic_light_logic.py        # Kök trafik ışığı durum makinesi modülü
├── traffic_sign_logic.py         # Kök trafik levhası ve dönüş izni modülü
├── geo_utils.py                  # WGS84/ENU ve Haversine önbellekli coğrafi yardımcı modül
├── fastdds_shm.xml               # FastDDS 32 MB paylaşımlı bellek (SHM) + UDPv4 profili
├── gz_gui_light.config           # Hafif 640×480 6 eklentili Gazebo GUI yapılandırması (ogre2)
├── requirements.txt              # Temel Python bağımlılıkları (onnxruntime, numpy<2)
├── pyrightconfig.json            # IDE/Pyright extraPaths yapılandırması
├── test_*.py                     # 9 adet kök birim ve regresyon testi
├── models/traffic_light/         # ogre yedek modu için Pose tabanlı trafik ışığı modeli & C++ eklenti kaynağı
├── plugins/                      # Derlenmiş Gazebo .so eklentileri (git tarafından dışlanır)
└── ros2_ws/
    ├── otonom_projem/            # Ek Gazebo model ve harita kaynak dizini (COLCON_IGNORE içerir)
    └── src/araba/                # Ana ROS 2 paketi
        ├── package.xml           # Paket meta verileri ve bağımlılıklar
        ├── CMakeLists.txt        # Kurulum ve symlink-install tanımları
        ├── config/               # EKF, RViz, eklem ve ros2_control ayarları
        ├── launch/               # Paket içi launch dosyaları
        ├── maps/                 # 3B PCD haritaları
        ├── meshes/               # Araç ve sensör STL modelleri (lowpoly dahil)
        ├── missions/             # GeoJSON görev / yol ağı dosyaları ve rota önizlemeleri
        ├── models/               # 29 Gazebo modeli (levhalar, koni, bariyer, yaya, traffic_light vb.)
        ├── urdf/                 # araba.urdf ve araba.csv
        ├── worlds/               # Gazebo SDF dünyaları ve zemin dokuları
        └── scripts/              # ROS 2 düğümleri, saf Python algoritma modülleri
            ├── deos_algorithms/  #   from deos_algorithms.xxx sanal paket köprüsü
            ├── onnx/             #   ONNX/PyTorch modelleri ve convert_to_onnx.py
            ├── sensors/          #   Ortak sensör veri sınıfları (types.py)
            └── tools/            #   Harita/rota üretimi, kayıt araçları
                └── tests/        #   16 paket testi + sim_kavsak_hizli.py
```

**Kök dizindeki altyapı, yapılandırma ve doküman dosyaları:**

| Dosya | Görevi |
|---|---|
| `sim_deosv2.launch.py` | Tüm simülasyon yığınını başlatır; `render_engine` değerine göre trafik ışığı eklentisini seçer, `LD_LIBRARY_PATH`'e CUDA/TensorRT yollarını ekler, `fastdds_shm.xml` ve BLAS thread sınırlarını (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) ayarlar ve `set_physics` servis çağrısıyla RTF'yi yapılandırır. |
| `sim_deosv2_launcher.py` & `baslat.sh` | Standart kütüphane (`stdlib-only`) tabanlı interaktif terminal menüsü; donanım/WSL2 GPU algılama, `1`–`4` pencere modları, `--check` tanı komutu, `--dry-run` ve `--install-cmd` (`~/.local/bin/sim_deosv2`) desteği sağlar. |
| `wsl_kurulum.sh` | Sistem paket kontrolü, `araba` `colcon build`, her iki trafik ışığı eklentisinin derlenmesi, `x86_64` GPU Python kurulumu ve global `sim_deosv2` kurulumu. |
| `paketle.sh` | `sim_deosv2` ve `ros2_ws/` (`src/araba` + `otonom_projem`) içeriğini derleme/önbellek artıkları ve yabancı `.so` dosyaları olmadan `.tar.gz` veya `--zip` olarak paketler. |
| `gpu_session.py` | `TensorrtExecutionProvider` (FP16 + `~/.cache/deos_trt/<model>` önbelleği) → `CUDAExecutionProvider` → `CPUExecutionProvider` sırasıyla ONNX Runtime oturumu açan, warmup ve fallback yöneten yardımcı modül. |
| `yuv_npu_client.py` | Uzak Mac NPU sunucusuna kalıcı TCP bağlantısıyla saf YUV420p (`I420`, `640×640`) kare gönderip `zlib` sıkıştırılmış sonuç alan istemci (eski RGB/JPEG sunuculara otomatik fallback destekli). |
| `mac_npu_yuv_server.py` | İsteğe bağlı Apple Silicon Mac NPU (`CoreMLExecutionProvider`) çıkarım sunucusu; yalnızca `onnxruntime` ve `numpy` gerektirir (`OpenCV`/`Pillow` gerekmez). |
| `fastdds_shm.xml` | `1280×720` kamera (~2.76 MB) ve 16 katmanlı LiDAR (~1.08 MB) mesajlarında paket kaybını önleyen `32 MB` SHM segment (`maxMessageSize=4 MB`) + `4 MB` UDPv4 yedeği profili. |
| `gz_gui_light.config` | `640×480` boyutlandırılabilir, varsayılan `ogre2` motorlu ve 6 temel eklentili (`MinimalScene`, `GzSceneManager`, `InteractiveViewControl`, `CameraTracking`, `WorldControl`, `WorldStats`) hafif Gazebo GUI dosyası. |
| `requirements.txt` | Temel Python paket sürümleri (`onnxruntime>=1.20.0`, `numpy>=1.24.0,<2`). |
| `pyrightconfig.json` | Pyright/Pylance için `.`, `./ros2_ws/src/araba/scripts`, `./ros2_ws/install/araba/lib/araba` ve `/opt/ros/jazzy/lib/python3.12/site-packages` arama yollarını tanımlar. |
| `.gitignore` | Python önbellekleri, pytest önbelleği ve araç artıkları için Git dışlama dosyası. |
| `başlatma_rehberi.md` | Hızlı kurulum, `sim_deosv2` menüsü, paketleme ve manuel başlatma komutlarını özetleyen kısa rehber. |
| `npu başlatma.md` | İsteğe bağlı uzak Apple Silicon Mac NPU (`npu_host:=<IP>`) kurulum, başlatma ve sorun giderme rehberi. |
| `Simulasyon_rapor.md` | Projenin geliştirme süreci, format/performans ölçümleri ve sürüm bazlı değişiklik raporu. |

### 4.2. Kök Dizin Aktif Algı, Planlama ve Mantık Dosyaları (`sim_deosv2/`)

`sim_deosv2.launch.py` aşağıdaki kök dosyalarını doğrudan `python3` ile çalıştırır (ve Python import önceliğinde `ros2_ws/src/araba/scripts/` karşılıklarının önünde yer alır):

| Dosya | Yayın/Abone Özeti ve Görevi |
|---|---|
| `camera_perception_yuv_node.py` | `/camera/image` (`depth=1`, `BEST_EFFORT`) → `detection.onnx` (29 Türkçe sınıf, `gpu_session.py` veya uzak NPU, sınıf bazlı `xyxy` NMS) → `/perception/detections` (`Float32MultiArray`) ve `/perception/sign_image`. HUD üzerinde `[GPU:TRT]` / `[GPU:CUDA]` / `[CPU]` rozeti gösterir. |
| `lane_test_yuv_node.py` | `/camera/image` → `model.onnx` (YOLO-seg) → 3 aşamalı asenkron pipeline (çıkarım / merkez-nokta + publish / ana-thread Qt5 önizleme `ui_max_fps=12.0`). Sınıf bazlı `xyxy` NMS ve koşullu turuncu koni beyaz-çizgi kurtarması içerir; `/perception/center_pts` ve `320×180` (`lane_mask_step:=4`, `~57.6 KB`) `/perception/lane_mask` yayınlar. |
| `lidar_obstacle_node.py` | `/lidar/scan/points` → sıfır-kopya `float32`/yapılandırılmış dtype açma, tek geçişli koridor+direk kutu ön-filtresi, Öklid kümeleme, çift kapı (harita yol maskesi + ölçeklenen kamera şerit maskesi) → `/perception/lidar_obstacles` (JSON) ve `/perception/pole_candidates`. |
| `perception_pipeline_node.py` | Merkezi algı orkestratörü (`use_sim_time:=true`). Kamera tespitleri + LiDAR engelleri + direk adayları + IMU + odom verilerini `perception_fusion.fuse()` ile sınıflandırır; `traffic_light_logic`, `traffic_sign_logic`, `ObstacleLogic`, `ParkingLogic` ve `DecisionArbiter` çalıştırır. Tembel GUI importları (`show_dashboard:=true` iken Tkinter 4 panelli dashboard) ve tabela panel önbelleği içerir. |
| `mission_planning_node.py` | GeoJSON görev + yol grafı planlayıcısı (`RouteGraph`, `route_planner`, `MissionManager`, `WaypointManager`). ENU yaw → pusula çevrimi, `heading_source:=final_odom` iken gereksiz `/imu/data` aboneliğini kapatma, kavşak dönüş yayları, döner kavşak halka takibi, levha/girilmez kısıtı ve durak cebi S-manevrası üretir. |
| `traffic_light_logic.py` | Çoklu kare onaylı, bağlam duyarlı trafik ışığı durum makinesi ve kırmızı ışık commit/kilit mantığı. |
| `traffic_sign_logic.py` | 26+ Türkçe trafik levhası için hız sınırı, zorunlu STOP duruşu ve `TurnPermissions` dönüş/girilmez kısıtları. |
| `geo_utils.py` | Önbellekli `wgs84_meters_per_deg` ve domain korumalı `haversine_m()` coğrafi hesaplama yardımcıları. |

### 4.3. ROS 2 Paketi Temel Dosyaları (`ros2_ws/src/araba/` & `ros2_ws/otonom_projem/`)

- **`ros2_ws/src/araba/package.xml`**: `araba` paketinin (`ament_cmake`, sürüm `1.0.0`) meta verileri ve bağımlılıkları (`robot_state_publisher`, `joint_state_publisher_gui`, `rviz2`, `ros_gz_sim`, `ros_gz_bridge`, `xacro`, `rclpy`, `std_msgs`, `sensor_msgs`, `nav_msgs`, `geometry_msgs`, `cv_bridge`, `tf2_ros`, `robot_localization`, `pcl_ros`, `pcl_conversions`).
- **`ros2_ws/src/araba/CMakeLists.txt`**: `config`, `launch`, `maps`, `meshes`, `missions`, `models`, `urdf`, `worlds` dizinlerini `share/araba/` altına; `scripts/onnx` dizinini `share/araba/models/onnx/` altına; `scripts/deos_algorithms` ve `scripts/sensors/` dizinleri ile Python düğümlerini ve saf Python algoritma modüllerini `lib/araba/` altına kurar.
- **`ros2_ws/otonom_projem/`**: `COLCON_IGNORE` dosyasıyla `colcon` derlemesinden hariç tutulan ek Gazebo model (`models/`) ve harita (`teknofest_haritası/`) kaynak dizinidir; `sim_deosv2.launch.py` tarafından `GZ_SIM_RESOURCE_PATH` içine eklenir.

### 4.4. Yapılandırma Dosyaları (`ros2_ws/src/araba/config/`)

| Dosya | Görevi |
|---|---|
| `ekf.yaml` | `robot_localization` için `ekf_filter_node` (`frequency: 30.0`, `two_d_mode: true`) ve `navsat_transform` (`wait_for_datum: true`, `datum: [40.7899, 29.5089, 0.0]`) parametreleri |
| `gz_ros2_control.yaml` | `ros2_control` için alternatif kontrolcü yapılandırması. Mevcut `araba.urdf` doğrudan Gazebo `AckermannSteering` eklentisini kullandığı için şu an aktif değildir |
| `joint_names_araba.yaml` & `joint_names_araba_v2.yaml` | SolidWorks-to-URDF dışa aktarımından gelen eklem isim listeleri |
| `lidar_view.rviz` | `sim_deosv2.launch.py` (`rviz:=true`), `gazebo.launch.py` ve `display.launch.py` tarafından açılan RViz2 görselleştirme profili |

### 4.5. Araç Modeli, Mekanik ve Sensörler (`ros2_ws/src/araba/urdf/` & `meshes/`)

- **`urdf/araba.urdf`** (`xacro` parametreli `low_spec`, varsayılan `false`):
  - **Sürüş Eklentisi (`gz-sim-ackermann-steering-system`)**: `wheel_base=1.675 m`, `kingpin_width=1.486 m`, `wheel_separation=1.351 m`, `wheel_radius=0.25 m`, `max_velocity=5.56 m/s`, `min_velocity=-2.78 m/s`. `/cmd_vel` dinler, `/odom` yayınlar.
  - **Joint State Publisher (`gz-sim-joint-state-publisher-system`)**: `/model/araba/joint_state` yayınlar (köprü `/joint_states`'e çevirir).
  - **LiDAR (`lidar_sensor_link`)**: 16 dikey kanal (`±0.261799 rad / ±15°`), `360°` (`±3.14159265 rad`), `2118` yatay örnek @ `20 Hz` (`low_spec:=true` iken `1059` örnek @ `10 Hz`). `/lidar/scan` ve `/lidar/scan/points` yayınlar.
  - **Kamera (`cam_sensor_link`)**: Intel RealSense D415 benzetimi — `1280×720` RGB, `horizontal_fov=1.2113 rad` (~`69.4°`), `50 Hz` (`low_spec:=true` iken `15 Hz`). `/camera/image` ve `/camera/camera_info` yayınlar.
  - **IMU (`imu_sensor_link`)**: `100 Hz` (`low_spec:=true` iken `50 Hz`) → `/imu/data`.
  - **GPS (`gps_sensor_link`)**: `10 Hz` (`low_spec:=true` iken `5 Hz`) → `/gps/fix`.
- **`urdf/araba.csv`**: SolidWorks URDF dışa aktarımının kütle, atalet momenti ve eklem tablosu (referans).
- **`meshes/*.STL`**: Şasi (`base_link.STL`, `base_link_lowpoly.STL`), 4 tekerlek (`on_*_lowpoly.STL` dahil), 2 ön direksiyon mafsalı ve 4 sensörün (`cam`, `gps`, `imu`, `lidar`) STL dosyaları.

### 4.6. Dünyalar, Haritalar, Görevler ve Gazebo Modelleri

- **`ros2_ws/src/araba/worlds/`**:
  - `benim_dunyam.sdf`: Ana TEKNOFEST simülasyon parkuru (GPS datumu: `40.7899, 29.5089`).
  - `saha_dunyasi.sdf`: Gerçek yarışma sahası yol ağından üretilen `saha_zemin.png` dokusunu kullanan dünya (aynı GPS datumu).
  - `map.jpeg`, `map1.png`, `map_clean.png`, `saha_zemin.png`, `tunnel.STL`: Zemin dokuları ve tünel 3B modeli (`benim_dunyam.sdf.save` eski yedektir).
- **`ros2_ws/src/araba/maps/`**:
  - `benim_dunyam.pcd`: Simülasyon parkuru 3B nokta bulutu haritası (NDT lokalizasyon için).
  - `saha_haritasi.pcd`: Gerçek saha 3B PCD haritası.
- **`ros2_ws/src/araba/missions/`**:
  - `teknofest_centerlines.geojson` & `teknofest_gorev.geojson`: `benim_dunyam.sdf` çift şeritli yol ağı ve görev noktaları.
  - `test_gorev_kavsak.geojson`: Kavşak dönüşlerini test etmek için görev dosyası.
  - `map.geojson`, `map_islenmis.geojson`, `saha_deneme_gorev.geojson`: Ham saha yol ağı, işlenmiş tek yön/tünel etiketli yol ağı ve saha deneme görev noktaları.
  - `rota_onizleme.png`, `rota_onizleme_node10.png`, `saha_onizleme.png`: Önizleme araçlarıyla üretilen rota görselleri.
- **`ros2_ws/src/araba/models/`** (29 girdi): Tüm TEKNOFEST trafik levhaları (`doner_kavsak`, `dur`, `durak`, `gidis_gelis`, `girilmez`, `ilerden_saga`, `ilerden_sola`, `ileri_mecburi`, `ileri_ve_saga`, `ileri_ve_sola`, `park_yapilmaz`, `park_yeri`, `saga_daralan`, `saga_donulmez`, `saga_mecburi`, `sagdan_gidin`, `sola_daralan`, `sola_donulmez`, `sola_mecburi`, `soldan_gidin`, `tunel`, `yaya_gecidi`), `red_barrier`, `white_barrier`, `traffic_cone`, `walking_actor`, `teknofest_haritası`, `trafik_isik` ve `ogre2` için **`traffic_light`** (`TrafficLightPlugin.cc`, `CMakeLists.txt`, `build_and_install.sh`, `controller.sh`).
- **`models/traffic_light/` & `plugins/`**: `ogre` render motoru yedeği için konum-anahtarlı (`Pose` tabanlı) `TrafficLightPluginYuv2.cc`, `model.sdf`, `model.config`, `meshes/` ve derlenmiş `.so` eklentilerinin (`libTrafficLightPlugin.so`, `libTrafficLightPluginYuv2.so`) tutulduğu dizinler.

### 4.7. ROS 2 Paket Düğümleri (`ros2_ws/src/araba/scripts/`)

#### `sim_deosv2.launch.py` İçinde Çalışan Paket Düğümleri

| Dosya | Yayın/Abone Özeti ve Görevi |
|---|---|
| `avoidance_node.py` | `gap_avoid_logic` sarmalayıcısı. `/perception/lidar_obstacles` üzerinde çoğunluk filtresi uygular ve `/planning/lateral_offset` (+ = SOL) ile kaçınma direksiyon düzeltmesi yayınlar. |
| `final_odom_node.py` | Varsayılan lokalizasyon düğümü (50 Hz). `/gps/fix` + `/imu/data` + `/odom` verilerini dünya ENU çerçevesinde birleştirip `/localization/odom/final` yayınlar. |
| `autonomous_control_node.py` | `/perception/center_pts` + `/planning/lateral_offset` dinleyen P kontrolcü + Ackermann dönüşümü (`cam_width=1280.0`, `speed_scale=8.0`). `/cmd_vel_lane` yayınlar. |
| `vehicle_controller_node.py` | Kontrol katmanı hakemi (arbiter). Öncelik sırası: `OVERRIDE > MANEUVER > TURN > LANE > PLAN > STOP`. `/cmd_vel_raw` yayınlar. |
| `speed_controller_node` (`speed_controller_node.py`) | Hız güvenlik katmanı (`start_delay_s=10.0`, `manuel:=true` iken `0.0`). `/cmd_vel_raw` + ışık/levha/engel kararlarını birleştirir; acil fren, duruş ve eğrilik hız tavanı uygulayıp nihai `/cmd_vel` komutunu gönderir. |
| `keyboard_teleop` (`keyboard_teleop.py`) | `manuel:=true` veya `data_collect.launch.py` ile çalışan `pynput` tabanlı WASD + Space + ESC/Q klavye kontrolcüsü. |

#### Paket İçi Temel / Alternatif / Gerçek Araç Düğümleri

| Dosya | Görevi |
|---|---|
| `camera_perception_node.py` | `gazebo.launch.py` tarafından kullanılan temel CPU `detection.onnx` düğümü (`sim_deosv2.launch.py` yerine kökteki `camera_perception_yuv_node.py` dosyasını çalıştırır). |
| `lane_test_node.py` | `gazebo.launch.py` ve `lane_test.launch.py` tarafından kullanılan temel şerit segmentasyon düğümü (`sim_deosv2.launch.py` yerine kökteki `lane_test_yuv_node.py` dosyasını çalıştırır). |
| `lidar_obstacle_node.py` | `gazebo.launch.py` tarafından kullanılan paket içi LiDAR kümeleme düğümü (`sim_deosv2.launch.py` yerine kökteki optimize sürüm çalışır). |
| `perception_pipeline_node.py` | `gazebo.launch.py` tarafından kullanılan paket içi algı orkestratörü (`sim_deosv2.launch.py` yerine kökteki sürüm çalışır). |
| `mission_planning_node.py` | `gazebo.launch.py` tarafından kullanılan paket içi görev planlama düğümü (`sim_deosv2.launch.py` yerine kökteki sürüm çalışır). |
| `lane_perception_node.py` | `model.onnx` için polinomial eğri uydurmalı alternatif/eski şerit algılama düğümü. |
| `lane_yolo_node.py` | `ultralytics.YOLO(..., task='segment')` ve `masks.xy` poligonlarıyla çalışan alternatif şerit takip düğümü (`lane_yolo.launch.py`). |
| `perception_fusion_node.py` | Gerçek araç (`/deos/...` topic ağacı) için yazılmış üretim sürümü algı füzyon düğümü. |
| `dataset_recorder.py` | `data_collect.launch.py` açıkken araç ilerledikçe `/camera/image` üzerinden ham PNG kareler kaydeden araç. |
| `remote_onnx_client.py` | Paket içi kalıcı TCP ONNX çıkarım istemcisi (kökteki `yuv_npu_client.py` bunun saf YUV420p uzantısıdır). |

### 4.8. Saf Python Algoritma Modülleri (`ros2_ws/src/araba/scripts/`)

Bu modüller ROS bağımsızdır (`rclpy` kullanmaz) ve hem düğümlerde hem testlerde doğrudan import edilir:

- **Köprü ve Ortak Tipler:**
  - `deos_algorithms/__init__.py`: `from deos_algorithms.xxx import ...` çağrılarını gerçek modüllere yönlendiren `sys.meta_path` sanal paket köprüsü.
  - `sensors/types.py`: `StereoBbox`, `LidarObstacle`, `ImuSample` veri sınıfları.
  - `ros_topic_layout.py`: Gerçek araç için `/deos/...` standart ROS 2 topic hiyerarşisini üreten `build_deos_topics()`.
  - `geo_utils.py`: Paylaşımlı `haversine_m()` GPS mesafe hesabı (kök dizindeki `geo_utils.py` önbellekli `wgs84_meters_per_deg` ekler).
- **Görev ve Rota Katmanı:**
  - `geojson_mission_reader.py`: GeoJSON görev dosyasını okuyup `MissionPlan` / `MissionPoint` üretir.
  - `route_graph.py`: Centerline GeoJSON'undan yönlü/tünelli yol grafı (`RouteGraph`) kurar; Dijkstra ve zorunlu tünel rotası hesaplar.
  - `route_planner.py`: Görev noktalarını yol grafına bağlayıp en kısa rotayı ve yeniden planlamayı (replanning) üretir.
  - `waypoint_manager.py`: GPS + pusula yönüne göre `steering_ref`, cross-track error ve varış kontrolü üretir.
  - `mission_manager.py`: `PICKUP`/`DROPOFF` bekleme, `PARK` modu ve zaman aşımı davranışlarını yönetir.
- **Algı Füzyonu, Karar ve Kaçınma Katmanı:**
  - `perception_fusion.py`: Ham kamera/LiDAR/IMU verilerini ışık, levha, engel ve park adaylarına sınıflandırır (`fuse()`).
  - `safety_logic.py`: Koridor modeli, pinhole mesafe kestirimi, `SimpleTracker` ve 3 seviyeli çarpışma tehdit analizi.
  - `obstacle_logic.py`: Yaya (dinamik) ve koni/bariyer (statik) davranış makinesi.
  - `gap_avoid_logic.py`: Boşluk-takibi (VFH benzeri) engelden kaçınma mantığı.
  - `traffic_light_logic.py`: Paket içi trafik ışığı karar modülü (kök dizinde güncel sürümü bulunur).
  - `traffic_sign_logic.py`: Paket içi 26+ Türkçe trafik levhası karar modülü (kök dizinde güncel sürümü bulunur).
  - `slalom_logic.py`: Koni parkuru için S-weave slalom durum makinesi (`sim_deosv2.launch.py` içinde varsayılan `enable_slalom:=false`).
  - `parking_logic.py`: 4 fazlı dik/paralel park durum makinesi.
  - `lane_violation.py`: 10 saniyelik dilimlerde şerit ihlali sayacı (`LaneViolationTracker`).
  - `decision_arbiter.py`: Tüm modüllerin aday kararlarını öncelik sırasına göre tek bir `FinalDecision` çıktısında birleştirir.
- **`README_ALGORITHMS.md`**: Algoritma modüllerinin mimari özet dokümanı.

### 4.9. Yapay Zeka Modelleri (`ros2_ws/src/araba/scripts/onnx/`)

| Dosya | Boyut | Kullanım Yeri |
|---|---|---|
| `model.onnx` | ~46 MB | **Aktif** YOLOv8s-seg şerit segmentasyon modeli (`sim_deosv2.launch.py` → `lane_test_yuv_node.py`) |
| `detection.onnx` | ~43 MB | **Aktif** 29 sınıflı trafik levhası / ışık / koni / bariyer / yaya tespit modeli (`camera_perception_yuv_node.py`) |
| `lane_seg.onnx` | ~13 MB | Eski/hafif şerit segmentasyon modeli (`lane_test.launch.py` varsayılanı) |
| `2206_2model.onnx` | ~13 MB | `lane_yolo.launch.py` (`lane_yolo_node.py`) için kullanılan segmentasyon modeli |
| `2206model.onnx` | ~13 MB | Deneysel/yedek şerit segmentasyon modeli |
| `smallmodel.pt` | ~46 MB | PyTorch kaynak ağırlık dosyası (açılmış arşivi: `smallmodel/`) |
| `convert_to_onnx.py` | — | `smallmodel.pt` dosyasını `model.onnx` formatına dönüştüren betik |

### 4.10. Yardımcı Araçlar (`ros2_ws/src/araba/scripts/tools/`)

| Araç | Görevi |
|---|---|
| `build_pcd_map.py` | Aracı `teknofest_centerlines.geojson` boyunca Gazebo'da ışınlayıp LiDAR taramalarını birleştirerek `maps/benim_dunyam.pcd` haritasını üretir. |
| `generate_teknofest_geojson.py` | `benim_dunyam.sdf` parkur geometrisinden çift şeritli `teknofest_centerlines.geojson` ve `teknofest_gorev.geojson` üretir. |
| `prepare_saha_geojson.py` | Ham QGIS `map.geojson` dosyasını temizler; köşeleri birleştirir, tek yön ve tünel etiketlerini atar ve `map_islenmis.geojson` üretir. |
| `generate_saha_ground.py` | `map_islenmis.geojson` yol ağından `worlds/saha_zemin.png` Gazebo zemin dokusunu çizer. |
| `render_route_preview.py` | `map.jpeg` üzerine yol grafını, yön oklarını, tüneli ve rotayı çizerek `missions/rota_onizleme.png` üretir. |
| `render_saha_preview.py` | Gerçek saha yol ağını görselleştirir (`missions/saha_onizleme.png`) ve `missions/saha_deneme_gorev.geojson` üretir. |
| `sim_report_recorder.py` | Simülasyon koşusu sırasında ROS topic ve konum verilerini rapor dosyalarına kaydeder. |

### 4.11. Birim ve Regresyon Testleri

#### Kök Dizin Testleri (`sim_deosv2/test_*.py` — 9 dosya)

| Test Dosyası | Doğruladığı Davranış |
|---|---|
| `test_cone_lane_fix.py` | Koni bölgesinde sınıf bazlı NMS ve koşullu beyaz çizgi şerit kurtarma |
| `test_gpu_migration.py` | `gpu_session.py`, düğüm GPU bağlantıları, asenkron yerel çıkarım, launch yapılandırması ve sunucu eşlemeleri |
| `test_lane_perf.py` | `lane_test_yuv_node.py` ve `yuv_npu_client.py` eşdeğerlik, parity ve performans testleri |
| `test_launcher.py` | `sim_deosv2_launcher.py`, `baslat.sh`, `paketle.sh` ve yeni pencere launch argümanları |
| `test_lidar_tunnel_fix.py` | `lidar_obstacle_node.py` tünel/köprü dikey duvar filtresi |
| `test_planning_and_sign_fixes.py` | Trafik levhası kapıları (`NO_ENTRY`/dönüş), planlama düzeltmeleri ve temiz `SIGINT` kapanışı |
| `test_traffic_light_fixes.py` | Trafik ışığı mantığı, direk mesafe kapısı ve durum yayınlama |
| `test_yuv231_optimizations.py` | Sıfır-kopya LiDAR, küçültülmüş `lane_mask`, tembel import, önbellekleme ve BLAS sınır testleri |
| `test_yuv_bridge.py` | Saf `I420` YUV420p aktarımı, NumPy çözücü paritesi, NMS ve fallback testleri |

#### Paket İçi Testler (`ros2_ws/src/araba/scripts/tools/tests/` — 16 test + 2B simülatör)

| Test Dosyası | Doğruladığı Davranış |
|---|---|
| `sim_kavsak_hizli.py` | Gazebo açmadan gerçek `MissionPlanningNode` koduyla kavşak, döner kavşak ve tünel dönüşlerini simüle eden 2B araç |
| `test_avoid_bias.py` | `avoidance_node` direksiyon düzeltmesi kuralları |
| `test_column_gate.py` | Kolon testi ve koni çarpma regresyon korumaları |
| `test_durak_maneuver.py` | Yön-tabanlı durak cebi S-manevrası |
| `test_gap_avoid.py` | `gap_avoid_logic` boşluk takibi ve asimetrik şerit bandı |
| `test_intersection_scope.py` | Kavşak geçişi sonrası yapışkan dönüş kısıtının temizlenmesi |
| `test_light_commit.py` | Kırmızı ışık commit bandı ve kilit mekanizması |
| `test_majority_filter.py` | `avoidance_node` çoğunluk filtresi |
| `test_obstacle_unknown_avoid.py` | `unknown` LiDAR kümesinin statik kaçınmaya girmesi ve acil fren kilidi koruması |
| `test_phase1_regressions.py` | Faz 1 (K-01..K-08) hata düzeltmeleri regresyon testleri |
| `test_phase2_regressions.py` | Faz 2 altyapı, projeksiyon, odom, kamera ön-işleme ve URDF/SDF regresyon testleri |
| `test_pole_distance.py` | LiDAR direk adayı çıkarımı ve kamera bbox eşleştirmesi |
| `test_roundabout_follow.py` | Döner kavşak halka takip ve alternatif rota seçimi |
| `test_route_unstable.py` | Rota yeniden hesaplanırken dönüş tetiklemesinin bastırılması |
| `test_turn_and_cone_avoid.py` | Keskin L-köşe `TURN` önceliği, sıkışık koridor kaçınması ve `cKDTree` kümelemesi |
| `test_turn_late_gain.py` | Geç tetiklenen kavşak dönüşlerinde yakınlık bazlı direksiyon kazancı |
| `test_uturn_penalty.py` | Sola-dönülmez / bloklu kenarda U dönüşü cezası |

**Testleri çalıştırma:**
```bash
source /opt/ros/jazzy/setup.bash
source ~/sim_deosv2/ros2_ws/install/setup.bash
cd ~/sim_deosv2
pytest -v

# Paket içi testleri tek tek doğrudan python3 ile çalıştırmak için:
for t in ros2_ws/src/araba/scripts/tools/tests/test_*.py; do python3 "$t"; done
```

---

## 5. Kritik Teknik Notlar ve Senkronizasyon Kuralları

1. **GPS Datum ve Spawn Senkronizasyonu (`40.7899, 29.5089`):** `benim_dunyam.sdf`, `saha_dunyasi.sdf`, `sim_deosv2.launch.py` (`DATUM_LAT/LON`), `ekf.yaml`, `final_odom_node.py` ve `missions/*.geojson` dosyalarının tamamı aynı WGS84 datumunu paylaşmalıdır. Varsayılan spawn pozları `benim_dunyam.sdf` için `(45.31, 16.0, 0.10, 1.58)`, `saha_dunyasi.sdf` için `(-38.53, -0.91, 0.10, -0.85)` şeklindedir.
2. **Koordinat ve İşaret Konvansiyonları:**
   - `final_odom_node.py` standart **ENU yaw** (`0°=Doğu`, saat yönü tersi) yayınlar; `mission_planning_node.py` bunu `heading_is_enu_yaw:=true` ile pusulaya (`0°=Kuzey`, saat yönü) çevirir.
   - Planlama `steering_ref` ve füzyon `steer_override` değerleri `[-1, 1]` aralığında **`+` = SAĞA**; ROS `Twist.angular.z` ve `/planning/lateral_offset` ise **`+` = SOLA** konvansiyonundadır.
3. **Simülasyon Saati (`use_sim_time`) ve Başlangıç Gecikmesi:** `sim_deosv2.launch.py` içindeki tüm ROS 2 düğümleri `use_sim_time:=true` ile çalışır. `speed_controller_node` otonom modda `start_delay_s:=10.0` (simülasyon saati), `manuel:=true` modunda `0.0` kullanır.
4. **Render Motoru, Trafik Işığı Eklentisi ve Bellek/Thread Yapılandırması:**
   - `render_engine:=ogre2` (varsayılan) iken `sim_deosv2/models` kaynak yoluna eklenmez ve orijinal `libTrafficLightPlugin.so` (`VisualCmd`) kullanılır; `render_engine:=ogre` (veya `ogre2` dışı) iken `sim_deosv2/models` başa eklenip `libTrafficLightPluginYuv2.so` (`Pose` tabanlı) otomatik devreye girer.
   - `fastdds_shm.xml` (`32 MB` SHM segmenti), otomatik CUDA/TensorRT `LD_LIBRARY_PATH` enjeksiyonu ve koşulsuz BLAS thread sınırları (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) `sim_deosv2.launch.py` tarafından yönetilir.
   - `ros2_ws/src/araba/scripts/onnx/` altındaki model dosyalarının en büyüğü `~46 MB` (`model.onnx`, `smallmodel.pt`) ve `base_link.STL` `~22 MB` boyutundadır.
5. **Lokalizasyon Seçimi:** Varsayılan `localization:=final_odom`'dur. `localization:=ekf` seçeneği `navsat_transform_node`, `ekf_node` ve `lidarfilters.launch.py` hattını çağırır; ancak `kiss-icp` ve `pcl_localization_ros2` paketleri bu klasörde gömülü değildir (ayrıca kurulmaları gerekir) ve simülasyonda `navsat_transform` datum davranışı nedeniyle `final_odom` önerilir.
