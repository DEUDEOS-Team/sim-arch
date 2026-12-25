# `sim_deosv2` — Windows WSL2 (NVIDIA GPU) Başlatma Komutları

## Arkadaş PC'sinde Sıfırdan Kurulum

1. `sim_deosv2` klasörünü kalıcı bir dizine (ör. `~/sim_deosv2`) taşıyın.
2. İlk kurulumu çalıştırın (`x86_64` yeniden derleme, GPU Python paketleri ve global `sim_deosv2` komutu):

```bash
cd ~/sim_deosv2
bash ./wsl_kurulum.sh
# Python paketleri zaten kuruluysa:
# bash ./wsl_kurulum.sh --skip-pip
```

3. Kurulum bittiğinde **yeni bir terminal açın** (veya `source ~/.bashrc` çalıştırın) ve `sim_deosv2` yazarak başlatın.

## Hızlı Terminal Başlatıcı (`sim_deosv2` / `baslat.sh`)

Tüm otonom sistemler her modda arka planda çalışır; `1`–`4` modları hangi pencerelerin açılacağını belirler:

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

Menüde WSL2 + NVIDIA GPU bilgisayarlarda `render_engine:=ogre2` ve `wsl_nvidia_adapter:=true` otomatik uygulanır (NVIDIA yoksa `ogre` seçilir). Tek tuşla değiştirilebilen ayarlar:
`[e]` Render Motoru (`auto`/`ogre2`/`ogre`), `[g]` GPU Sağlayıcı (`auto`/`cuda`/`cpu`), `[f]` RTF (`auto`/`1.0`), `[d]` Algılama Dashboard.

Ek argüman geçebilirsiniz: `sim_deosv2 3 det_every_n:=2 show_dashboard:=true`

## Başka Bilgisayara Taşıma (`paketle.sh`)

```bash
cd ~/sim_deosv2
bash ./paketle.sh          # ../sim_deosv2_portable.tar.gz oluşturur
# veya ZIP için: bash ./paketle.sh --zip
```

Hedef bilgisayarda:

```bash
tar -xzf sim_deosv2_portable.tar.gz
cd sim_deosv2 && bash ./wsl_kurulum.sh
sim_deosv2
```

## Manuel Günlük Başlatma

```bash
# ROS 2 ortamını yükle
source /opt/ros/jazzy/setup.bash
source ~/sim_deosv2/ros2_ws/install/setup.bash

# Tam performans (ogre2 -> orijinal libTrafficLightPlugin.so, TensorRT FP16 / CUDA, det_every_n=1)
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre2 low_spec:=false show_window:=true
```

```bash
# Ogre 1 ile başlatma (otomatik libTrafficLightPluginYuv2.so kullanılır)
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre low_spec:=false show_window:=true
```

```bash
# Çift GPU'lu dizüstü (NVIDIA adaptörünü zorla)
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre2 low_spec:=false show_window:=true wsl_nvidia_adapter:=true
```

```bash
# TensorRT derlemesini beklemeden doğrudan CUDA ile başlatma
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre2 low_spec:=false show_window:=true gpu_provider:=cuda
```

```bash
# Gerçek zaman hızını 1.0x olarak çalıştırma (NVIDIA GPU ile)
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre2 low_spec:=false show_window:=true real_time_factor:=1.0
```

```bash
# Tespit sıklığını yarıya indirerek çalıştırma (50 sim Hz kamerada 25 sim Hz tespit)
ros2 launch ~/sim_deosv2/sim_deosv2.launch.py \
  render_engine:=ogre2 low_spec:=false show_window:=true det_every_n:=2
```
