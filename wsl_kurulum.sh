#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKIP_PIP=0
if [ "${1:-}" = "--skip-pip" ]; then
  SKIP_PIP=1
fi

MISSING_PKGS=()
for pkg in \
  ros-jazzy-robot-state-publisher \
  ros-jazzy-ros-gz \
  ros-jazzy-xacro \
  ros-jazzy-cv-bridge \
  ros-jazzy-robot-localization \
  ros-jazzy-pcl-ros \
  ros-jazzy-pcl-conversions \
  cmake \
  build-essential \
  python3-colcon-common-extensions; do
  if ! dpkg -s "$pkg" >/dev/null 2>&1; then
    MISSING_PKGS+=("$pkg")
  fi
done

if ! dpkg -s ros-jazzy-gz-sim-vendor >/dev/null 2>&1 && ! dpkg -s libgz-sim8-dev >/dev/null 2>&1; then
  if [[ ! " ${MISSING_PKGS[*]} " =~ " ros-jazzy-ros-gz " ]]; then
    MISSING_PKGS+=(ros-jazzy-gz-sim-vendor)
  fi
fi

if [ "$SKIP_PIP" -eq 0 ] && ! python3 -m pip --version >/dev/null 2>&1; then
  MISSING_PKGS+=(python3-pip)
fi

if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
  echo "Hata: Eksik sistem/ROS 2 paketleri var. Önce şu komutu çalıştırın:" >&2
  echo "  sudo apt update && sudo apt install -y ${MISSING_PKGS[*]}" >&2
  exit 1
fi

if [ ! -f /opt/ros/jazzy/setup.bash ]; then
  echo "Hata: /opt/ros/jazzy/setup.bash bulunamadı. Önce ROS 2 Jazzy kurun." >&2
  exit 1
fi

ROS_WS=""
for cand in \
  "${SIM_DEOSV2_ROS_WS:-}" \
  "${YUV_ROS_WS:-}" \
  "$SCRIPT_DIR/ros2_ws" \
  "$SCRIPT_DIR/../Entegrasyon/simulation_architecture-1_yuv23/simulation_architecture-main-arch" \
  "$SCRIPT_DIR/../Entegrasyon/simulation_architecture-1/simulation_architecture-main-arch"; do
  if [ -n "$cand" ] && [ -d "$cand/src/araba" ]; then
    ROS_WS="$(cd "$cand" && pwd)"
    break
  fi
done

if [ -z "$ROS_WS" ]; then
  echo "Hata: araba paketi çalışma alanı bulunamadı (./ros2_ws veya SIM_DEOSV2_ROS_WS)." >&2
  exit 1
fi

# Windows ZIP sonrası kaybolabilen çalıştırma (+x) izinlerini geri yükle.
for f in wsl_kurulum.sh baslat.sh paketle.sh; do
  if [ -f "$SCRIPT_DIR/$f" ]; then
    chmod +x "$SCRIPT_DIR/$f"
  fi
done
chmod +x "$SCRIPT_DIR"/*.py "$ROS_WS"/src/araba/scripts/*.py

# ROS 2 setup betikleri unset değişkenlere dokunabildiği için set -u kullanmıyoruz.
source /opt/ros/jazzy/setup.bash

echo "[1/4] ROS 2 araba paketi derleniyor ($ROS_WS)..."
cd "$ROS_WS"
rm -rf build install log
colcon build --symlink-install --packages-select araba

echo "[2/4] Trafik ışığı Gazebo eklentileri derleniyor (ogre2 + ogre)..."
cd "$SCRIPT_DIR"
mkdir -p plugins "$HOME/.gz/sim/plugins"
rm -rf models/.build_orig_tl models/traffic_light/build \
  plugins/libTrafficLightPlugin.so plugins/libTrafficLightPluginYuv2.so

# ogre2 için orijinal VisualCmd eklentisi (libTrafficLightPlugin.so)
cmake -S "$ROS_WS/src/araba/models/traffic_light" -B models/.build_orig_tl -DCMAKE_BUILD_TYPE=Release
cmake --build models/.build_orig_tl -j"$(nproc)"
cp models/.build_orig_tl/libTrafficLightPlugin.so plugins/
cp models/.build_orig_tl/libTrafficLightPlugin.so "$HOME/.gz/sim/plugins/"
rm -rf models/.build_orig_tl

# ogre (Ogre 1) yedek modu için Pose tabanlı eklenti (libTrafficLightPluginYuv2.so)
cmake -S models/traffic_light -B models/traffic_light/build -DCMAKE_BUILD_TYPE=Release
cmake --build models/traffic_light/build -j"$(nproc)"
cp models/traffic_light/build/libTrafficLightPluginYuv2.so plugins/
rm -rf models/traffic_light/build

if command -v file >/dev/null 2>&1; then
  file plugins/libTrafficLightPlugin.so plugins/libTrafficLightPluginYuv2.so
fi

if [ "$SKIP_PIP" -eq 0 ]; then
  ARCH="$(uname -m)"
  if [ "$ARCH" = "x86_64" ]; then
    echo "[3/4] NVIDIA GPU Python paketleri kuruluyor (onnxruntime-gpu, numpy<2, tensorrt-cu12)..."
    python3 -m pip uninstall -y onnxruntime || true
    python3 -m pip install --user --break-system-packages "onnxruntime-gpu[cuda,cudnn]>=1.20" "numpy<2"
    python3 -m pip install --user --break-system-packages tensorrt-cu12
    python3 -c "import onnxruntime as o; getattr(o, 'preload_dlls', lambda: None)(); print('ORT:', o.__version__, o.get_available_providers())"
  else
    echo "[3/4] Mimari '$ARCH' (x86_64 değil); CUDA/TensorRT pip kurulumu atlandı."
  fi
else
  echo "[3/4] --skip-pip verildi; Python paket kurulumu atlandı."
fi

if [ -f "$SCRIPT_DIR/sim_deosv2_launcher.py" ]; then
  echo "[4/4] Global 'sim_deosv2' başlatıcı komutu kuruluyor..."
  python3 "$SCRIPT_DIR/sim_deosv2_launcher.py" --install-cmd
fi

echo ""
echo "Kurulum tamamlandı. Başlatmak için:"
echo "  sim_deosv2                      (global menü; yeni terminalde veya 'source ~/.bashrc' sonrası)"
echo "  bash \"$SCRIPT_DIR/baslat.sh\"   (klasör içi başlatıcı)"
echo ""
echo "Veya manuel komutla:"
echo "  source /opt/ros/jazzy/setup.bash"
echo "  source \"$ROS_WS/install/setup.bash\""
echo "  ros2 launch \"$SCRIPT_DIR/sim_deosv2.launch.py\" render_engine:=ogre2 low_spec:=false show_window:=true"
