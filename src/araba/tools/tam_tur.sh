#!/usr/bin/env bash
# Kayıtlı tam tur: rapor kaydediciyi arka planda başlatır, Gazebo'yu açar,
# Ctrl-C ile kapatınca kaydediciyi düzgün kapatıp dosyaları diske yazdırır.
#
# Kullanım (WSL, çalışma alanı kökünden):
#   bash src/araba/tools/tam_tur.sh <rapor_klasoru> [ek launch argümanları]
# Örnek:
#   bash src/araba/tools/tam_tur.sh /mnt/c/.../sim/rapor/tam_tur_6
#   bash src/araba/tools/tam_tur.sh /tmp/tur rviz:=true
#
# Varsayılan: Gazebo arayüzü açık, şerit penceresi açık, RViz kapalı.
# Çıktılar: <rapor_klasoru>/{launch.log, recorder.log, *.csv, olaylar.log, kararlar.jsonl}

set -m   # iş kontrolü: arka plandaki kaydedici SIGINT'i yok saymasın, temiz kapansın
# NOT: set -u KULLANMA — /opt/ros/jazzy/setup.bash tanımsız değişkenlere dokunuyor.

if [ $# -lt 1 ]; then
    echo "Rapor klasörü ver, ör: bash $0 /mnt/c/.../sim/rapor/tam_tur_6"
    exit 1
fi
R="$1"
shift
WS="$(cd "$(dirname "$0")/../../.." && pwd)"   # src/araba/tools -> çalışma alanı kökü

cd "$WS" || { echo "HATA: çalışma alanı bulunamadı: $WS"; exit 1; }
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash || { echo "HATA: ROS Jazzy ortamı yüklenemedi"; exit 1; }
# shellcheck disable=SC1091
source install/setup.bash || { echo "HATA: install/setup.bash yok — önce colcon build"; exit 1; }

echo "Kod      : $(git -C "$WS" log --oneline -1 2>/dev/null)"
echo "Rapor    : $R"
mkdir -p "$R" || { echo "HATA: rapor klasörü oluşturulamadı: $R"; exit 1; }

python3 -u src/araba/tools/sim_report_recorder.py "$R" > "$R/recorder.log" 2>&1 &
REC_PID=$!

kapat() {
    if kill -0 "$REC_PID" 2>/dev/null; then
        kill -INT "$REC_PID" 2>/dev/null
        wait "$REC_PID" 2>/dev/null
    fi
    echo "Kayıt kapandı: $R"
}
trap kapat EXIT

sleep 2
if ! kill -0 "$REC_PID" 2>/dev/null; then
    echo "HATA: rapor kaydedici başlamadı. recorder.log:"
    cat "$R/recorder.log"
    exit 1
fi
echo "Kaydedici çalışıyor (pid $REC_PID). Gazebo başlatılıyor; bitirmek için Ctrl-C."

PYTHONUNBUFFERED=1 ros2 launch araba gazebo.launch.py \
    headless:=false show_window:=true rviz:=false "$@" 2>&1 | tee "$R/launch.log"
