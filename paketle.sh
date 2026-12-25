#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORMAT="targz"
DRY_RUN=0
OUTPUT_PATH=""

usage() {
  cat <<'EOF'
Kullanım: paketle.sh [seçenekler]

sim_deosv2 ve gerekli ROS 2 araba çalışma alanını başka bir bilgisayara
taşımak için tek bir taşınabilir arşiv (.tar.gz veya .zip) olarak paketler.

Seçenekler:
  -o, --output <yol>  Çıktı arşiv dosya yolu (varsayılan: ../sim_deosv2_portable.tar.gz)
  --zip               .tar.gz yerine .zip arşivi oluştur
  --dry-run           Arşiv oluşturmadan kaynakları ve hedef yolu doğrula
  -h, --help          Bu yardım mesajını göster
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    -o|--output)
      if [ "$#" -lt 2 ]; then
        echo "Hata: $1 seçeneği bir dosya yolu gerektirir." >&2
        exit 1
      fi
      OUTPUT_PATH="$2"
      shift 2
      ;;
    --zip)
      FORMAT="zip"
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Hata: Bilinmeyen seçenek: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [ -z "$OUTPUT_PATH" ]; then
  if [ "$FORMAT" = "zip" ]; then
    OUTPUT_PATH="$SCRIPT_DIR/../sim_deosv2_portable.zip"
  else
    OUTPUT_PATH="$SCRIPT_DIR/../sim_deosv2_portable.tar.gz"
  fi
fi

# Çıktı yolunu mutlak hale getir (üst dizin yoksa yalnızca gerçek çalışmada oluştur).
OUT_DIR="$(dirname "$OUTPUT_PATH")"
OUT_BASE="$(basename "$OUTPUT_PATH")"
if [ "$DRY_RUN" -eq 0 ]; then
  mkdir -p "$OUT_DIR"
  OUTPUT_ABS="$(cd "$OUT_DIR" && pwd)/$OUT_BASE"
elif [ -d "$OUT_DIR" ]; then
  OUTPUT_ABS="$(cd "$OUT_DIR" && pwd)/$OUT_BASE"
else
  OUTPUT_ABS="$OUTPUT_PATH"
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
  echo "Hata: araba paketi çalışma alanı bulunamadı (SIM_DEOSV2_ROS_WS, ./ros2_ws veya ../Entegrasyon/...)." >&2
  exit 1
fi

echo "Paketleme kaynakları:"
echo "  sim_deosv2 : $SCRIPT_DIR"
echo "  ROS 2 WS   : $ROS_WS/src/araba"
if [ -d "$ROS_WS/otonom_projem" ]; then
  echo "  Modeller   : $ROS_WS/otonom_projem"
fi
echo "  Hedef arşiv: $OUTPUT_ABS ($FORMAT)"

if [ "$DRY_RUN" -eq 1 ]; then
  echo ""
  echo "[dry-run] Hariç tutulanlar: ros2_ws (yeniden düzenlenir), __pycache__, *.pyc, .pytest_cache, .agents, plugins/*.so, models/.build_orig_tl, models/traffic_light/build, dist, *.tar.gz, *.zip, .git"
  echo "[dry-run] Doğrulama tamamlandı; arşiv oluşturulmadı."
  exit 0
fi

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT
PKG_ROOT="$STAGE_DIR/sim_deosv2"
mkdir -p "$PKG_ROOT/plugins" "$PKG_ROOT/ros2_ws/src"

echo "[1/3] sim_deosv2 dosyaları hazırlanıyor..."
tar -C "$SCRIPT_DIR" \
  --exclude='./ros2_ws' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache' \
  --exclude='.agents' \
  --exclude='plugins/*.so' \
  --exclude='models/.build_orig_tl' \
  --exclude='models/traffic_light/build' \
  --exclude='./dist' \
  --exclude='*.tar.gz' \
  --exclude='*.zip' \
  -cf - . | tar -C "$PKG_ROOT" -xf -

mkdir -p "$PKG_ROOT/plugins"

echo "[2/3] ROS 2 araba paketi ve modeller kopyalanıyor..."
tar -C "$ROS_WS/src" \
  --exclude='araba/models/traffic_light/build' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  --exclude='.git' \
  -cf - araba | tar -C "$PKG_ROOT/ros2_ws/src" -xf -

if [ -d "$ROS_WS/otonom_projem" ]; then
  tar -C "$ROS_WS" \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='.git' \
    -cf - otonom_projem | tar -C "$PKG_ROOT/ros2_ws" -xf -
fi

# Çalıştırma (+x) izinlerini paket içinde garanti altına al.
for f in wsl_kurulum.sh baslat.sh paketle.sh; do
  if [ -f "$PKG_ROOT/$f" ]; then
    chmod +x "$PKG_ROOT/$f"
  fi
done
chmod +x "$PKG_ROOT"/*.py "$PKG_ROOT/ros2_ws/src/araba/scripts"/*.py 2>/dev/null || true

echo "[3/3] Arşiv oluşturuluyor: $OUTPUT_ABS"
rm -f "$OUTPUT_ABS"
if [ "$FORMAT" = "zip" ]; then
  if command -v zip >/dev/null 2>&1; then
    (cd "$STAGE_DIR" && zip -r -q "$OUTPUT_ABS" sim_deosv2)
  else
    python3 - "$STAGE_DIR" "$OUTPUT_ABS" <<'PY'
import os
import sys
import zipfile

stage_dir, out_path = sys.argv[1], sys.argv[2]
root = os.path.join(stage_dir, "sim_deosv2")
with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for cur, dirs, files in os.walk(root):
        dirs.sort()
        files.sort()
        rel_dir = os.path.relpath(cur, stage_dir)
        if not dirs and not files:
            zi = zipfile.ZipInfo(rel_dir.rstrip("/") + "/")
            zi.external_attr = (0o040755 << 16)
            zf.writestr(zi, b"")
        for name in files:
            full = os.path.join(cur, name)
            rel = os.path.relpath(full, stage_dir)
            st = os.stat(full)
            zi = zipfile.ZipInfo(rel)
            zi.external_attr = ((st.st_mode & 0xFFFF) << 16)
            with open(full, "rb") as fh:
                zf.writestr(zi, fh.read())
PY
  fi
else
  tar -C "$STAGE_DIR" -czf "$OUTPUT_ABS" sim_deosv2
fi

SIZE="$(du -h "$OUTPUT_ABS" | awk '{print $1}')"
echo ""
echo "Paket hazır: $OUTPUT_ABS ($SIZE)"
echo ""
echo "Hedef bilgisayarda kurulum (3 adım):"
if [ "$FORMAT" = "zip" ]; then
  echo "  1) unzip \"$(basename "$OUTPUT_ABS")\""
else
  echo "  1) tar -xzf \"$(basename "$OUTPUT_ABS")\""
fi
echo "  2) cd sim_deosv2 && bash ./wsl_kurulum.sh"
echo "  3) sim_deosv2   (veya: bash ./baslat.sh)"
