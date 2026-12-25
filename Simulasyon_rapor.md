# DEOS Simülasyon Geliştirme Özet Raporu (`yuv2.1` → `sim_deosv2`)

---

## 1. Genel Özet

Ana mimari, sürüş/algı mantığı ve ROS 2 topic yapısı **değiştirilmeden** (tüm önceki sürümler yedek olarak korunarak) simülasyon dört aşamada iyileştirildi: başlangıçtaki **~3 FPS / %82 kamera kayıplı** ve koni bölgesinde kopan yapı; **%0 sensör kayıplı**, **25 wall FPS (~50 sim FPS)** hızında çalışan, koni bölgesinde **%99.4+ süreklilik** sağlayan ve tek tuşla açılan taşınabilir **`sim_deosv2`** başlatıcısına ulaştırıldı.

---

## 2. Görüntü Aktarım Evrimi ve YUV420p (`I420`) Formatına Geçiş

Ubuntu VM içindeki Gazebo kamerasından (`1280×720`) Mac Apple Silicon NPU sunucusuna (`CoreML`) kare aktarımı, ağ yükü ile tespit doğruluğu arasındaki dengeyi bulmak için 4 aşamadan geçerek **YUV420p (`I420`)** standardına oturdu:

| Aşama | Aktarım Formatı (`640×640`) | Kare Boyutu | Temel Sorun / Kazanım |
| --- | --- | --- | --- |
| **İlk NPU Köprüsü** | Ham `float32` tensör | `~5.8 MB` | Yüksek ağ trafiği ve gecikme. |
| **`jpeg_dene`** | Kayıplı JPEG (`q=85`) | `~40–60 KB` | DCT blok artefaktları `cls:0` şerit skorunu `< 0.40` düşürüp tespiti bozdu (`pts=0`); Mac'te `Pillow`/`cv2` gerektirdi. |
| **`jpeg_dene2`** | Kayıpsız BMP *(Bitmap)* | `~1.24 MB` | Sıkıştırmasız ham piksel aktarımıyla şerit doğruluğu kurtarıldı (**IoU = 0.9990**), ancak ağ yükü yüksek kaldı ve dosya başlığı kodlama/çözme gerekti. |
| **`rgb_deneme`** | Ham `RGB uint8` | `1.200 KB` (`1.228.800 B`) | Kodlama/çözme ve Mac tarafında `OpenCV`/`Pillow` bağımlılığı kalktı; boyut hâlâ `1.2 MB`. |
| **`yuv_dene` → `yuv2.3`** | **Saf `YUV420p (I420)`** | **`600 KB` (`614.400 B`)** | **RGB/BMP'nin tam yarısı**, **~`0.05 ms` kodlama**, **sıfır JPEG artefaktı**, Mac'te yalnızca `onnxruntime + numpy` ve `~38 KB` kompakt (`zlib`) dönüş. |

> **Kayıpsız BMP (Bitmap) nedir?** Görüntüyü sıkıştırmadan, her pikselin `R, G, B` değerlerini bir dosya başlığıyla birlikte orijinaliyle birebir saklayan formattır. JPEG gibi veri atmadığı için kenar bozulması oluşmaz (`IoU = 0.9990`), ancak sıkıştırmasız olduğundan boyutu büyüktür (`~1.24 MB`); bu nedenle önce dosya başlığını atan **Saf RGB**'ye, ardından boyutu yarıya indiren **YUV420p (`I420`)** formatına geçilmiştir.

**Neden YUV420p (`I420`) seçildi?**
- **Parlaklık korunur, renk sıkıştırılır:** Şerit ve kenar algılama esasen parlaklık (`Y`) kanalına dayandığından `640×640` tam çözünürlüklü `Y` düzlemi kayıpsız gönderilir; yalnızca `U/V` renk düzlemleri `320×320` (4:2:0) alt örneklenir. Böylece ağ yükü yarıya inerken JPEG bozulması oluşmaz.
- **Sıfır-kopya istemci & yalın sunucu:** VM tarafında ROS `rgb8` görüntüsü doğrudan `cv2.cvtColor(..., COLOR_RGB2YUV_I420)` ile ~`0.05 ms`'de hazırlanıp `sendmsg` ile gönderilir; Mac sunucusu (`mac_npu_yuv_server.py`) `OpenCV`/`Pillow` olmadan saf NumPy (BT.601) ile `NCHW float32` tensöre çevirir. Eski RGB/JPEG sunucularına karşı otomatik fallback (`NPU-YUV-FB`) korunur.
- **GPU sürümüyle uyumluluk (`sim_deosv2`):** WSL2 + NVIDIA GPU bilgisayarlarda çıkarım ağa çıkmadan doğrudan **süreç içi (`in-process`) TensorRT FP16 → CUDA** ile yapılır; `npu_host:=<IP>` verildiğinde YUV420p uzak NPU yolu geriye dönük çalışmayı sürdürür.

---

## 3. Sürüm Gelişim Tablosu

| Aşama | Gazebo RTF | Kamera / LiDAR Kayıp | Şerit Takip (`center_pts`) | Koni Bölgesi (`engel_koni_1..3`) | `pytest` |
| --- | --- | --- | --- | --- | --- |
| **Başlangıç** | `0.494–0.500` | `%82` / `%46` | `3.1–3.5 wall Hz` (`6–7 sim Hz`) | Kararma (~`15 sim sn`), `LANE→PLAN` | `37/37` |
| **`yuv2.1`** | `0.494` | **`%0` / `%0`** | **`19.6 wall Hz`** (`~40 sim Hz`) | — | `49/49` |
| **`yuv2.2`** | `0.492–0.497` | **`%0` / `%0`** | `19.5–19.9 wall Hz` (`~40 sim Hz`) | **`%99.25–99.48`** (eski kör nokta **`%100`**), **`0` çarpma** | `55/55` |
| **`yuv2.3`** | **`0.4995–0.500`** | **`%0` / `%0`** | **`24.67–25.00 wall Hz`** (`~50 sim Hz`) | **`%99.29–99.55`**, **`0` çarpma** | `60/60` |
| **`sim_deosv2`** | Otomatik (`0.5x` / `1.0x`) | `%0` / `%0` | WSL2 NVIDIA GPU (TRT/CUDA) + tek tuş başlatıcı | Korundu | **`133/133`** (`101` + `32` `ros2_ws`) |

---

## 4. Sürüm Bazlı Temel İyileştirmeler

### `yuv2.1` — İletişim Kaybını Sıfırlama ve 20 FPS
- **FastDDS SHM:** Varsayılan `512 KB` sınırından `16 MB`'a (`fastdds_shm.xml`) çıkarılarak `%82` kamera ve `%46` LiDAR paket düşüşleri tamamen sıfırlandı.
- **Gazebo / URDF:** Kamera hızı `30 → 40 sim Hz` yapıldı; yapay kamera gürültüsü ve güneş gölgesi (`cast_shadows`) kapatıldı.
- **Şerit Pipeline'ı:** Tüm `1280×720` ekranı (gökyüzü ve kenarlar dahil) taramak yerine **yalnızca şeritlerin bulunduğu alt yol bandı (ROI)** işlenip boyandı; sonuçlar birebir aynı kalırken işlem süresi ~9 kat hızlandı (`22.66 ms → 2.58 ms` medyan CPU). Ayrıca sıfır-kopya `rgb8 → YUV_I420` ve 3 aşamalı asenkron akış eklendi (`0` CPU düşüşü).

### `yuv2.2` — Koni Bölgesi Şerit Takip Düzeltmesi
- **Yan Şeridin Kendi Şeridimizi Silmesi Düzeltildi (Sınıf Bazlı `xyxy` NMS):** Eski kutu eleme hatası yüzünden yan şerit (`cls:1`) konilerin orada kendi ana şeridimizle (`cls:0`) örtüştüğünde ana şeridi yanlışlıkla siliyordu. Doğru `xyxy` koordinatlarıyla her sınıf yalnızca kendi içinde elenecek şekilde düzeltildi (`lane_test_yuv_node.py`, `mac_npu_yuv_server.py`).
- **Konilerde Yedek Şerit Kurtarma (Koşullu Beyaz Çizgi Yedeği):** Turuncu koniler yolu kapattığında yapay zekâ şeridi kaçırırsa (`< 5` nokta) **ve** yolda turuncu koni görülüyorsa, yol kenarındaki beyaz çizgilerden şeridi bulan yedek mekanizma devreye girer. Normal yolda hiç çalışmadığı için sistemi yavaşlatmaz (`0 ms` yük).
- **Sonuç:** Araç iki tam test koşusunda konilerin yanından geçerken şerit takibinden hiç kopmadı (`0` mod düşüşü), hiçbir koniye çarpmadı (`0` temas) ve 8 dakikalık (`260 m`) parkur denetiminde ilk viraj, 3 koni, `durak_1/2`, döner kavşak ve tüneli hatasız geçti.

### `yuv2.3` — 25 Wall FPS (~50 Sim FPS) Optimizasyonu
- **Kamera & Fizik:** Kamera `40 → 50 sim Hz`, fizik `125 Hz → 50 Hz` (`max_step_size: 0.01`) yapılarak ROS düğümlerindeki `/clock` CPU yükü yarıya yakın azaltıldı; FastDDS SHM `32 MB`'a çıkarıldı.
- **2-Worker NPU & Hafif GUI:** `npu_workers=2` sıralı pipeline (`seq` korumalı), hafif `640×480` 6 eklentili Gazebo GUI (`gz_gui_light.config`), `ui_max_fps=12.0` (topic'ler tam `25 Hz`) ve sıfır-kopya `np.frombuffer` eklendi.
- **Sonuç:** Penceresiz modda kesintisiz **`24.99 Hz` (%100 1:1)**, çift pencerede ilk 2 dk **`24.67–24.95 Hz`**.

### `sim_deosv2` — NVIDIA GPU Geçişi, Terminal Başlatıcı, `yuv2.3.1` Optimizasyonları ve Taşınabilirlik
- **NVIDIA GPU Geçişi (`yuv2.3` → `sim_deosv2`):**
  - **Ortak GPU Oturum Yardımcısı (`gpu_session.py`):** `TensorrtExecutionProvider` (FP16 + `~/.cache/deos_trt/<model>` önbelleği) → `CUDAExecutionProvider` → `CPUExecutionProvider` sırasıyla süreç içi (`in-process`) ONNX Runtime oturumu açar; 3 karelik warmup sırasında TensorRT motoru derlenirken hata oluşursa temizce CUDA/CPU'ya düşer ve GPU kullanılmıyorsa `⚠ GPU KULLANILMIYOR` uyarısı basar.
  - **Tam Hız Tespit (`camera_perception_yuv_node.py`):** Yerel modda sabit CPU yerine `gpu_session.py` kullanır (`gpu_provider`, `trt_fp16` parametreleri), C-contiguous `float32` tensör üretir ve HUD üzerinde `[GPU:TRT]` / `[GPU:CUDA]` / `[CPU]` rozeti gösterir.
  - **Şerit Segmentasyonu (`lane_test_yuv_node.py`):** `gpu_session.py` üzerinden TensorRT FP16 → CUDA → CPU desteği, `preprocess(..., input_encoding=...)` ile gereksiz `RGB↔BGR` dönüşümünü atlayan yerel hızlı yol ve sigmoid taşma koruması (`np.clip(-88, 88)`) eklendi (`_backend_label()` `[GPU:TRT]` / `[GPU:CUDA]` / `[CPU]` döner). `cv2.setNumThreads(1)` ve 2×-adımlı koni ön-kontrollü beyaz çizgi kurtarma korunur.
  - **Launch ve GUI Yapılandırması (`sim_deosv2.launch.py`, `gz_gui_light.config`):** Varsayılan tespit sıklığı `det_every_n:=1` (her karede tam hız) yapıldı; yeni argümanlar (`gpu_provider`, `trt_fp16`, `det_every_n`, `wsl_nvidia_adapter`, `real_time_factor` [`auto` → `low_spec:=false`: `0.5 / 50 Hz`, `low_spec:=true`: `0.35 / 35 Hz`, ör. `1.0` → `1.0 / 100 Hz`], `show_det_window`, `show_dashboard`) eklendi. `LD_LIBRARY_PATH` içine `~/.local/lib/pythonX.Y/site-packages` ve sistem `site-packages` altındaki `nvidia/*/lib`, `tensorrt_libs` ve `tensorrt_cu12_libs` dizinleri eklenir. `gz_gui_light.config` varsayılan motoru `ogre2` olarak güncellendi (`render_engine:=ogre` CLI bayrağı bunu geçersiz kılar).
  - **Otomatik Trafik Işığı Eklentisi Seçimi:** `render_engine:=ogre2` (varsayılan) iken `sim_deosv2/models` kaynak yoluna eklenmez ve orijinal `araba` trafik ışığı modeli (`libTrafficLightPlugin.so`, `VisualCmd`) kullanılır; `render_engine:=ogre` (veya `ogre2` dışı bir motor) verildiğinde `sim_deosv2/models` başa eklenip `libTrafficLightPluginYuv2.so` (`Pose` tabanlı) otomatik devreye girer.
  - **Uzak NPU Geriye Dönük Uyumluluk & Opsiyonel Tkinter:** `npu_host:=<IP>` verildiğinde uzak YUV NPU yolu (`min_infer_interval_s:=0.25`, `npu_workers=2`) çalışmayı sürdürür; `mac_npu_yuv_server.py` CoreML `MLComputeUnits` eşlemesi ve aday hata loglaması güncellendi. `perception_pipeline_node.py` içinde Tkinter importu opsiyonel yapıldı (`python3-tk` olmayan minimal WSL2 ortamlarında `show_dashboard:=false` ile çökmeden çalışır).
- **Entegre `yuv2.3.1` Performans ve Hata Düzeltmeleri:**
  - **LiDAR Sıfır-Kopya Açma & Tek Geçişli Filtre (`lidar_obstacle_node.py`):** `bytes(msg.data)` kopyası kaldırıldı; sıfır-kopya `float32` / yapılandırılmış dtype görünümü ve tek geçişli koridor+direk kutu ön-filtresi eklendi. Küme başına dünya konumu bir kez hesaplanıp `_road_vote`, `_column_vote`, `_log_cluster` ve `_remember_obstacle` arasında paylaşılır; `_log_cluster` (`self._seg_a is None`) ve `_camera_vote` (`cam_h > 0`) korumaları eklendi.
  - **Şerit Maskesi DDS Küçültme & Ölü Kod Temizliği (`lane_test_yuv_node.py`, `yuv_npu_client.py`):** `/perception/lane_mask` varsayılan `lane_mask_step:=4` ile `320×180` (`~57.6 KB`, **16× daha küçük**) ve `KEEP_LAST(2)` `RELIABLE` QoS ile doğrudan `Image()` olarak yayınlanır (`lidar_obstacle_node._camera_vote` otomatik ölçekler). Kullanılmayan `fit_lane_curve` / `select_best_masks` ve sabitleri kaldırıldı; `keep_bottom_component`, `extract_center_points`, `draw_results` (bounding-rect), `fallback_lane_mask_from_markings` (örneklenmiş satırlar) ve `resize_proto_mask_band` (`<= 127` hızlı çıkış) hızlandırıldı. 2-worker fallback uyanma (`notify_all`), iş parçacığı güvenli `srv_parts` tanı logu ve `_decode_raw_det` gerçek `xyxy` NMS eklendi.
  - **Nesne Tespit Düzeltmeleri (`camera_perception_yuv_node.py`):** `depth=1` `BEST_EFFORT` kamera QoS'i, gerçek `xyxy` `_nms_xyxy`, yerel `np.random.default_rng(42)`, hata sonrası doğru `_remote_retry_after` zamanı ve çift `close()` koruması eklendi.
  - **Planlama & Pipeline Optimizasyonları (`mission_planning_node.py`, `perception_pipeline_node.py`, `geo_utils.py`):** `wgs84_meters_per_deg` önbelleklemesi ve `haversine_m` domain koruması; `mission_planning_node`'da `heading_source` / `_graph_by_id` / `_is_junction` / dönüş yayı segment önbelleklemesi, tekil `nearest_node_id` çağrısı, `final_odom` iken gereksiz `/imu/data` aboneliğinin kapatılması ve `_tick_timeout` tazelik düzeltmesi; `perception_pipeline_node`'da tembel GUI importları (`tkinter`/`PIL`/`cv2`/`CvBridge`, eksik `python3-tk` dostu hatası korunarak), tabela panel render önbelleği ve `"[]"` JSON hızlı yolu.
  - **Mac NPU Sunucu Optimizasyonları (`mac_npu_yuv_server.py`):** CoreML `MLComputeUnits` eşlemesi korunarak LUT + yarım çözünürlüklü chroma ile hızlı `_i420_to_nchw_f32`, `sendmsg` scatter-gather, `1 MiB` soket tamponları ve `memoryview` `zlib.compress` eklendi.
  - **Koşulsuz BLAS Thread Sınırı (`sim_deosv2.launch.py`):** `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` koşulsuz olarak uygulanır.
- **`sim_deosv2` Başlatıcı (`sim_deosv2_launcher.py` / `baslat.sh`):** Harici kütüphanesiz (`stdlib-only`), tek tuşla çalışan terminal arayüzü. Her modda tüm otonom sistemler arka planda çalışır; **`1`–`4`** tuşları yalnızca açılacak pencereleri seçer:
  - **`1` Sadece Gazebo** · **`2` Gazebo + Şerit Takip** · **`3` Gazebo + Şerit + RViz2** · **`4` Tam Görünüm (+ Tabela/Işık + RViz2)**
- **Otomatik Donanım & Güvenlik:** WSL2 + NVIDIA GPU tespitinde `render_engine:=ogre2` ve `wsl_nvidia_adapter:=true` otomatik açılır (NVIDIA yoksa `ogre`). Menüden `[e]` motor, `[g]` GPU sağlayıcı, `[f]` RTF, `[d]` dashboard tek tuşla değiştirilir.
- **Taşınabilirlik:** `install/local_setup.bash` ile `sim2_ws` çakışması engellendi; ELF eklenti mimarisi (`x86_64`/`aarch64`) ve kırık symlink kontrolü eklendi. `paketle.sh` (`.tar.gz` / `--zip`) derleme artıklarını ve yabancı `.so` dosyalarını dışlayarak tek arşiv üretir; `wsl_kurulum.sh` hedef PC'de `sim_deosv2` komutunu otomatik kurar.

---

## 5. Hızlı Kullanım ve Başka Bilgisayara Taşıma

```bash
# İlk kurulum (hedef PC'de bir kez)
cd ~/sim_deosv2 && bash ./wsl_kurulum.sh

# Günlük başlatma
sim_deosv2               # İnteraktif menü (1-4 tek tuş seçim)
sim_deosv2 1             # 1..4 doğrudan mod başlatma
sim_deosv2 --check       # ROS 2, workspace, eklenti ve ORT/NumPy kontrolü

# Başka bilgisayara taşıma (3 adım)
bash ~/sim_deosv2/paketle.sh   # veya --zip -> ../sim_deosv2_portable.tar.gz
tar -xzf sim_deosv2_portable.tar.gz
cd sim_deosv2 && bash ./wsl_kurulum.sh && sim_deosv2
```

---

## 6. Doğrulama ve Bilinen Notlar

- **Testler:** `sim_deosv2` üzerinde **`133 / 133 pytest` geçti** (`9.13s`: `101` üst düzey + `32` paket içi `ros2_ws` testi), kabuk betikleri `bash -n` ile doğrulandı, `sim_deosv2 --check` (ortam tanısı) ve `1..4 --dry-run` hatasız çalıştı.
- **Mac-Host Termal Notu (`yuv2.3`):** Çift pencere açıkken ~2 dk sonra Mac termal sınırı nedeniyle şerit akışı `22.4 Hz` platosuna oturur; uzun koşularda kesintisiz `25.00 Hz` için penceresiz mod (`headless:=true show_window:=false`) kullanılabilir.
- **Açık Gözlemler:** `yuv2.2` 8 dk koşusunda `traffic_light_3`'te araç kırmızı ışıkta durunca direğin kamera açısından çıkması sebebiyle kırmızı kilit zaman aşımı (`44.9 sim sn`) gözlendi. Gerçek WSL2 + NVIDIA GPU GUI sürüş doğrulaması hedef PC üzerinde `sim_deosv2 1`–`4` ile yapılmalıdır.
