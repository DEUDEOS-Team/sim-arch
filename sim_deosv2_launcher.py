#!/usr/bin/env python3
"""sim_deosv2 için taşınabilir terminal başlatıcı arayüzü (stdlib-only)."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import select
import shlex
import struct
import subprocess
import sys
import termios
import tty
from typing import Any


@dataclass(frozen=True)
class ModeSpec:
    key: str
    name: str
    short_desc: str
    show_window: bool
    show_det_window: bool
    rviz: bool


MODES: tuple[ModeSpec, ...] = (
    ModeSpec(
        key="1",
        name="Sadece Gazebo",
        short_desc="Yalnızca Gazebo penceresi (tüm sistemler arka planda)",
        show_window=False,
        show_det_window=False,
        rviz=False,
    ),
    ModeSpec(
        key="2",
        name="Gazebo + Şerit Takip",
        short_desc="Gazebo + Şerit Tespit penceresi",
        show_window=True,
        show_det_window=False,
        rviz=False,
    ),
    ModeSpec(
        key="3",
        name="Gazebo + Şerit + RViz2",
        short_desc="Gazebo + Şerit Tespit + RViz2",
        show_window=True,
        show_det_window=False,
        rviz=True,
    ),
    ModeSpec(
        key="4",
        name="Tam Görünüm",
        short_desc="Gazebo + Şerit + Tabela/Işık + RViz2",
        show_window=True,
        show_det_window=True,
        rviz=True,
    ),
)

MODES_BY_KEY: dict[str, ModeSpec] = {m.key: m for m in MODES}

RENDER_ENGINE_CHOICES: tuple[str, ...] = ("auto", "ogre2", "ogre")
GPU_PROVIDER_CHOICES: tuple[str, ...] = ("auto", "cuda", "cpu")
RTF_CHOICES: tuple[str, ...] = ("auto", "1.0")

DEFAULT_CONFIG: dict[str, Any] = {
    "render_engine": "auto",        # "auto" | "ogre2" | "ogre"
    "gpu_provider": "auto",         # "auto" | "cuda" | "cpu"
    "real_time_factor": "auto",     # "auto" | "1.0"
    "show_dashboard": False,
}

_ENUM_CHOICES: dict[str, tuple[str, ...]] = {
    "render_engine": RENDER_ENGINE_CHOICES,
    "gpu_provider": GPU_PROVIDER_CHOICES,
    "real_time_factor": RTF_CHOICES,
}

_ELF_MACHINES: dict[int, str] = {
    3: "x86",
    40: "arm",
    62: "x86_64",
    183: "aarch64",
}

_PLUGIN_FILES: dict[str, str] = {
    "ogre2": "libTrafficLightPlugin.so",
    "ogre": "libTrafficLightPluginYuv2.so",
}


@dataclass(frozen=True)
class WorkspaceStatus:
    path: Path | None
    has_src: bool
    setup_script: Path | None
    is_built: bool
    broken_symlinks: bool
    reason: str


@dataclass(frozen=True)
class PluginStatus:
    engine: str
    path: Path
    exists: bool
    arch: str | None
    ok: bool
    message: str


@dataclass(frozen=True)
class SystemInfo:
    host_arch: str
    is_wsl: bool
    gpu_name: str | None


def get_sim_dir() -> Path:
    return Path(__file__).resolve().parent


def normalize_host_arch(machine: str | None = None) -> str:
    raw = (machine if machine is not None else platform.machine()).strip().lower()
    if raw in ("amd64", "x86_64"):
        return "x86_64"
    if raw in ("arm64", "aarch64"):
        return "aarch64"
    return raw


def resolve_render_engine(configured: str, sys_info: SystemInfo) -> str:
    val = (configured or "auto").strip().lower()
    if val in ("ogre2", "ogre"):
        return val
    return "ogre2" if sys_info.gpu_name is not None else "ogre"


def has_nvidia_gpu(sys_info: SystemInfo) -> bool:
    return bool(sys_info.gpu_name and "nvidia" in sys_info.gpu_name.lower())


def should_use_wsl_nvidia_adapter(sys_info: SystemInfo) -> bool:
    return sys_info.is_wsl and has_nvidia_gpu(sys_info)


def _cycle_choice(current: str, choices: Sequence[str]) -> str:
    if current in choices:
        idx = choices.index(current)
        return choices[(idx + 1) % len(choices)]
    return choices[0]


def read_elf_arch(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        with path.open("rb") as fh:
            header = fh.read(20)
    except OSError:
        return None
    if len(header) < 20 or header[:4] != b"\x7fELF":
        return "invalid"
    ei_data = header[5]
    if ei_data == 1:
        endian = "<"
    elif ei_data == 2:
        endian = ">"
    else:
        return "invalid"
    e_machine = struct.unpack_from(f"{endian}H", header, 18)[0]
    return _ELF_MACHINES.get(e_machine, f"unknown({e_machine})")


def find_ros_setup(
    ros_root: Path = Path("/opt/ros"),
    env: Mapping[str, str] | None = None,
) -> Path | None:
    environ = os.environ if env is None else env
    distro = environ.get("ROS_DISTRO", "").strip()
    if distro:
        cand = ros_root / distro / "setup.bash"
        if cand.is_file():
            return cand
    jazzy = ros_root / "jazzy" / "setup.bash"
    if jazzy.is_file():
        return jazzy
    if ros_root.is_dir():
        for cand in sorted(ros_root.glob("*/setup.bash"), reverse=True):
            if cand.is_file():
                return cand
    return None


def _inspect_workspace(ws_path: Path) -> WorkspaceStatus:
    has_src = (ws_path / "src" / "araba").is_dir()
    local_setup = ws_path / "install" / "local_setup.bash"
    full_setup = ws_path / "install" / "setup.bash"
    setup_script: Path | None = None
    if local_setup.is_file() or local_setup.is_symlink():
        setup_script = local_setup
    elif full_setup.is_file() or full_setup.is_symlink():
        setup_script = full_setup

    araba_share = ws_path / "install" / "araba" / "share" / "araba"
    broken_symlinks = False
    for check_path in (setup_script, araba_share, araba_share / "local_setup.bash"):
        if check_path is not None and check_path.is_symlink() and not check_path.exists():
            broken_symlinks = True
            break

    if broken_symlinks:
        return WorkspaceStatus(
            path=ws_path,
            has_src=has_src,
            setup_script=setup_script,
            is_built=False,
            broken_symlinks=True,
            reason="Kırık symlink tespit edildi (başka bilgisayardan kopyalanmış olabilir, yeniden derleyin).",
        )

    if setup_script is not None and setup_script.is_file() and araba_share.is_dir():
        return WorkspaceStatus(
            path=ws_path,
            has_src=has_src,
            setup_script=setup_script,
            is_built=True,
            broken_symlinks=False,
            reason="Hazır",
        )

    if has_src:
        return WorkspaceStatus(
            path=ws_path,
            has_src=True,
            setup_script=None,
            is_built=False,
            broken_symlinks=False,
            reason="Workspace derlenmemiş (install/araba eksik).",
        )

    return WorkspaceStatus(
        path=ws_path,
        has_src=False,
        setup_script=setup_script,
        is_built=False,
        broken_symlinks=False,
        reason="araba paketi kaynak veya derleme dizini bulunamadı.",
    )


def find_ros_workspace(
    sim_dir: Path,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
) -> WorkspaceStatus:
    environ = os.environ if env is None else env
    home = Path.home() if home_dir is None else home_dir

    candidates: list[Path] = []
    override = (environ.get("SIM_DEOSV2_ROS_WS", "") or environ.get("YUV_ROS_WS", "")).strip()
    if override:
        candidates.append(Path(override).expanduser())

    candidates.extend(
        [
            sim_dir / "ros2_ws",
            sim_dir.parent
            / "Entegrasyon"
            / "simulation_architecture-1_yuv23"
            / "simulation_architecture-main-arch",
            sim_dir.parent
            / "Entegrasyon"
            / "simulation_architecture-1"
            / "simulation_architecture-main-arch",
            home
            / "Simulasyon_denemeleri"
            / "Entegrasyon"
            / "simulation_architecture-1_yuv23"
            / "simulation_architecture-main-arch",
            home
            / "Simulasyon_denemeleri"
            / "Entegrasyon"
            / "simulation_architecture-1"
            / "simulation_architecture-main-arch",
        ]
    )

    seen: set[Path] = set()
    first_src_only: WorkspaceStatus | None = None
    for raw in candidates:
        cand = raw.resolve(strict=False)
        if cand in seen or not cand.is_dir():
            continue
        seen.add(cand)
        if not ((cand / "src" / "araba").is_dir() or (cand / "install" / "araba").exists()):
            continue
        status = _inspect_workspace(cand)
        if status.is_built:
            return status
        if first_src_only is None:
            first_src_only = status

    if first_src_only is not None:
        return first_src_only

    # Yalnızca yukarıdaki 1-6 adaylarından hiçbiri bulunamazsa AMENT_PREFIX_PATH tara.
    ament = environ.get("AMENT_PREFIX_PATH", "")
    for entry in ament.split(":"):
        if not entry:
            continue
        prefix = Path(entry)
        if (prefix / "share" / "araba" / "package.xml").is_file():
            ws_root = prefix.parent.parent if prefix.parent.name == "install" else prefix.parent
            if ws_root.is_dir():
                return _inspect_workspace(ws_root)

    return WorkspaceStatus(
        path=None,
        has_src=False,
        setup_script=None,
        is_built=False,
        broken_symlinks=False,
        reason="araba paketi çalışma alanı bulunamadı (./ros2_ws veya SIM_DEOSV2_ROS_WS ayarlayın).",
    )


def check_plugins(sim_dir: Path, host_arch: str | None = None) -> dict[str, PluginStatus]:
    target_arch = normalize_host_arch(host_arch)
    results: dict[str, PluginStatus] = {}
    for engine, filename in _PLUGIN_FILES.items():
        path = sim_dir / "plugins" / filename
        if not path.is_file():
            results[engine] = PluginStatus(
                engine=engine,
                path=path,
                exists=False,
                arch=None,
                ok=False,
                message="EKSİK",
            )
            continue
        arch = read_elf_arch(path)
        if arch == target_arch:
            results[engine] = PluginStatus(
                engine=engine,
                path=path,
                exists=True,
                arch=arch,
                ok=True,
                message=f"OK ({arch})",
            )
        else:
            results[engine] = PluginStatus(
                engine=engine,
                path=path,
                exists=True,
                arch=arch,
                ok=False,
                message=f"UYUMSUZ ({arch} != {target_arch})",
            )
    return results


def detect_system_info() -> SystemInfo:
    host_arch = normalize_host_arch()
    is_wsl = bool(os.environ.get("WSL_DISTRO_NAME"))
    if not is_wsl:
        try:
            is_wsl = "microsoft" in Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            is_wsl = False

    gpu_name: str | None = None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if proc.returncode == 0:
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if lines:
                gpu_name = lines[0]
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass

    if gpu_name is None and Path("/dev/dxg").exists():
        gpu_name = "WSL DirectX GPU (/dev/dxg)"

    return SystemInfo(host_arch=host_arch, is_wsl=is_wsl, gpu_name=gpu_name)


def check_python_ort(timeout: float = 4.0) -> dict[str, Any]:
    probe = (
        "import json\n"
        "info = {}\n"
        "try:\n"
        "    import numpy as np\n"
        "    info['numpy'] = np.__version__\n"
        "except Exception as exc:\n"
        "    info['numpy_error'] = str(exc)\n"
        "try:\n"
        "    import onnxruntime as ort\n"
        "    info['ort_version'] = ort.__version__\n"
        "    info['ort_providers'] = list(ort.get_available_providers())\n"
        "except Exception as exc:\n"
        "    info['ort_error'] = str(exc)\n"
        "print(json.dumps(info))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout.strip().splitlines()[-1])
            if isinstance(data, dict):
                return data
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        pass
    return {"probe_error": "Python paket kontrolü zaman aşımına uğradı veya başarısız oldu."}


def get_config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "sim_deosv2_launcher.json"


def _sanitize_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)
    for key, default in DEFAULT_CONFIG.items():
        if key not in raw:
            continue
        val = raw[key]
        if key in _ENUM_CHOICES:
            if isinstance(val, str) and val in _ENUM_CHOICES[key]:
                cfg[key] = val
        elif isinstance(default, bool) and isinstance(val, bool):
            cfg[key] = val
    return cfg


def load_config() -> dict[str, Any]:
    path = get_config_path()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return _sanitize_config(raw)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return dict(DEFAULT_CONFIG)


def save_config(cfg: Mapping[str, Any]) -> None:
    path = get_config_path()
    clean = _sanitize_config(cfg)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(clean, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"Uyarı: Ayarlar kaydedilemedi ({path}): {exc}", file=sys.stderr)


def build_launch_args(
    mode_key: str,
    *,
    render_engine: str = "ogre2",
    gpu_provider: str = "auto",
    real_time_factor: str = "auto",
    wsl_nvidia_adapter: bool = False,
    show_dashboard: bool = False,
    extra_overrides: Sequence[str] = (),
) -> list[str]:
    spec = MODES_BY_KEY[mode_key]
    items: list[tuple[str | None, str]] = []

    def _put(arg: str) -> None:
        if ":=" in arg:
            key = arg.split(":=", 1)[0].strip()
            for idx, (existing_key, _) in enumerate(items):
                if existing_key == key:
                    items[idx] = (key, arg)
                    return
            items.append((key, arg))
        else:
            items.append((None, arg))

    _put(f"render_engine:={render_engine}")
    _put("low_spec:=false")
    _put("headless:=false")
    _put(f"show_window:={'true' if spec.show_window else 'false'}")
    _put(f"show_det_window:={'true' if spec.show_det_window else 'false'}")
    _put(f"rviz:={'true' if spec.rviz else 'false'}")
    if gpu_provider != "auto":
        _put(f"gpu_provider:={gpu_provider}")
    if real_time_factor != "auto":
        _put(f"real_time_factor:={real_time_factor}")
    if wsl_nvidia_adapter:
        _put("wsl_nvidia_adapter:=true")
    if show_dashboard:
        _put("show_dashboard:=true")
    for ov in extra_overrides:
        stripped = ov.strip()
        if stripped:
            _put(stripped)
    return [arg for _, arg in items]


def extract_effective_render_engine(launch_args: Sequence[str], fallback: str) -> str:
    effective = fallback
    for arg in launch_args:
        if arg.startswith("render_engine:="):
            val = arg.split(":=", 1)[1].strip().lower()
            if val:
                effective = val
    return effective


def build_launch_shell_cmd(
    ros_setup: Path,
    ws_setup: Path,
    launch_file: Path,
    launch_args: Sequence[str],
) -> str:
    parts = [
        f"source {shlex.quote(str(ros_setup))}",
        f"source {shlex.quote(str(ws_setup))}",
    ]
    cmd = ["exec", "ros2", "launch", str(launch_file), *launch_args]
    parts.append(" ".join(shlex.quote(tok) for tok in cmd))
    return " && ".join(parts)


def run_launch(shell_cmd: str) -> int:
    proc = subprocess.Popen(["bash", "-c", shell_cmd])
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            continue


def install_global_command(
    sim_dir: Path,
    home_dir: Path | None = None,
    cmd_name: str = "sim_deosv2",
) -> tuple[Path, bool]:
    home = Path.home() if home_dir is None else home_dir
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    cmd_path = bin_dir / cmd_name
    launcher_path = (sim_dir / "sim_deosv2_launcher.py").resolve()
    script = (
        "#!/usr/bin/env bash\n"
        f"exec python3 {shlex.quote(str(launcher_path))} \"$@\"\n"
    )
    cmd_path.write_text(script, encoding="utf-8")
    cmd_path.chmod(0o755)

    bashrc = home / ".bashrc"
    bashrc_updated = False
    try:
        content = bashrc.read_text(encoding="utf-8") if bashrc.exists() else ""
    except OSError:
        content = ""

    if ".local/bin" not in content:
        addition = '\n# sim_deosv2 launcher\nexport PATH="$HOME/.local/bin:$PATH"\n'
        prefix = "" if (not content or content.endswith("\n")) else "\n"
        with bashrc.open("a", encoding="utf-8") as fh:
            fh.write(prefix + addition)
        bashrc_updated = True

    return cmd_path, bashrc_updated


def _use_color() -> bool:
    return sys.stdout.isatty() and "NO_COLOR" not in os.environ


def _c(code: str, text: str) -> str:
    if not _use_color():
        return text
    return f"\033[{code}m{text}\033[0m"


def _clear_screen() -> None:
    if sys.stdout.isatty():
        sys.stdout.write("\033[2J\033[H")
        sys.stdout.flush()


def _read_key(prompt: str = "Seçiminiz: ") -> str:
    sys.stdout.write(prompt)
    sys.stdout.flush()
    if not sys.stdin.isatty():
        line = sys.stdin.readline()
        if not line:
            return "q"
        return line.strip().lower()[:1]

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        ch = os.read(fd, 1)
        if not ch:
            return "q"
        if ch in (b"\x03", b"\x04"):  # Ctrl+C / Ctrl+D
            return "q"
        if ch == b"\x1b":
            # Ok tuşları gibi escape dizilerini yoksay; tek başına Esc çıkış sayılır.
            rlist, _, _ = select.select([fd], [], [], 0.05)
            if rlist:
                while rlist:
                    os.read(fd, 16)
                    rlist, _, _ = select.select([fd], [], [], 0.02)
                return ""
            return "q"
        return ch.decode("utf-8", errors="ignore").lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def _pause(msg: str = "Devam etmek için bir tuşa basın ([q] çıkış)... ") -> str:
    key = _read_key(msg)
    print()
    return key


def _print_status_block(
    sys_info: SystemInfo,
    ros_setup: Path | None,
    ws: WorkspaceStatus,
    plugins: Mapping[str, PluginStatus],
    *,
    show_ort: bool = False,
) -> bool:
    wsl_txt = " (WSL2)" if sys_info.is_wsl else ""
    gpu_txt = sys_info.gpu_name or "NVIDIA GPU bulunamadı"
    print(f"  Sistem    : {sys_info.host_arch}{wsl_txt} | {gpu_txt}")

    if ros_setup is not None:
        distro = ros_setup.parent.name
        print(f"  ROS 2     : {_c('32', 'OK')} ({distro}: {ros_setup})")
    else:
        print(f"  ROS 2     : {_c('31', 'EKSİK')} (/opt/ros/*/setup.bash bulunamadı)")

    if ws.is_built and ws.path is not None:
        print(f"  Workspace : {_c('32', 'OK')} ({ws.path})")
    elif ws.path is not None:
        print(f"  Workspace : {_c('33', 'UYARI')} ({ws.path}) - {ws.reason}")
    else:
        print(f"  Workspace : {_c('31', 'EKSİK')} - {ws.reason}")

    pl_parts = []
    for eng in ("ogre2", "ogre"):
        st = plugins[eng]
        tag = _c("32", st.message) if st.ok else _c("33" if st.exists else "31", st.message)
        pl_parts.append(f"{eng}={tag}")
    print(f"  Eklentiler: {' | '.join(pl_parts)}")

    if show_ort:
        auto_eng = resolve_render_engine("auto", sys_info)
        if should_use_wsl_nvidia_adapter(sys_info):
            print(f"  Varsayılan: render_engine={auto_eng}, wsl_nvidia_adapter=true (WSL2+NVIDIA otomatik)")
        else:
            print(f"  Varsayılan: render_engine={auto_eng} (donanıma göre otomatik)")
        ort_info = check_python_ort()
        if "probe_error" in ort_info:
            print(f"  Python    : {_c('33', ort_info['probe_error'])}")
        else:
            np_ver = ort_info.get("numpy")
            if np_ver:
                np_ok = not np_ver.startswith("2.")
                np_tag = _c("32", np_ver) if np_ok else _c("33", f"{np_ver} (numpy<2 önerilir)")
            else:
                np_tag = _c("31", f"EKSİK ({ort_info.get('numpy_error', '')})")
            ort_ver = ort_info.get("ort_version")
            if ort_ver:
                provs = ", ".join(ort_info.get("ort_providers", []))
                ort_tag = f"{_c('32', ort_ver)} [{provs}]"
            else:
                ort_tag = _c("31", f"EKSİK ({ort_info.get('ort_error', '')})")
            print(f"  NumPy     : {np_tag}")
            print(f"  ORT       : {ort_tag}")

    return ros_setup is not None and ws.is_built and all(p.ok for p in plugins.values())


def _run_helper_script(script_path: Path, args: Sequence[str] = ()) -> int:
    if not script_path.is_file():
        print(_c("31", f"Hata: {script_path} bulunamadı."))
        return 1
    proc = subprocess.Popen(["bash", str(script_path), *args], cwd=str(script_path.parent))
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            continue


def _execute_mode(
    sim_dir: Path,
    mode_key: str,
    *,
    render_engine: str,
    gpu_provider: str = "auto",
    real_time_factor: str = "auto",
    wsl_nvidia_adapter: bool | None = None,
    show_dashboard: bool = False,
    extra_overrides: Sequence[str] = (),
    dry_run: bool = False,
    interactive: bool = False,
    sys_info: SystemInfo | None = None,
) -> int:
    spec = MODES_BY_KEY[mode_key]
    info = sys_info if sys_info is not None else detect_system_info()
    resolved_engine = resolve_render_engine(render_engine, info)
    effective_wsl_nv = (
        should_use_wsl_nvidia_adapter(info)
        if wsl_nvidia_adapter is None
        else wsl_nvidia_adapter
    )
    ros_setup = find_ros_setup()
    ws = find_ros_workspace(sim_dir)
    plugins = check_plugins(sim_dir, info.host_arch)
    launch_file = sim_dir / "sim_deosv2.launch.py"

    if not launch_file.is_file():
        print(_c("31", f"Hata: {launch_file} bulunamadı."), file=sys.stderr)
        return 1

    if ros_setup is None:
        print(_c("31", "Hata: ROS 2 kurulumu bulunamadı (/opt/ros/jazzy/setup.bash)."), file=sys.stderr)
        print("Kurulum için: https://docs.ros.org/en/jazzy/Installation.html", file=sys.stderr)
        return 1

    if ws.path is None:
        print(_c("31", f"Hata: {ws.reason}"), file=sys.stderr)
        print("Paket içinde ./ros2_ws oluşturun veya SIM_DEOSV2_ROS_WS ortam değişkenini ayarlayın.", file=sys.stderr)
        return 1

    args = build_launch_args(
        mode_key,
        render_engine=resolved_engine,
        gpu_provider=gpu_provider,
        real_time_factor=real_time_factor,
        wsl_nvidia_adapter=effective_wsl_nv,
        show_dashboard=show_dashboard,
        extra_overrides=extra_overrides,
    )
    effective_engine = extract_effective_render_engine(args, resolved_engine)

    if not ws.is_built or ws.setup_script is None:
        print(_c("33", f"Uyarı: Workspace hazır değil ({ws.path}): {ws.reason}"), file=sys.stderr)
        if dry_run:
            setup_hint = ws.setup_script or (ws.path / "install" / "local_setup.bash")
            print(build_launch_shell_cmd(ros_setup, setup_hint, launch_file, args))
            return 0
        if interactive and ws.has_src:
            ans = _read_key("Şimdi wsl_kurulum.sh çalıştırılsın mı? [e/h]: ")
            print()
            if ans == "e":
                rc = _run_helper_script(sim_dir / "wsl_kurulum.sh")
                if rc != 0:
                    return rc
                ws = find_ros_workspace(sim_dir)
                plugins = check_plugins(sim_dir, info.host_arch)
                if not ws.is_built or ws.setup_script is None:
                    print(_c("31", "Kurulum sonrası workspace hâlâ hazır değil."), file=sys.stderr)
                    return 1
            else:
                return 1
        else:
            print(f"Önce kurulum çalıştırın: bash {sim_dir / 'wsl_kurulum.sh'}", file=sys.stderr)
            return 1

    plugin_st = plugins.get(effective_engine) or plugins["ogre"]
    if not plugin_st.ok and not dry_run:
        print(
            _c(
                "33",
                f"Uyarı: '{effective_engine}' eklentisi hazır değil: "
                f"{plugin_st.path.name} -> {plugin_st.message}",
            ),
            file=sys.stderr,
        )
        if interactive:
            ans = _read_key("[k] Kurulum çalıştır | [d] Yine de başlat | [diğer] İptal: ")
            print()
            if ans == "k":
                rc = _run_helper_script(sim_dir / "wsl_kurulum.sh")
                if rc != 0:
                    return rc
                ws = find_ros_workspace(sim_dir)
                if ws.setup_script is None:
                    return 1
            elif ans != "d":
                return 1

    shell_cmd = build_launch_shell_cmd(ros_setup, ws.setup_script, launch_file, args)

    if dry_run:
        if not plugin_st.ok:
            print(
                f"Uyarı: '{effective_engine}' eklentisi -> {plugin_st.message}",
                file=sys.stderr,
            )
        print(shell_cmd)
        return 0

    print(_c("36", f"\n▶ [{spec.key}] {spec.name} başlatılıyor..."))
    print(f"  Argümanlar: {' '.join(args)}")
    print("  Durdurmak için: Ctrl+C\n")
    return run_launch(shell_cmd)


def _format_engine_label(configured: str, sys_info: SystemInfo) -> str:
    resolved = resolve_render_engine(configured, sys_info)
    if configured == "auto":
        return f"otomatik -> {resolved}"
    return configured


def _format_gpu_label(val: str) -> str:
    return {
        "auto": "auto (TRT/CUDA)",
        "cuda": "cuda",
        "cpu": "cpu",
    }.get(val, val)


def _format_rtf_label(val: str) -> str:
    if val == "auto":
        return "auto (0.5x)"
    return f"{val}x"


def run_interactive(
    sim_dir: Path,
    *,
    extra_overrides: Sequence[str] = (),
    cli_overrides: Mapping[str, Any] | None = None,
    cli_wsl_nvidia: bool | None = None,
) -> int:
    cfg = load_config()
    if cli_overrides:
        for key, val in cli_overrides.items():
            if val is not None:
                cfg[key] = val

    sys_info = detect_system_info()
    while True:
        ros_setup = find_ros_setup()
        ws = find_ros_workspace(sim_dir)
        plugins = check_plugins(sim_dir, sys_info.host_arch)

        _clear_screen()
        banner_title = "sim_deosv2 — Simülasyon Başlatıcı"
        banner_inner = f"{' ' * 15}{banner_title}{' ' * 15}"
        banner_bar = "═" * len(banner_inner)
        print(_c("1;36", f"╔{banner_bar}╗"))
        print(_c("1;36", f"║{banner_inner}║"))
        print(_c("1;36", f"╚{banner_bar}╝"))
        _print_status_block(sys_info, ros_setup, ws, plugins, show_ort=False)
        print()
        print(_c("1", "  Modlar (tüm sistemler arka planda çalışır, pencereleri seçer):"))
        for m in MODES:
            print(f"    [{_c('1;32', m.key)}] {m.name:<24} — {m.short_desc}")
        print()
        dash_state = _c("32", "AÇIK") if cfg["show_dashboard"] else _c("90", "KAPALI")
        print(_c("1", "  Donanım & Ortam Ayarları:"))
        print(f"    [e] Render Motoru         : {_c('36', _format_engine_label(cfg['render_engine'], sys_info))}")
        print(f"    [g] GPU Sağlayıcı         : {_c('36', _format_gpu_label(cfg['gpu_provider']))}")
        print(f"    [f] Simülasyon Hızı (RTF) : {_c('36', _format_rtf_label(cfg['real_time_factor']))}")
        print(f"    [d] Algılama Dashboard    : {dash_state}")
        print()
        print(_c("1", "  Araçlar:"))
        print("    [k] Kurulum / Yeniden Derle (bash ./wsl_kurulum.sh)")
        print("    [p] Başka PC İçin Paketle   (bash ./paketle.sh)")
        print("    [q] Çıkış")
        print()

        key = _read_key("Seçiminiz [1-4, e/g/f/d/k/p/q]: ")
        print()
        if not key:
            continue
        if key == "q":
            return 0
        if key == "e":
            cfg["render_engine"] = _cycle_choice(cfg["render_engine"], RENDER_ENGINE_CHOICES)
            save_config(cfg)
            continue
        if key == "g":
            cfg["gpu_provider"] = _cycle_choice(cfg["gpu_provider"], GPU_PROVIDER_CHOICES)
            save_config(cfg)
            continue
        if key == "f":
            cfg["real_time_factor"] = _cycle_choice(cfg["real_time_factor"], RTF_CHOICES)
            save_config(cfg)
            continue
        if key == "d":
            cfg["show_dashboard"] = not cfg["show_dashboard"]
            save_config(cfg)
            continue
        if key == "k":
            rc = _run_helper_script(sim_dir / "wsl_kurulum.sh")
            print(f"\nwsl_kurulum.sh çıkış kodu: {rc}")
            if _pause() == "q":
                return rc
            continue
        if key == "p":
            rc = _run_helper_script(sim_dir / "paketle.sh")
            print(f"\npaketle.sh çıkış kodu: {rc}")
            if _pause() == "q":
                return rc
            continue
        if key in MODES_BY_KEY:
            rc = _execute_mode(
                sim_dir,
                key,
                render_engine=cfg["render_engine"],
                gpu_provider=cfg["gpu_provider"],
                real_time_factor=cfg["real_time_factor"],
                wsl_nvidia_adapter=cli_wsl_nvidia,
                show_dashboard=cfg["show_dashboard"],
                extra_overrides=extra_overrides,
                dry_run=False,
                interactive=True,
                sys_info=sys_info,
            )
            status_txt = _c("32", "0 (Temiz)") if rc == 0 else _c("33", str(rc))
            print(f"\nSimülasyon kapandı. Çıkış kodu: {status_txt}")
            if _pause("Menüye dönmek için bir tuşa basın ([q] çıkış)... ") == "q":
                return 0
            continue

        print(_c("33", f"Geçersiz seçim: {key!r}"))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sim_deosv2",
        description="sim_deosv2 taşınabilir terminal başlatıcısı (1-4 pencere modları).",
        epilog=(
            "Örnekler:\n"
            "  sim_deosv2                    # İnteraktif menü\n"
            "  sim_deosv2 1                  # Sadece Gazebo penceresi (tüm sistemler arka planda)\n"
            "  sim_deosv2 2                  # Gazebo + Şerit Takip penceresi\n"
            "  sim_deosv2 3                  # Gazebo + Şerit + RViz2\n"
            "  sim_deosv2 4 --dry-run        # Çalıştırılacak komutu yazdır\n"
            "  sim_deosv2 --check            # Ortam ve eklenti tanı kontrolü\n"
            "  sim_deosv2 --install-cmd      # ~/.local/bin/sim_deosv2 komutunu kur"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "mode",
        nargs="?",
        help="Doğrudan başlatılacak mod (1-4) veya key:=value geçersiz kılması.",
    )
    parser.add_argument(
        "--mode",
        dest="mode_flag",
        choices=tuple(MODES_BY_KEY.keys()),
        help="Doğrudan başlatılacak mod (1-4).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simülasyonu başlatmadan çalıştırılacak bash komutunu yazdır.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Sistem, ROS 2, workspace, eklenti ve Python ORT durumunu kontrol et.",
    )
    parser.add_argument(
        "--install-cmd",
        action="store_true",
        help="Global 'sim_deosv2' komutunu ~/.local/bin içine kur.",
    )
    parser.add_argument(
        "--render-engine",
        choices=RENDER_ENGINE_CHOICES,
        default=None,
        help="Render motoru (auto, ogre2, ogre).",
    )
    parser.add_argument(
        "--gpu-provider",
        choices=GPU_PROVIDER_CHOICES,
        default=None,
        help="ONNX GPU sağlayıcısı (auto, cuda, cpu).",
    )
    parser.add_argument(
        "--rtf",
        choices=RTF_CHOICES,
        default=None,
        help="Gerçek zaman çarpanı (auto, 1.0).",
    )
    parser.add_argument(
        "--wsl-nvidia",
        action="store_true",
        default=None,
        help="wsl_nvidia_adapter:=true zorla (varsayılan: WSL2+NVIDIA tespitinde otomatik).",
    )
    parser.add_argument(
        "--no-wsl-nvidia",
        dest="wsl_nvidia",
        action="store_false",
        help="WSL2+NVIDIA otomatik adaptör seçimini kapat.",
    )
    parser.add_argument(
        "--dashboard",
        action="store_true",
        default=None,
        help="Algılama pipeline tkinter dashboard penceresini aç.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    ns, remaining = parser.parse_known_args(argv)
    sim_dir = get_sim_dir()

    if ns.install_cmd:
        cmd_path, bashrc_updated = install_global_command(sim_dir)
        print(f"Global komut kuruldu: {cmd_path}")
        if bashrc_updated:
            print("~/.bashrc içine $HOME/.local/bin PATH satırı eklendi.")
            print("Aktif etmek için yeni terminal açın veya çalıştırın: source ~/.bashrc")
        return 0

    if ns.check:
        sys_info = detect_system_info()
        ros_setup = find_ros_setup()
        ws = find_ros_workspace(sim_dir)
        plugins = check_plugins(sim_dir, sys_info.host_arch)
        print(_c("1;36", "sim_deosv2 — Ortam Kontrolü"))
        ready = _print_status_block(sys_info, ros_setup, ws, plugins, show_ort=True)
        print()
        if ready:
            print(_c("32", "Sonuç: Sistem başlatmaya hazır."))
            return 0
        print(_c("33", "Sonuç: Eksik veya uyumsuz bileşenler var (yukarıdaki satırlara bakın)."))
        return 1

    extra_overrides = [tok for tok in remaining if tok]
    pos_mode: str | None = None
    if ns.mode is not None:
        if ":=" in ns.mode:
            extra_overrides.insert(0, ns.mode)
        elif ns.mode in MODES_BY_KEY:
            pos_mode = ns.mode
        else:
            parser.error(f"Geçersiz mod: {ns.mode!r} (seçenekler: 1, 2, 3, 4).")
    if pos_mode and ns.mode_flag and pos_mode != ns.mode_flag:
        parser.error("Konumsal mod ile --mode aynı anda farklı değer alamaz.")
    selected_mode = pos_mode or ns.mode_flag

    cli_overrides: dict[str, Any] = {
        "render_engine": ns.render_engine,
        "gpu_provider": ns.gpu_provider,
        "real_time_factor": ns.rtf,
        "show_dashboard": True if ns.dashboard else None,
    }

    if selected_mode is not None:
        cfg = load_config()
        for key, val in cli_overrides.items():
            if val is not None:
                cfg[key] = val
        return _execute_mode(
            sim_dir,
            selected_mode,
            render_engine=cfg["render_engine"],
            gpu_provider=cfg["gpu_provider"],
            real_time_factor=cfg["real_time_factor"],
            wsl_nvidia_adapter=ns.wsl_nvidia,
            show_dashboard=cfg["show_dashboard"],
            extra_overrides=extra_overrides,
            dry_run=ns.dry_run,
            interactive=False,
        )

    if ns.dry_run:
        parser.error("--dry-run için bir mod seçmelisiniz (1-4).")

    return run_interactive(
        sim_dir,
        extra_overrides=extra_overrides,
        cli_overrides=cli_overrides,
        cli_wsl_nvidia=ns.wsl_nvidia,
    )


if __name__ == "__main__":
    raise SystemExit(main())
