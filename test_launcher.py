#!/usr/bin/env python3
"""Tests for sim_deosv2_launcher.py, baslat.sh, paketle.sh, and new launch window args."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import sys
import tarfile
import zipfile

import pytest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import sim_deosv2_launcher as launcher  # noqa: E402


def _make_fake_elf(path: Path, e_machine: int, endian: str = "<") -> None:
    ei_data = 1 if endian == "<" else 2
    ident = b"\x7fELF" + bytes([2, ei_data, 1, 0]) + b"\x00" * 8
    header = ident + struct.pack(f"{endian}HH", 3, e_machine) + b"\x00" * 16
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header)


def _make_workspace(root: Path, *, with_src: bool = True, built: bool = False, broken_symlink: bool = False) -> Path:
    if with_src:
        (root / "src" / "araba").mkdir(parents=True, exist_ok=True)
        (root / "src" / "araba" / "package.xml").write_text("<package><name>araba</name></package>", encoding="utf-8")
    if built or broken_symlink:
        install = root / "install"
        share = install / "araba" / "share" / "araba"
        share.mkdir(parents=True, exist_ok=True)
        (share / "package.xml").write_text("<package><name>araba</name></package>", encoding="utf-8")
        (install / "local_setup.bash").write_text("# local setup\n", encoding="utf-8")
        (install / "setup.bash").write_text("# setup\n", encoding="utf-8")
        if broken_symlink:
            (share / "local_setup.bash").symlink_to(root / "nonexistent" / "local_setup.bash")
        else:
            (share / "local_setup.bash").write_text("# pkg local setup\n", encoding="utf-8")
    return root


# ─── 1. Window-based modes & launch argument builder ───────────────────────────


def test_modes_and_build_launch_args_overrides() -> None:
    assert [m.key for m in launcher.MODES] == ["1", "2", "3", "4"]

    a1 = launcher.build_launch_args("1", render_engine="ogre")
    assert a1 == [
        "render_engine:=ogre",
        "low_spec:=false",
        "headless:=false",
        "show_window:=false",
        "show_det_window:=false",
        "rviz:=false",
    ]

    a2 = launcher.build_launch_args(
        "2",
        render_engine="ogre2",
        gpu_provider="cuda",
        wsl_nvidia_adapter=True,
    )
    assert a2 == [
        "render_engine:=ogre2",
        "low_spec:=false",
        "headless:=false",
        "show_window:=true",
        "show_det_window:=false",
        "rviz:=false",
        "gpu_provider:=cuda",
        "wsl_nvidia_adapter:=true",
    ]

    a3 = launcher.build_launch_args(
        "3",
        render_engine="ogre2",
        real_time_factor="1.0",
        show_dashboard=True,
    )
    assert a3 == [
        "render_engine:=ogre2",
        "low_spec:=false",
        "headless:=false",
        "show_window:=true",
        "show_det_window:=false",
        "rviz:=true",
        "real_time_factor:=1.0",
        "show_dashboard:=true",
    ]

    a4_default = launcher.build_launch_args("4", render_engine="ogre2")
    assert a4_default == [
        "render_engine:=ogre2",
        "low_spec:=false",
        "headless:=false",
        "show_window:=true",
        "show_det_window:=true",
        "rviz:=true",
    ]

    a4 = launcher.build_launch_args(
        "4",
        render_engine="ogre2",
        extra_overrides=["render_engine:=ogre", "rviz:=false", "real_time_factor:=0.8", "det_every_n:=2"],
    )
    assert a4 == [
        "render_engine:=ogre",
        "low_spec:=false",
        "headless:=false",
        "show_window:=true",
        "show_det_window:=true",
        "rviz:=false",
        "real_time_factor:=0.8",
        "det_every_n:=2",
    ]
    assert sum(1 for x in a4 if x.startswith("render_engine:=")) == 1
    assert sum(1 for x in a4 if x.startswith("rviz:=")) == 1
    assert launcher.extract_effective_render_engine(a4, "ogre2") == "ogre"


def test_resolve_render_engine() -> None:
    gpu_sys = launcher.SystemInfo(host_arch="x86_64", is_wsl=True, gpu_name="NVIDIA RTX 4060")
    cpu_sys = launcher.SystemInfo(host_arch="aarch64", is_wsl=False, gpu_name=None)

    assert launcher.resolve_render_engine("auto", gpu_sys) == "ogre2"
    assert launcher.resolve_render_engine("auto", cpu_sys) == "ogre"
    assert launcher.resolve_render_engine("ogre", gpu_sys) == "ogre"
    assert launcher.resolve_render_engine("ogre2", cpu_sys) == "ogre2"


def test_wsl_nvidia_adapter_auto_detection(capsys: pytest.CaptureFixture[str]) -> None:
    wsl_nv = launcher.SystemInfo(host_arch="x86_64", is_wsl=True, gpu_name="NVIDIA GeForce RTX 4060")
    wsl_dxg = launcher.SystemInfo(host_arch="x86_64", is_wsl=True, gpu_name="WSL DirectX GPU (/dev/dxg)")
    linux_nv = launcher.SystemInfo(host_arch="x86_64", is_wsl=False, gpu_name="NVIDIA RTX 4090")
    arm_vm = launcher.SystemInfo(host_arch="aarch64", is_wsl=False, gpu_name=None)

    assert launcher.has_nvidia_gpu(wsl_nv) is True
    assert launcher.has_nvidia_gpu(wsl_dxg) is False
    assert launcher.has_nvidia_gpu(linux_nv) is True
    assert launcher.has_nvidia_gpu(arm_vm) is False

    assert launcher.should_use_wsl_nvidia_adapter(wsl_nv) is True
    assert launcher.should_use_wsl_nvidia_adapter(wsl_dxg) is False
    assert launcher.should_use_wsl_nvidia_adapter(linux_nv) is False
    assert launcher.should_use_wsl_nvidia_adapter(arm_vm) is False

    # _execute_mode auto-enables on WSL2+NVIDIA
    assert launcher._execute_mode(_THIS_DIR, "1", render_engine="auto", dry_run=True, sys_info=wsl_nv) == 0
    out_wsl = capsys.readouterr().out
    assert "render_engine:=ogre2" in out_wsl
    assert "wsl_nvidia_adapter:=true" in out_wsl

    # _execute_mode respects explicit False override even on WSL2+NVIDIA
    assert (
        launcher._execute_mode(
            _THIS_DIR, "1", render_engine="auto", wsl_nvidia_adapter=False, dry_run=True, sys_info=wsl_nv
        )
        == 0
    )
    out_off = capsys.readouterr().out
    assert "wsl_nvidia_adapter:=true" not in out_off

    # _execute_mode omits on non-WSL/non-NVIDIA
    assert launcher._execute_mode(_THIS_DIR, "1", render_engine="auto", dry_run=True, sys_info=arm_vm) == 0
    out_vm = capsys.readouterr().out
    assert "render_engine:=ogre" in out_vm
    assert "wsl_nvidia_adapter" not in out_vm


# ─── 2. sim_deosv2.launch.py show_det_window & show_dashboard wiring ──────────


def test_sim_deosv2_launch_window_and_dashboard_args() -> None:
    from launch import LaunchContext
    from launch.actions import ExecuteProcess, OpaqueFunction, RegisterEventHandler

    launch_path = _THIS_DIR / "sim_deosv2.launch.py"
    spec = importlib.util.spec_from_file_location("sim_deosv2_launch_win_test", launch_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _post_cmds(overrides: dict[str, str] | None = None) -> dict[str, list[str]]:
        ld = mod.generate_launch_description()
        ctx = LaunchContext()
        for arg in ld.get_launch_arguments():
            ctx.launch_configurations[arg.name] = (
                "".join(p.perform(ctx) for p in arg.default_value) if arg.default_value else ""
            )
        if overrides:
            ctx.launch_configurations.update(overrides)
        opaque = next(e for e in ld.entities if isinstance(e, OpaqueFunction))
        spawn_entities = opaque.visit(ctx)
        reg = next(e for e in spawn_entities if isinstance(e, RegisterEventHandler))
        post_actions = reg.describe_conditional_sub_entities()[0][1]
        cmds: dict[str, list[str]] = {}
        for act in post_actions:
            if type(act) is ExecuteProcess:
                full = ["".join(p.perform(ctx) for p in part) for part in act.cmd]
                if len(full) >= 2 and full[0] == "python3":
                    cmds[os.path.basename(full[1])] = full
        return cmds

    default_cmds = _post_cmds()
    assert "show_window:=false" in default_cmds["camera_perception_yuv_node.py"]
    assert "show_dashboard:=false" in default_cmds["perception_pipeline_node.py"]
    assert "show_window:=false" in default_cmds["lane_test_yuv_node.py"]

    enabled_cmds = _post_cmds({"show_window": "true", "show_det_window": "true", "show_dashboard": "true"})
    assert "show_window:=true" in enabled_cmds["camera_perception_yuv_node.py"]
    assert "show_dashboard:=true" in enabled_cmds["perception_pipeline_node.py"]
    assert "show_window:=true" in enabled_cmds["lane_test_yuv_node.py"]


# ─── 3. Workspace discovery priority (sim2_ws must never win) ──────────────────


def test_find_ros_workspace_priority_and_no_sim2_shadow(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    sim_dir = fake_home / "sim_deosv2"
    sim_dir.mkdir(parents=True)

    sim2_ws = _make_workspace(fake_home / "sim2_ws", built=True)
    ent_v1 = _make_workspace(
        fake_home / "Simulasyon_denemeleri" / "Entegrasyon" / "simulation_architecture-1" / "simulation_architecture-main-arch",
        built=True,
    )
    ent_v23 = _make_workspace(
        fake_home / "Simulasyon_denemeleri" / "Entegrasyon" / "simulation_architecture-1_yuv23" / "simulation_architecture-main-arch",
        built=True,
    )
    bundled = _make_workspace(sim_dir / "ros2_ws", built=True)
    override = _make_workspace(tmp_path / "custom_ws", built=True)
    fallback_override = _make_workspace(tmp_path / "fallback_ws", built=True)

    base_env = {"AMENT_PREFIX_PATH": f"{sim2_ws / 'install' / 'araba'}:/opt/ros/jazzy"}

    st = launcher.find_ros_workspace(
        sim_dir,
        env={**base_env, "SIM_DEOSV2_ROS_WS": str(override), "YUV_ROS_WS": str(fallback_override)},
        home_dir=fake_home,
    )
    assert st.path == override.resolve()
    assert st.is_built is True

    st = launcher.find_ros_workspace(sim_dir, env={**base_env, "YUV_ROS_WS": str(fallback_override)}, home_dir=fake_home)
    assert st.path == fallback_override.resolve()
    assert st.is_built is True

    st = launcher.find_ros_workspace(sim_dir, env=base_env, home_dir=fake_home)
    assert st.path == bundled.resolve()

    (sim_dir / "ros2_ws").rename(tmp_path / "bundled_moved")
    st = launcher.find_ros_workspace(sim_dir, env=base_env, home_dir=fake_home)
    assert st.path == ent_v23.resolve()

    ent_v23.rename(tmp_path / "ent_v23_moved")
    st = launcher.find_ros_workspace(sim_dir, env=base_env, home_dir=fake_home)
    assert st.path == ent_v1.resolve()

    ent_v1.rename(tmp_path / "ent_v1_moved")
    st = launcher.find_ros_workspace(sim_dir, env=base_env, home_dir=fake_home)
    assert st.path == sim2_ws.resolve()

    st = launcher.find_ros_workspace(sim_dir, env={}, home_dir=fake_home)
    assert st.path is None
    assert st.is_built is False


# ─── 4. Workspace build-state & broken symlink detection ───────────────────────


def test_workspace_build_states(tmp_path: Path) -> None:
    sim_dir = tmp_path / "sim_deosv2"
    sim_dir.mkdir()

    unbuilt = _make_workspace(sim_dir / "ros2_ws", with_src=True, built=False)
    st = launcher.find_ros_workspace(sim_dir, env={}, home_dir=tmp_path)
    assert st.path == unbuilt.resolve()
    assert st.has_src is True
    assert st.is_built is False
    assert st.broken_symlinks is False

    broken = _make_workspace(tmp_path / "broken_ws", with_src=True, broken_symlink=True)
    st_b = launcher.find_ros_workspace(sim_dir, env={"SIM_DEOSV2_ROS_WS": str(broken)}, home_dir=tmp_path)
    assert st_b.is_built is False
    assert st_b.broken_symlinks is True

    good = _make_workspace(tmp_path / "good_ws", with_src=True, built=True)
    st_g = launcher.find_ros_workspace(sim_dir, env={"SIM_DEOSV2_ROS_WS": str(good)}, home_dir=tmp_path)
    assert st_g.is_built is True
    assert st_g.broken_symlinks is False
    assert st_g.setup_script == good.resolve() / "install" / "local_setup.bash"


# ─── 5. ROS 2 distro discovery ─────────────────────────────────────────────────


def test_find_ros_setup(tmp_path: Path) -> None:
    ros_root = tmp_path / "ros"
    for distro in ("humble", "jazzy", "rolling"):
        d = ros_root / distro
        d.mkdir(parents=True)
        (d / "setup.bash").write_text("# setup\n", encoding="utf-8")

    assert launcher.find_ros_setup(ros_root, env={"ROS_DISTRO": "humble"}) == ros_root / "humble" / "setup.bash"
    assert launcher.find_ros_setup(ros_root, env={"ROS_DISTRO": "missing"}) == ros_root / "jazzy" / "setup.bash"
    assert launcher.find_ros_setup(ros_root, env={}) == ros_root / "jazzy" / "setup.bash"

    (ros_root / "jazzy" / "setup.bash").unlink()
    assert launcher.find_ros_setup(ros_root, env={}) == ros_root / "rolling" / "setup.bash"
    assert launcher.find_ros_setup(tmp_path / "no_ros", env={}) is None


# ─── 6. ELF architecture parser & plugin check ─────────────────────────────────


def test_read_elf_arch_and_check_plugins(tmp_path: Path) -> None:
    x64 = tmp_path / "x64.so"
    arm64 = tmp_path / "arm64.so"
    arm64_be = tmp_path / "arm64_be.so"
    bad = tmp_path / "bad.so"
    _make_fake_elf(x64, 62, "<")
    _make_fake_elf(arm64, 183, "<")
    _make_fake_elf(arm64_be, 183, ">")
    bad.write_bytes(b"not an elf file at all")

    assert launcher.read_elf_arch(x64) == "x86_64"
    assert launcher.read_elf_arch(arm64) == "aarch64"
    assert launcher.read_elf_arch(arm64_be) == "aarch64"
    assert launcher.read_elf_arch(bad) == "invalid"
    assert launcher.read_elf_arch(tmp_path / "missing.so") is None

    fake_sim = tmp_path / "sim_deosv2"
    _make_fake_elf(fake_sim / "plugins" / "libTrafficLightPlugin.so", 62)
    _make_fake_elf(fake_sim / "plugins" / "libTrafficLightPluginYuv2.so", 183)
    res_x64 = launcher.check_plugins(fake_sim, host_arch="x86_64")
    assert res_x64["ogre2"].ok is True
    assert res_x64["ogre"].ok is False
    assert "UYUMSUZ" in res_x64["ogre"].message

    real_res = launcher.check_plugins(_THIS_DIR)
    for eng, fname in (
        ("ogre2", "libTrafficLightPlugin.so"),
        ("ogre", "libTrafficLightPluginYuv2.so"),
    ):
        if (_THIS_DIR / "plugins" / fname).is_file():
            assert real_res[eng].ok is True, real_res[eng]
        else:
            assert real_res[eng].exists is False
            assert real_res[eng].message == "EKSİK"


# ─── 7. Shell command quoting ──────────────────────────────────────────────────


def test_build_launch_shell_cmd_quoting(tmp_path: Path) -> None:
    cmd = launcher.build_launch_shell_cmd(
        Path("/opt/ros/jazzy/setup.bash"),
        tmp_path / "my ws" / "install" / "local_setup.bash",
        tmp_path / "my launch" / "sim_deosv2.launch.py",
        ["render_engine:=ogre2", "world:=saha dunyasi.sdf"],
    )
    assert "source /opt/ros/jazzy/setup.bash" in cmd
    assert "exec ros2 launch" in cmd
    assert "'my ws/install/local_setup.bash'" in cmd or "my ws" in cmd
    assert "'world:=saha dunyasi.sdf'" in cmd


# ─── 8. Config persistence & legacy migration ──────────────────────────────────


def test_config_persistence_migration_and_corrupt_recovery(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert launcher.load_config() == launcher.DEFAULT_CONFIG

    launcher.save_config(
        {
            "render_engine": "ogre2",
            "gpu_provider": "cuda",
            "real_time_factor": "1.0",
            "world": "saha_dunyasi.sdf",  # eski anahtar yoksayılmalı
            "wsl_nvidia_adapter": True,  # eski anahtar yoksayılmalı
            "show_dashboard": True,
            "show_window": False,  # eski anahtar yoksayılmalı
        }
    )
    loaded = launcher.load_config()
    assert loaded == {
        "render_engine": "ogre2",
        "gpu_provider": "cuda",
        "real_time_factor": "1.0",
        "show_dashboard": True,
    }
    assert "world" not in loaded
    assert "show_window" not in loaded
    assert "wsl_nvidia_adapter" not in loaded

    # Geçersiz enum & legacy anahtar karışımı -> güvenli varsayılanlara düş
    cfg_path = launcher.get_config_path()
    cfg_path.write_text(
        json.dumps(
            {
                "render_engine": "vulkan",
                "gpu_provider": "tpu",
                "world": "saha_dunyasi.sdf",
                "show_window": False,
                "wsl_nvidia_adapter": True,
                "show_dashboard": True,
            }
        ),
        encoding="utf-8",
    )
    assert launcher.load_config() == {
        **launcher.DEFAULT_CONFIG,
        "show_dashboard": True,
    }

    cfg_path.write_text("{corrupt json", encoding="utf-8")
    assert launcher.load_config() == launcher.DEFAULT_CONFIG


# ─── 9. Global command installer (idempotent) ──────────────────────────────────


def test_install_global_command_idempotent(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()

    cmd_path, updated1 = launcher.install_global_command(_THIS_DIR, home_dir=fake_home)
    assert cmd_path == fake_home / ".local" / "bin" / "sim_deosv2"
    assert cmd_path.is_file()
    assert bool(cmd_path.stat().st_mode & stat.S_IXUSR)
    content = cmd_path.read_text(encoding="utf-8")
    assert str((_THIS_DIR / "sim_deosv2_launcher.py").resolve()) in content
    assert updated1 is True

    bashrc = (fake_home / ".bashrc").read_text(encoding="utf-8")
    assert bashrc.count(".local/bin") == 1

    _, updated2 = launcher.install_global_command(_THIS_DIR, home_dir=fake_home)
    assert updated2 is False
    assert (fake_home / ".bashrc").read_text(encoding="utf-8").count(".local/bin") == 1


# ─── 10. CLI subprocess checks ─────────────────────────────────────────────────


def test_cli_dry_run_check_and_interactive(tmp_path: Path) -> None:
    env = {**os.environ, "XDG_CONFIG_HOME": str(tmp_path / "xdg"), "NO_COLOR": "1"}
    launcher_script = _THIS_DIR / "sim_deosv2_launcher.py"

    p1 = subprocess.run([sys.executable, str(launcher_script), "1", "--dry-run"], capture_output=True, text=True, env=env, check=False)
    assert p1.returncode == 0, p1.stderr
    assert "exec ros2 launch" in p1.stdout
    assert "sim_deosv2.launch.py" in p1.stdout
    assert "show_window:=false" in p1.stdout
    assert "show_det_window:=false" in p1.stdout
    assert "rviz:=false" in p1.stdout
    assert "wsl_nvidia_adapter" not in p1.stdout
    assert "ros2_ws" in p1.stdout or "simulation_architecture-main-arch" in p1.stdout
    assert "sim2_ws" not in p1.stdout

    p3 = subprocess.run(
        [sys.executable, str(launcher_script), "--mode", "3", "--rtf", "1.0", "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert p3.returncode == 0, p3.stderr
    assert "show_window:=true" in p3.stdout
    assert "show_det_window:=false" in p3.stdout
    assert "rviz:=true" in p3.stdout
    assert "real_time_factor:=1.0" in p3.stdout
    assert "world:=" not in p3.stdout

    ws_st = launcher.find_ros_workspace(_THIS_DIR)
    plugins_st = launcher.check_plugins(_THIS_DIR)
    ros_ok = launcher.find_ros_setup() is not None
    expected_ready = ros_ok and ws_st.is_built and all(p.ok for p in plugins_st.values())

    pc = subprocess.run([sys.executable, str(launcher_script), "--check"], capture_output=True, text=True, env=env, check=False)
    assert pc.returncode == (0 if expected_ready else 1), pc.stdout + pc.stderr
    assert "sim_deosv2 — Ortam Kontrolü" in pc.stdout
    assert "ros2_ws" in pc.stdout or "simulation_architecture-main-arch" in pc.stdout
    assert "sim2_ws" not in pc.stdout

    # Non-TTY interactive: cycle e, g, f, toggle d, quit q
    pi = subprocess.run(
        [sys.executable, str(launcher_script)],
        input="e\ng\nf\nd\nq\n",
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert pi.returncode == 0, pi.stderr
    banner_lines = [ln for ln in pi.stdout.splitlines() if ln.strip()][:3]
    top, mid, bot = banner_lines
    assert top.startswith("╔") and top.endswith("╗")
    assert mid.startswith("║") and mid.endswith("║")
    assert bot.startswith("╚") and bot.endswith("╝")
    assert len(top) == len(mid) == len(bot)
    inner = mid[1:-1]
    assert len(inner) - len(inner.lstrip()) == len(inner) - len(inner.rstrip())
    assert "sim_deosv2 — Simülasyon Başlatıcı" in pi.stdout
    assert "Sadece Gazebo" in pi.stdout
    assert "Gazebo + Şerit Takip" in pi.stdout
    assert "Gazebo + Şerit + RViz2" in pi.stdout
    assert "Tam Görünüm" in pi.stdout
    assert "Dünya (Harita)" not in pi.stdout
    assert "[w]" not in pi.stdout
    assert "Çift GPU WSL Adaptörü" not in pi.stdout
    saved = json.loads((tmp_path / "xdg" / "sim_deosv2_launcher.json").read_text(encoding="utf-8"))
    assert saved == {
        "render_engine": "ogre2",
        "gpu_provider": "cuda",
        "real_time_factor": "1.0",
        "show_dashboard": True,
    }

    # baslat.sh wrapper works
    pb = subprocess.run(
        ["bash", str(_THIS_DIR / "baslat.sh"), "4", "--gpu-provider", "cuda", "--dashboard", "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert pb.returncode == 0, pb.stderr
    assert "show_window:=true" in pb.stdout
    assert "show_det_window:=true" in pb.stdout
    assert "rviz:=true" in pb.stdout
    assert "gpu_provider:=cuda" in pb.stdout
    assert "show_dashboard:=true" in pb.stdout


# ─── 11. paketle.sh end-to-end (tar.gz, zip, and real dry-run) ─────────────────


def test_paketle_sh_synthetic_and_real_dry_run(tmp_path: Path) -> None:
    syn_sim = tmp_path / "sim" / "sim_deosv2"
    syn_ws = tmp_path / "sim" / "Entegrasyon" / "simulation_architecture-1_yuv23" / "simulation_architecture-main-arch"
    syn_sim.mkdir(parents=True)
    for name in ("sim_deosv2_launcher.py", "baslat.sh", "paketle.sh", "wsl_kurulum.sh"):
        (syn_sim / name).write_bytes((_THIS_DIR / name).read_bytes())
    (syn_sim / "sim_deosv2.launch.py").write_text("# launch\n", encoding="utf-8")
    (syn_sim / "__pycache__").mkdir()
    (syn_sim / "__pycache__" / "junk.pyc").write_bytes(b"pyc")
    (syn_sim / "plugins").mkdir()
    (syn_sim / "plugins" / "libTrafficLightPlugin.so").write_bytes(b"so")
    (syn_sim / "models" / "traffic_light" / "build").mkdir(parents=True)
    (syn_sim / "models" / "traffic_light" / "build" / "obj.o").write_bytes(b"o")
    (syn_sim / "models" / ".build_orig_tl").mkdir(parents=True)
    (syn_sim / "models" / ".build_orig_tl" / "tmp").write_bytes(b"t")

    (syn_ws / "src" / "araba" / "scripts").mkdir(parents=True)
    (syn_ws / "src" / "araba" / "package.xml").write_text("<package/>", encoding="utf-8")
    (syn_ws / "src" / "araba" / "scripts" / "demo.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    (syn_ws / "src" / "araba" / "models" / "traffic_light" / "build").mkdir(parents=True)
    (syn_ws / "src" / "araba" / "models" / "traffic_light" / "build" / "stale.o").write_bytes(b"s")
    (syn_ws / "otonom_projem" / "models").mkdir(parents=True)
    (syn_ws / "otonom_projem" / "models" / "m.sdf").write_text("<sdf/>", encoding="utf-8")

    out_tgz = tmp_path / "out" / "pkg.tar.gz"
    r_tgz = subprocess.run(
        ["bash", str(syn_sim / "paketle.sh"), "-o", str(out_tgz)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_tgz.returncode == 0, r_tgz.stderr
    assert out_tgz.is_file()
    with tarfile.open(out_tgz, "r:gz") as tf:
        names = set(tf.getnames())
    assert "sim_deosv2/sim_deosv2_launcher.py" in names
    assert "sim_deosv2/baslat.sh" in names
    assert "sim_deosv2/wsl_kurulum.sh" in names
    assert "sim_deosv2/plugins" in names
    assert "sim_deosv2/ros2_ws/src/araba/package.xml" in names
    assert "sim_deosv2/ros2_ws/src/araba/scripts/demo.py" in names
    assert "sim_deosv2/ros2_ws/otonom_projem/models/m.sdf" in names
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
    assert not any(n.endswith(".so") for n in names)
    assert not any("traffic_light/build" in n or ".build_orig_tl" in n for n in names)

    out_zip = tmp_path / "out" / "pkg.zip"
    r_zip = subprocess.run(
        ["bash", str(syn_sim / "paketle.sh"), "--zip", "-o", str(out_zip)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_zip.returncode == 0, r_zip.stderr
    assert out_zip.is_file()
    with zipfile.ZipFile(out_zip, "r") as zf:
        znames = set(zf.namelist())
    assert "sim_deosv2/sim_deosv2_launcher.py" in znames
    assert "sim_deosv2/ros2_ws/src/araba/package.xml" in znames
    assert "sim_deosv2/ros2_ws/otonom_projem/models/m.sdf" in znames
    assert not any(n.endswith(".so") or "__pycache__" in n for n in znames)

    r_real = subprocess.run(
        ["bash", str(_THIS_DIR / "paketle.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_real.returncode == 0, r_real.stderr
    bundled_araba = str((_THIS_DIR / "ros2_ws" / "src" / "araba").resolve())
    assert (bundled_araba in r_real.stdout) or ("simulation_architecture-1_yuv23/simulation_architecture-main-arch" in r_real.stdout)
    assert "sim_deosv2_portable.tar.gz" in r_real.stdout
