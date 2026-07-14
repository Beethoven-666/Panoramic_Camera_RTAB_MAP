import os
import sys
import subprocess
from pathlib import Path

def get_project_root() -> Path:
    # 1. If frozen (PyInstaller), sys.executable is the path to the executable
    if getattr(sys, 'frozen', False):
        exe_path = Path(sys.executable).resolve()
        # The exe is at project_root/native/rtabmap_native_bridge/rtabmap_native_bridge.exe
        # Go up 3 levels to reach project_root
        root_dir = exe_path.parent.parent.parent
        if (root_dir / "environment.yml").exists() or (root_dir / "pyproject.toml").exists():
            return root_dir

    # 2. Otherwise use __file__
    current_dir = Path(__file__).resolve().parent
    root_dir = current_dir
    for _ in range(5):
        if (root_dir / "environment.yml").exists() or (root_dir / "pyproject.toml").exists():
            return root_dir
        root_dir = root_dir.parent
    return root_dir

def find_python(root_dir: Path) -> str:
    # 0. Check PARENT_PYTHON_EXE environment variable first (if it satisfies dependencies)
    parent_python = os.environ.get("PARENT_PYTHON_EXE")
    if parent_python and Path(parent_python).exists():
        try:
            # Run a fast sanity check to verify cv2 and open3d are importable
            subprocess.run(
                [parent_python, "-c", "import cv2, open3d"],
                capture_output=True,
                check=True,
                timeout=2
            )
            return parent_python
        except Exception:
            # Parent Python environment lacks dependencies, fallback to search list
            pass

    # 1. Check workspace local .conda environment
    local_conda = root_dir / ".conda" / "python.exe"
    if local_conda.exists():
        return str(local_conda)
        
    # Check pre-configured target conda environments
    for p in [
        "D:/Panoramic_Camera_RTAB_MAP/.conda/python.exe",
        "D:/Panoramic_Camera/.conda/python.exe"
    ]:
        target_conda = Path(p)
        if target_conda.exists():
            return str(target_conda)
        
    # 2. Check CONDA_PREFIX
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        conda_python = Path(conda_prefix) / "python.exe"
        if conda_python.exists():
            return str(conda_python)
            
    # 3. Check Anaconda Orbbec env
    orbbec_env = Path("D:/anaconda3/envs/Orbbec/python.exe")
    if orbbec_env.exists():
        return str(orbbec_env)
        
    # 4. Check typical Anaconda path
    base_conda = Path("D:/anaconda3/python.exe")
    if base_conda.exists():
        return str(base_conda)
        
    # 5. Check if 'python' is in PATH
    try:
        # On Windows, 'where python' returns path(s)
        output = subprocess.check_output("where python", shell=True, text=True)
        paths = [p.strip() for p in output.split("\n") if p.strip()]
        if paths:
            return paths[0]
    except Exception:
        pass
        
    # Fallback to sys.executable
    return sys.executable

def main():
    root_dir = get_project_root()
    python_exe = find_python(root_dir)
    
    # Run the implementation script from the module
    cmd = [
        python_exe,
        "-m", "panorama_demo.rtabmap_native_bridge_impl"
    ] + sys.argv[1:]
    
    env = os.environ.copy()
    src_dir = str((root_dir / "src").resolve())
    if "PYTHONPATH" in env:
        env["PYTHONPATH"] = src_dir + os.pathsep + env["PYTHONPATH"]
    else:
        env["PYTHONPATH"] = src_dir
    
    try:
        # Inherit stdin, stdout, stderr and exit code
        print(f"rtabmap_native_bridge_loader: Running cmd={cmd}", file=sys.stderr)
        res = subprocess.run(cmd, env=env, check=False)
        sys.exit(res.returncode)
    except Exception as exc:
        print(f"rtabmap_native_bridge_loader error: {exc}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
