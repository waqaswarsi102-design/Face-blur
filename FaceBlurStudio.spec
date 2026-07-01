# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for Face Blur Studio — single-file Windows exe."""

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

# Collect packages that have non-obvious internal imports or data files
datas_ctk, bins_ctk, hi_ctk = collect_all('customtkinter')
datas_onn, bins_onn, hi_onn = collect_all('onnxruntime')
datas_cv2, bins_cv2, hi_cv2 = collect_all('cv2')
datas_pil, bins_pil, hi_pil = collect_all('PIL')

# Collect insightface data/binaries but NOT its full hidden-import tree
# (which would drag in torch, sklearn, tensorflow, etc.)
datas_ins = collect_data_files('insightface')
bins_ins = []

all_datas = (
    datas_ctk + datas_ins + datas_onn + datas_cv2 + datas_pil
    + [('app/models', 'app/models')]
)
all_binaries = bins_ctk + bins_ins + bins_onn + bins_cv2 + bins_pil
all_hidden = (
    hi_ctk + hi_onn + hi_cv2 + hi_pil
    + collect_submodules('app')
    + collect_submodules('insightface')
    + [
        'tkinter',
        'tkinter.ttk',
        'tkinter.filedialog',
        'tkinter.messagebox',
        'urllib.request',
        'queue',
        'threading',
        'numpy',
        'scipy',
        'scipy.spatial',
    ]
)

# Heavy packages not needed at runtime — keep exe lean
EXCLUDES = [
    'torch', 'torchvision', 'torchaudio',
    'tensorflow', 'tensorflow_core',
    'sklearn', 'scikit_learn',
    'pandas', 'matplotlib',
    'numba', 'llvmlite',
    'sympy',
    'IPython', 'jupyter', 'notebook',
    'pytest',
    'onnx',   # build-time only; onnxruntime is the runtime
]

a = Analysis(
    ['main.py'],
    pathex=['.'],
    binaries=all_binaries,
    datas=all_datas,
    hiddenimports=all_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='FaceBlurStudio',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    windowed=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
