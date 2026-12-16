"""Rebuilds Spectra's DLSS Frame Generation kernels (native/kernels/dlssg).

  python -I tools/dlssg-kernels.py            rebuild into a temporary folder and
                                              compare each cubin's SASS with the
                                              committed one
  python -I tools/dlssg-kernels.py --write    replace the committed cubins

The committed cubins are the ones whose output was compared byte for byte
with NVIDIA's; a rebuilt cubin differs from them only in ptxas's note (its
command line), so the SASS is what is compared. CUDA 13.4 (nvcc, ptxas,
cuobjdump) and the Visual C++ build tools are required.

blend reads DLSS-G's D3D12 texture handles, whose high 32 bits are the
sampler: nvcc's unified texture mode drops them, so it is built from PTX
retargeted to texmode_independent, each texture fetch passing handle >> 32
as its sampler. network, the network's layers, is built with C++17 and
without -ftz, as the compared cubin was.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'native', 'kernels', 'dlssg')
CUDA_BIN = os.path.join(os.environ.get('CUDA_PATH', r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4'), 'bin')
NVCC = os.path.join(CUDA_BIN, 'nvcc.exe')
PTXAS = os.path.join(CUDA_BIN, 'ptxas.exe')
CUOBJDUMP = os.path.join(CUDA_BIN, 'cuobjdump.exe')
VCVARS = os.environ.get('RADSER2_VCVARS', r'C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat')

# (source, cubin, nvcc's options, or None for blend's independent texture mode)
KERNELS = [
    ('blend.cu', 'blend.cubin', None),
    ('pull.cu', 'pull.cubin', '-O3 -ftz=true'),
    ('interm_scatter.cu', 'interm_scatter.cubin', '-O3 -ftz=true'),
    ('push_fine.cu', 'push_fine.cubin', '-O3 -ftz=true'),
    ('network.cu', 'network.cubin', '-O3 -std=c++17'),
]


def nvcc(args):
    with tempfile.TemporaryDirectory() as scratch:
        script = os.path.join(scratch, 'nvcc.bat')
        with open(script, 'w') as f:
            f.write(f'@echo off\r\ncall "{VCVARS}" >nul\r\n"{NVCC}" {args}\r\n')
        result = subprocess.run(['cmd', '/c', script], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f'nvcc {args}\n{result.stdout}{result.stderr}')


def independent(source, cubin, scratch):
    raw = os.path.join(scratch, 'raw.ptx')
    nvcc(f'-arch=compute_120 --ptx -O3 -ftz=true -I"{ROOT}" "{source}" -o "{raw}"')
    with open(raw) as f:
        ptx = f.read()
    ptx = re.sub(r'\.target\s+sm_120\b', '.target sm_120, texmode_independent', ptx, count=1)

    def fetch(m):
        return f'{{ .reg .b64 %_s; shr.b64 %_s, {m.group(3)}, 32; {m.group(1)} {m.group(2)}, [{m.group(3)}, %_s, {m.group(4)}]; }}'

    def base(m):
        return (f'{{ .reg .b64 %_s; shr.b64 %_s, {m.group(2)}, 32; '
                f'tex.level.2d.v4.f32.s32 {m.group(1)}, [{m.group(2)}, %_s, {m.group(3)}], 0; }}')

    ptx, fetches = re.subn(
        r'(tex\.2d\.v4\.f32\.f32|tld4\.[rgba]\.2d\.v4\.f32\.f32)\s*(\{[^}]+\}),\s*\[([^,\]]+),\s*(\{[^}]+\})\];', fetch, ptx)
    ptx, bases = re.subn(r'tex\.base\.2d\.v4\.f32\.s32\s*(\{[^}]+\}),\s*\[([^,\]]+),\s*(\{[^}]+\})\];', base, ptx)
    if fetches + bases == 0:
        sys.exit(f'{source}: no texture fetch to give a sampler')
    patched = os.path.join(scratch, 'independent.ptx')
    with open(patched, 'w') as f:
        f.write(ptx)
    result = subprocess.run([PTXAS, '-arch=sm_120', '-O3', patched, '-o', cubin], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f'ptxas {patched}\n{result.stdout}{result.stderr}')


def sass(cubin):
    return subprocess.check_output([CUOBJDUMP, '-sass', cubin], text=True)


def main():
    write = '--write' in sys.argv[1:]
    different = []
    with tempfile.TemporaryDirectory() as scratch:
        for source, cubin, options in KERNELS:
            built = os.path.join(scratch, cubin)
            if options is None:
                independent(os.path.join(ROOT, source), built, scratch)
            else:
                nvcc(f'-arch=sm_120 --cubin {options} -I"{ROOT}" "{os.path.join(ROOT, source)}" -o "{built}"')
            committed = os.path.join(ROOT, cubin)
            same = os.path.exists(committed) and sass(built) == sass(committed)
            print(f'{cubin}: {"same SASS" if same else "different SASS"}')
            if write:
                shutil.copyfile(built, committed)
            elif not same:
                different.append(cubin)
    if different:
        sys.exit(f'{len(different)} cubin(s) differ from their sources; --write replaces them')


if __name__ == '__main__':
    main()
