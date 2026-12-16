"""Shader variants, captures and timings in a held bench session (Bench.java's serve step).

A serve route holds the game at its pose and takes requests through the run's folder,
results\\bench\\<stamp>-<route>\\swap, until a file named quit appears there or none comes for 15 minutes:
    powershell -ExecutionPolicy Bypass -File tools/bench.ps1 -Route clouds-serve -PlayerSettings
        [-Set "sky.clear_weather=2;graphics.cloud_quality=ultra"]
clouds-serve holds the camera above the clouds route's clouds; storm-serve and mall-serve hold their own scenes;
scene-serve the owner's view at the lake (-Template "C:\\RADSER2\\.tmp\\bench-worlds\\RADSER2 Lake").
Run it inside a gpu lease, as every GPU use is.

swap.py variant <name> [--from <variant>] [<edits> ...]
    Copies native/shaders (or variant <from>'s sources) to .tmp/swap/<name>/src, applies each edits file and
    compiles there, as the build does, the stages the clouds are drawn with: overlay, cloud_march (High's
    march), cloud_shadow and cloud_environment. Prints the variant's folder. An edits file holds blocks split
    by a line '=====': a shader's file name on the first line, then the text to replace, a line '-----' and
    its replacement.
swap.py shot <session> <name> [--variant <folder>] [--place x,y,z,yaw,pitch] [--command "<command>"]
             [--set "<id=value;...>"] [--settle <seconds>]
    Holds the variant (the build's shaders without --variant), moves the camera, runs a server command (a
    time of day: "time set 10500"), applies Spectra settings as bench.ps1 -Set does, waits --settle seconds
    (3) for the picture to settle and captures <session>\\swap\\<name>.dds (HDR output) or <name>.png (SDR);
    prints its path.
swap.py set <session> <name> "<id=value;...>"
    Applies Spectra settings as bench.ps1 -Set does, live; the frames from then to the next request are the run's
    leg serve-<name> (timeline.csv, gpu.csv), so settings switched in turns are timed against each other. Prints
    the leg's name and Spectra Boost's counts as it began (RendererNative.BOOST_*).
swap.py time <session> <name> <label>=<folder> [<label>=<folder> ...] [--rounds 4] [--seconds 2]
             [--warmup 1]
    Times the variants against each other in turns, A B then B A each round, after --warmup seconds on each,
    and prints each one's GPU medians. An empty folder names the build's shaders.
swap.py wait <session> [<seconds>]
    Waits until the session serves (150 s at most).
swap.py quit <session>
swap.py sheet <out.jpg> <tile width> <columns> <white nits> <capture.dds>[@x,y,w,h] ...
    Captures (HDR10: PQ, BT.2020) as one SDR sheet a person can judge: <white nits> lands at mid-white,
    with a soft shoulder from 0.6 of it; @x,y,w,h crops a capture's full-resolution pixels first.
"""
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VARIANTS = os.path.join(ROOT, '.tmp', 'swap')
# Each stage as native/CMakeLists.txt compiles it: the stage's name in a variant's folder
# (world_rt_pipeline_cache.cpp, create_stage_module), its source and its define.
STAGES = (
    ('overlay', 'world_rt.rgen', 'OVERLAY'),
    ('cloud_march', 'world_rt_cloud_march.comp', None),
    ('cloud_shadow', 'world_rt.rgen', 'CLOUD_SHADOW'),
    ('cloud_environment', 'world_rt.rgen', 'CLOUD_ENV'),
)


def sdk_tool(name):
    sdk = os.environ.get('VULKAN_SDK')
    candidates = [os.path.join(sdk, 'Bin', name + '.exe')] if sdk else []
    found = shutil.which(name)
    if found:
        candidates.append(found)
    candidates.append('C:/VulkanSDK/1.4.350.0/Bin/' + name + '.exe')
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise SystemExit(name + ' not found: install the Vulkan SDK or set VULKAN_SDK')


def apply_edits(source, edits):
    text = open(edits, encoding='utf-8').read().replace('\r\n', '\n')
    for block in text.split('\n=====\n'):
        if not block.strip():
            continue
        header, _, rest = block.partition('\n')
        old, _, new = rest.partition('\n-----\n')
        if new.endswith('\n') and not old.endswith('\n'):
            new = new[:-1]
        path = os.path.join(source, header.strip())
        data = open(path, 'rb').read().decode('utf-8').replace('\r\n', '\n')
        if data.count(old) != 1 and data.count(old.rstrip('\n')) == 1:
            old, new = old.rstrip('\n'), new.rstrip('\n')
        if data.count(old) != 1:
            print('EDIT does not match once (%d times): %s: %s' % (data.count(old), header.strip(), old[:80]))
            return False
        open(path, 'wb').write(data.replace(old, new).encode('utf-8'))
    return True


def variant(args):
    name, base, edits = args[0], None, []
    rest = args[1:]
    while rest:
        if rest[0] == '--from':
            base, rest = rest[1], rest[2:]
        else:
            edits.append(rest[0])
            rest = rest[1:]
    target = os.path.join(VARIANTS, name)
    source = os.path.join(target, 'src')
    origin = os.path.join(VARIANTS, base, 'src') if base else os.path.join(ROOT, 'native', 'shaders')
    if os.path.abspath(origin).startswith(os.path.abspath(target)):
        print('a variant cannot be made from itself')
        return 1
    if os.path.exists(target):
        shutil.rmtree(target)
    shutil.copytree(origin, source, ignore=shutil.ignore_patterns('rtxpt', '*.hlsl', '*.hlsli'))
    for edit in edits:
        if not apply_edits(source, edit):
            return 1
    glslc = sdk_tool('glslc')
    validator = sdk_tool('spirv-val')
    for stage, file, define in STAGES:
        output = os.path.join(target, stage + '.spv')
        command = [glslc, '--target-env=vulkan1.3'] + (['-D%s=1' % define] if define else []) \
            + ['-I', source, os.path.join(source, file), '-o', output]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode == 0:
            done = subprocess.run([validator, '--target-env', 'vulkan1.3', output], capture_output=True, text=True)
        if done.returncode != 0:
            print(stage, 'failed:', (done.stdout + done.stderr)[-3000:])
            return 1
    print(target.replace('\\', '/'))
    return 0


def request(session, body, done, seconds):
    """Writes the request and waits for its result; returns the result, or None past `seconds`."""
    swap = os.path.join(session, 'swap')
    result = os.path.join(swap, 'result-%s.json' % body['id'])
    if os.path.exists(result):
        os.remove(result)
    temp = os.path.join(swap, 'request.tmp')
    with open(temp, 'w', encoding='utf-8') as handle:
        json.dump(body, handle)
    os.replace(temp, os.path.join(swap, 'request.json'))
    deadline = time.time() + seconds
    while time.time() < deadline:
        if os.path.exists(result):
            time.sleep(0.3)
            answer = json.load(open(result, encoding='utf-8'))
            if 'error' in answer or done(answer):
                return answer
        time.sleep(0.25)
    return None


def shot(args):
    session, name = args[0], args[1]
    body = {'id': name, 'rounds': 0, 'capture': name, 'variants': {'v': ''}}
    options = dict(zip(args[2::2], args[3::2]))
    if '--variant' in options:
        body['variants'] = {'v': os.path.abspath(options['--variant'])}
    if '--place' in options:
        body['place'] = [float(value) for value in options['--place'].split(',')]
    if '--command' in options:
        body['command'] = options['--command']
    if '--set' in options:
        body['set'] = options['--set']
    if '--settle' in options:
        body['settleSeconds'] = float(options['--settle'])
    captures = [os.path.join(session, 'swap', name + extension) for extension in ('.dds', '.png')]
    for capture in captures:
        if os.path.exists(capture):
            os.remove(capture)
    sizes = {}

    def written(_):
        # Whole once its size holds between two looks.
        for capture in captures:
            size = os.path.getsize(capture) if os.path.exists(capture) else 0
            if size > 100000 and sizes.get(capture) == size:
                return True
            sizes[capture] = size
        return False

    answer = request(session, body, written, 90.0)
    if answer is None:
        print('TIMEOUT waiting for', name)
        return 2
    if 'error' in answer:
        print('ERROR', answer['error'])
        return 1
    print(next(capture for capture in captures if os.path.exists(capture)).replace('\\', '/'))
    return 0


def settings(args):
    session, name, pairs = args[0], args[1], args[2]
    answer = request(session, {'id': name, 'rounds': 0, 'variants': {'v': ''}, 'set': pairs}, lambda _: True, 60.0)
    if answer is None:
        print('TIMEOUT waiting for', name)
        return 2
    if 'error' in answer:
        print('ERROR', answer['error'])
        return 1
    print('serve-' + name, json.dumps(answer.get('boost')))
    return 0


def timing(args):
    session, name = args[0], args[1]
    variants = {}
    options = {}
    rest = args[2:]
    while rest:
        if rest[0].startswith('--'):
            options[rest[0]] = float(rest[1])
            rest = rest[2:]
        else:
            label, _, folder = rest[0].partition('=')
            variants[label] = os.path.abspath(folder) if folder else ''
            rest = rest[1:]
    rounds = int(options.get('--rounds', 4))
    seconds = options.get('--seconds', 2.0)
    warmup = options.get('--warmup', 1.0)
    body = {'id': name, 'variants': variants, 'rounds': rounds, 'seconds': seconds, 'warmupSeconds': warmup}
    wait = 120.0 + rounds * len(variants) * (seconds + warmup + 2.0)
    answer = request(session, body, lambda result: 'variants' in result, wait)
    if answer is None:
        print('TIMEOUT waiting for', name)
        return 2
    if 'error' in answer:
        print('ERROR', answer['error'])
        return 1
    for label, held in answer['variants'].items():
        cells = []
        for key, value in held.get('gpu', {}).items():
            median = value.get('p50') if isinstance(value, dict) else value
            if isinstance(median, (int, float)):
                cells.append('%s %.3f' % (key.replace('Millis', ''), median))
        print('%-12s %s' % (label, '  '.join(cells)))
    return 0


def sheet(args):
    import numpy as np
    from PIL import Image, ImageDraw

    def load(path):
        raw = np.fromfile(path, dtype=np.uint8)
        height = int(np.frombuffer(raw[12:16].tobytes(), dtype='<u4')[0])
        width = int(np.frombuffer(raw[16:20].tobytes(), dtype='<u4')[0])
        words = np.frombuffer(raw[148:148 + width * height * 4].tobytes(), dtype='<u4').reshape(height, width)
        rgb = np.stack([(words >> shift) & 0x3FF for shift in (0, 10, 20)], axis=-1).astype(np.float32) / 1023.0
        m1, m2, c1, c2, c3 = 2610 / 16384, 2523 / 4096 * 128, 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
        powed = np.power(rgb, 1.0 / m2)
        linear = 10000.0 * np.power(np.maximum(powed - c1, 0.0) / (c2 - c3 * powed), 1.0 / m1)
        to709 = np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]],
                         dtype=np.float32)
        return np.maximum(linear @ to709.T, 0.0)

    def picture(linear, white):
        x = linear / white
        knee = 0.6
        over = np.maximum(x - knee, 0.0)
        x = np.where(x > knee, knee + (1.0 - knee) * over / (over + (1.0 - knee)), x)
        srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-9), 1 / 2.4) - 0.055)
        return Image.fromarray((np.clip(srgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))

    out, width, columns, white = args[0], int(args[1]), int(args[2]), float(args[3])
    tiles = []
    labels = []
    for item in args[4:]:
        name, _, crop = item.partition('@')
        image = picture(load(name), white)
        if crop:
            x, y, w, h = (int(value) for value in crop.split(','))
            image = image.crop((x, y, x + w, y + h))
        tiles.append(image.resize((width, round(image.height * width / image.width)), Image.LANCZOS))
        labels.append(os.path.splitext(os.path.basename(name))[0])
    height = max(tile.height for tile in tiles)
    rows = (len(tiles) + columns - 1) // columns
    canvas = Image.new('RGB', (width * columns, height * rows), 'black')
    draw = ImageDraw.Draw(canvas)
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        x, y = (i % columns) * width, (i // columns) * height
        canvas.paste(tile, (x, y))
        draw.rectangle([x, y, x + 7 * len(label) + 8, y + 14], fill='black')
        draw.text((x + 4, y + 1), label, fill='yellow')
    canvas.save(out, quality=92)
    print(out, canvas.size)
    return 0


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    command, args = sys.argv[1], sys.argv[2:]
    if command == 'variant':
        return variant(args)
    if command == 'shot':
        return shot(args)
    if command == 'set':
        return settings(args)
    if command == 'time':
        return timing(args)
    if command == 'sheet':
        return sheet(args)
    if command == 'wait':
        deadline = time.time() + (float(args[1]) if len(args) > 1 else 150.0)
        while time.time() < deadline:
            if os.path.exists(os.path.join(args[0], 'swap', 'serving.json')):
                print('serving')
                return 0
            time.sleep(0.5)
        print('not serving yet')
        return 2
    if command == 'quit':
        open(os.path.join(args[0], 'swap', 'quit'), 'w').close()
        return 0
    print(__doc__)
    return 1


if __name__ == '__main__':
    sys.exit(main())
