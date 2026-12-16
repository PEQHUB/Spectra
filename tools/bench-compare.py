"""Compare two bench runs per leg, or index bench runs.

  python -I tools/bench-compare.py <base-run> <candidate-run> [--noise 0.1,2%]
  python -I tools/bench-compare.py --index <results-root> [--out <csv>]
  python -I tools/bench-compare.py --append <run-dir> [--out <csv>]

The comparison prints, per leg, the frame interval's p50/p95/p99 and each GPU
pass's p50 with their deltas, marks deltas outside the noise band (--noise:
ms, % of the base, or both, the larger counting; p95/p99 get 5 times the band)
and checks the candidate's passes against GOAL.md's budget. It exits 1 when a
delta is slower than the band or a budget row is over its share, 2 when a run
holds no frame timings.

--index (re)builds <results-root>\\index.csv (or --out) from every run folder
under the root: a folder holding summary.json, or any folder inside a folder
named bench, whose skipped reasons are printed. --append adds one run's line
to the index.csv beside it (tools/bench.ps1 does this after each run).
"""
import argparse
import csv
import json
import os
import re
import sys

# The noise band by default. Eleven same-build pairs of 10-07 and 10-10
# (mall-perf *-base-a/-b, -a1/-a2, rep-base): on the held mall leg the GPU
# p50s moved up to 0.1 ms (1%) and the frame p50 0.09 ms, p95/p99 up to 9%.
# The standard route's flight moves more (GPU p50s up to 12%): give it the
# band its own null A/B measures.
NOISE = '0.1,2%'
TAIL_FACTOR = 5
# A percentile with fewer frames beyond it is a single frame's time (a leg's
# p99 of 180 frames is its second slowest frame) and is not flagged.
TAIL_FRAMES = 10

# GOAL.md's pass budget (ms at a 1920x1080 render, 3840x2160 output) and the
# bench's GPU windows (native/src/frame/frame_gpu_timestamps.h) standing for
# each row. tlasBuild and composite are run-wide: summary.json keeps no leg
# value for them. beforeTrace (the sky's tables, the waves) counts as sky.
BUDGET = [
    ('scene', 0.6, ['tlasBuild', 'entities']),
    ('light', 4.5, ['paths']),
    ('sky', 0.8, ['beforeTrace', 'clouds', 'overlay']),
    ('rr', 2.1, ['reconstruction']),
    ('output', 0.3, ['output', 'composite']),
]
LIGHT_NOTE = ("light: RTXPT's paths: its build, SHaRC's training and resolve, its fill and its\n"
              '  guides (gpu rtxptBuild, rtxptCache, rtxptFill and rtxptGuides above)')

# GPU passes whose p50 the index keeps (summary.json gpu.<pass>Millis).
# reflection and cache are the GLSL tracer's, empty since RTXPT; the rtxpt*
# passes split RTXPT's paths.
INDEX_PASSES = ['wholeFrame', 'tlasBuild', 'trace', 'paths', 'reflection', 'cache', 'clouds', 'overlay',
                'reconstruction', 'output', 'rtxptBuild', 'rtxptCache', 'rtxptFill', 'rtxptGuides']
COLUMNS = (['run', 'stamp', 'route', 'label', 'commit', 'dirty', 'contaminated', 'hwComposition',
            'renderDistance', 'output', 'rayReconstruction', 'outcome', 'frameP50', 'frameP99']
           + [p + 'P50' for p in INDEX_PASSES] + ['gpu', 'driver'])
# Until 10-16 every run said dirty (git status saw the CRLF JNI header); one
# whose dirtyDiff is the hash of an empty git diff HEAD changed no tracked file.
EMPTY_DIFF = 'e3b0c44298fc1c14'


def read_json(path):
    with open(path, encoding='utf-8-sig') as f:  # PowerShell 5.1 writes a BOM.
        return json.load(f)


def load(run_dir):
    """summary.json and launcher.json of a run; raises when summary.json is missing or unreadable."""
    summary = read_json(os.path.join(run_dir, 'summary.json'))
    if not isinstance(summary.get('run'), dict):
        raise ValueError('summary.json has no run')
    try:
        launcher = read_json(os.path.join(run_dir, 'launcher.json'))
    except (OSError, ValueError):
        launcher = {}
    return summary, launcher


def text(value):
    return '' if value is None else str(value).lower() if isinstance(value, bool) else str(value)


def facts(run_dir, summary, launcher):
    """The index line of a run, by column."""
    run = summary['run']
    options = launcher.get('options') or {}
    name = os.path.basename(os.path.normpath(run_dir))
    stamp, rest = (re.match(r'(\d{8}-\d{6})-(.*)$', name) or re.match(r'()(.*)$', name)).groups()
    route = run.get('route') or ''
    label = rest[len(route) + 1:] if rest.startswith(route + '-') else '' if rest == route else rest
    hw = run.get('hwComposition')
    width = run.get('windowWidth') or options.get('overrideWidth')
    height = run.get('windowHeight') or options.get('overrideHeight')
    frame = summary.get('frameIntervalMillis', {}).get('all', {})
    gpu = summary.get('gpu', {})
    machine = launcher.get('gpu') or {}
    row = {
        'run': run_dir, 'stamp': stamp, 'route': route, 'label': label,
        'commit': (launcher.get('commit') or '')[:8],
        'dirty': launcher.get('dirty') and launcher.get('dirtyDiff') != EMPTY_DIFF,
        'contaminated': launcher.get('contaminated'),
        'hwComposition': '0x%X' % hw if isinstance(hw, int) and hw >= 0 else None,
        'renderDistance': run.get('renderDistance') or options.get('renderDistance'),
        'output': '%sx%s' % (width, height) if width and height else None,
        'rayReconstruction': launcher.get('rayReconstruction'), 'outcome': run.get('outcome'),
        'frameP50': frame.get('p50'), 'frameP99': frame.get('p99'),
        'gpu': machine.get('name'), 'driver': machine.get('driver'),
    }
    for p in INDEX_PASSES:
        row[p + 'P50'] = gpu.get(p + 'Millis', {}).get('p50')
    return {k: text(v) for k, v in row.items()}


def index(root, out):
    rows, skipped = [], {}
    for path, dirs, files in os.walk(root):
        bench_child = os.path.basename(os.path.dirname(path)).lower() == 'bench'
        if 'summary.json' not in files and not bench_child:
            continue
        dirs[:] = []
        try:
            row = facts(path, *load(path))
            row['run'] = os.path.relpath(path, root)
            rows.append(row)
            continue
        except FileNotFoundError:
            reason = 'empty folder' if not files else 'pregeneration' if 'pregen.json' in files else 'no summary.json'
        except (ValueError, KeyError, TypeError) as error:
            reason = 'unreadable summary.json (%s)' % type(error).__name__
        skipped.setdefault(reason, []).append(os.path.relpath(path, root))
    rows.sort(key=lambda r: (r['stamp'], r['run']))
    with open(out, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print('indexed %d runs under %s into %s; skipped %d folders' % (
        len(rows), root, out, sum(len(v) for v in skipped.values())))
    for reason, paths in sorted(skipped.items()):
        print('  %s: %d (%s)' % (reason, len(paths), ', '.join(paths[:4]) + (', ...' if len(paths) > 4 else '')))


def append(run_dir, out):
    # An index written with other columns is rebuilt whole, from every run.
    if os.path.exists(out) and os.path.getsize(out) > 0:
        with open(out, newline='', encoding='utf-8') as f:
            header = next(csv.reader(f), [])
        if header != COLUMNS:
            index(os.path.dirname(os.path.abspath(out)), out)
            return
    row = facts(run_dir, *load(run_dir))
    row['run'] = os.path.relpath(run_dir, os.path.dirname(os.path.abspath(out)))
    new = not os.path.exists(out) or os.path.getsize(out) == 0
    with open(out, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(row)
    print('index: %s -> %s' % (row['run'], out))


def gpu_p50(scope):
    """{pass: p50 ms} of a summary.json gpu object (run-wide or one leg's)."""
    return {key[:-6]: stats['p50'] / (1000.0 if key.endswith('Micros') else 1.0)
            for key, stats in scope.items()
            if key.endswith(('Millis', 'Micros')) and isinstance(stats, dict) and stats.get('p50') is not None}


def parse_noise(text):
    """(ms, percent) of a band given as "0.1", "2%" or "0.1,2%"; raises ValueError."""
    ms, pct = 0.0, 0.0
    for part in text.split(','):
        part = part.strip()
        if part.endswith('%'):
            pct = float(part[:-1])
        else:
            ms = float(part)
    return ms, pct


def compare(base_dir, cand_dir, ms, pct):
    runs = []
    for run_dir in (base_dir, cand_dir):
        summary, launcher = load(run_dir)
        if 'byLeg' not in summary.get('frameIntervalMillis', {}):
            print('%s holds no frame timings (outcome %s)' % (run_dir, summary['run'].get('outcome')))
            return 2
        runs.append((summary, facts(run_dir, summary, launcher)))
    (base, bf), (cand, cf) = runs
    for tag, f in (('base', bf), ('candidate', cf)):
        print(' '.join(['%-9s' % tag, os.path.basename(os.path.normpath(f['run'])), f['commit'], f['route'],
                        'RD' + f['renderDistance'], f['output'], 'RR ' + (f['rayReconstruction'] or '-'),
                        'hw ' + (f['hwComposition'] or '-'), 'dirty' if f['dirty'] == 'true' else 'clean',
                        f['gpu'], f['driver']]).rstrip())
    # GOAL.md: a run counts only if clean, uncontaminated, at 0x3 and on its comparison's day.
    faults = ['%s %s' % (tag, why) for tag, f in (('base', bf), ('candidate', cf)) for why, bad in (
        ('dirty', f['dirty'] != 'false'), ('contaminated', f['contaminated'] != 'false'),
        ('not at hwComposition 0x3', f['hwComposition'] != '0x3'))
        if bad]
    faults += ['%s differs' % k for k in ('route', 'renderDistance', 'output', 'rayReconstruction', 'gpu', 'driver')
               if bf[k] != cf[k]]
    faults += ['not the same day'] if bf['stamp'][:8] != cf['stamp'][:8] else []
    if faults:
        print('does not count (GOAL.md): ' + '; '.join(faults))
    print('noise band: max(%g ms, %g%% of base) for p50s, %dx that for p95/p99, which are\n'
          'flagged only with %d frames beyond them in both runs' % (ms, pct, TAIL_FACTOR, TAIL_FRAMES))
    slower, over = 0, 0
    base_legs = base['frameIntervalMillis']['byLeg']
    legs = [leg for leg in cand['frameIntervalMillis']['byLeg'] if leg in base_legs]
    for leg in legs:
        bi, ci = base_legs[leg], cand['frameIntervalMillis']['byLeg'][leg]
        print('\nleg %s: %s -> %s frames\n%-24s %9s %9s %9s' % (
            leg, bi.get('count'), ci.get('count'), '', 'base', 'cand', 'delta'))
        beyond = min(bi.get('count', 0), ci.get('count', 0))
        rows = [('frame ' + q, bi.get(q), ci.get(q), share) for q, share in (('p50', 0), ('p95', 0.05), ('p99', 0.01))]
        bg, cg = (gpu_p50(s.get('gpu', {}).get('byLeg', {}).get(leg, {})) for s in (base, cand))
        rows += [('gpu %s p50' % p, bg[p], cg[p], 0) for p in cg if p in bg and p != 'gap']
        for name, b, c, tail in rows:
            if b is None or c is None or max(b, c) < 0.005:
                continue
            band = max(ms, pct / 100.0 * abs(b)) * (TAIL_FACTOR if tail else 1)
            mark = '' if tail and beyond * tail < TAIL_FRAMES else \
                'SLOWER' if c - b > band else 'faster' if b - c > band else ''
            slower += mark == 'SLOWER'
            print(('  %-22s %9.3f %9.3f %+9.3f %+6.1f%% %s' % (
                name, b, c, c - b, 100.0 * (c - b) / b if b else 0.0, mark)).rstrip())
    wide = gpu_p50(cand.get('gpu', {}))
    print('\nbudget: candidate GPU p50 per leg, ms, against GOAL.md shares (* over)')
    print('  %-7s %5s ' % ('row', 'share') + ''.join('%13s' % leg[:12] for leg in legs) + '  passes')
    for row, share, passes in BUDGET:
        cells = ''
        for leg in legs:
            lg = gpu_p50(cand.get('gpu', {}).get('byLeg', {}).get(leg, {}))
            value = sum(lg.get(p, wide.get(p, 0.0)) for p in passes)
            over += value > share
            cells += '%12.2f%s' % (value, '*' if value > share else ' ')
        print('  %-7s %5.1f ' % (row, share) + cells + '  ' + '+'.join(passes))
    print('  ' + LIGHT_NOTE)
    print('\n%d deltas slower than the noise band, %d budget cells over their share' % (slower, over))
    return 1 if slower or over else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', nargs='*', metavar='RUN_DIR', help='base and candidate run folders')
    parser.add_argument('--noise', default=NOISE, help='band in ms, %% of the base, or both: "0.1,2%%"')
    parser.add_argument('--index', metavar='RESULTS_ROOT')
    parser.add_argument('--append', metavar='RUN_DIR')
    parser.add_argument('--out', metavar='CSV')
    args = parser.parse_args()
    if args.index:
        index(args.index, args.out or os.path.join(args.index, 'index.csv'))
    elif args.append:
        run_dir = os.path.abspath(args.append)
        append(run_dir, args.out or os.path.join(os.path.dirname(run_dir), 'index.csv'))
    elif len(args.runs) == 2:
        try:
            ms, pct = parse_noise(args.noise)
        except ValueError:
            parser.error('--noise takes ms, a percentage or both, as "0.1,2%%", not %r' % args.noise)
        return compare(args.runs[0], args.runs[1], ms, pct)
    else:
        parser.error('give a base and a candidate run, --index or --append')


if __name__ == '__main__':
    sys.exit(main())
