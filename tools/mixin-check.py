#!/usr/bin/env python3
"""Checks the mod's mixins against a Minecraft jar without launching the game.

usage: python tools/mixin-check.py <minecraft-merged.jar> [--old <older jar>]

Each mixin's injector selectors, @At targets (INVOKE, FIELD, NEW; ordinal, require, allow), @Constant,
@Shadow, @Accessor and @Invoker are resolved in its target class's bytecode (javap -c -p -s) and printed
OK or MISSING. With --old, a targeted method whose bytecode or overloads differ from the older jar's is
printed CHANGED: a renumbered lambda or a moved call shows there. Exits 1 if anything is MISSING.
"""
import os, re, shutil, subprocess, sys, zipfile

MIXINS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'mod/src/main/java/renderer/mixin')
PRIM = dict(void='V', boolean='Z', byte='B', char='C', short='S', int='I', long='J', float='F', double='D')
LANG = {'String', 'Object', 'Integer', 'Long', 'Float', 'Double', 'Boolean', 'Runnable', 'Throwable', 'Class'}
ARGS = r'\(((?:[^()"]|"[^"]*"|\((?:[^()"]|"[^"]*")*\))*)\)'  # an annotation's arguments, one level nested
EXPR = r'(?:"[^"]*"|\w+)(?:\s*\+\s*(?:"[^"]*"|\w+))*'  # string literals and constants joined by +
INJECTORS = (r'@(Inject|Redirect|ModifyVariable|ModifyArgs?|ModifyConstant|ModifyReturnValue|'
             r'ModifyExpressionValue|WrapOperation|WrapWithCondition)\s*' + ARGS)
JAVAP = shutil.which('javap', path=os.path.join(os.environ.get('JAVA_HOME', ''), 'bin')) or shutil.which('javap')


def value(expr, consts):
    return ''.join(s or consts.get(c, '') for s, c in re.findall(r'"([^"]*)"|(\w+)', expr))


def attr(args, key, consts):  # the values of key = EXPR or key = {EXPR, ...}
    m = re.search(rf'\b{key}\s*=\s*(\{{[^}}]*\}}|{EXPR})', args)
    return [value(x, consts) for x in m[1].strip('{}').split(',') if x.strip()] if m else []


def ungeneric(s):
    return ungeneric(re.sub(r'<[^<>]*>', '', s)) if '<' in s else s


def internal(fq):  # a.b.Outer.Inner -> a/b/Outer$Inner
    parts = fq.split('.')
    top = next((i for i, p in enumerate(parts) if p[:1].isupper()), len(parts) - 1)
    return '/'.join(parts[:top + 1]) + ''.join('$' + p for p in parts[top + 1:])


def jdesc(t, imports):  # a source type as a descriptor; None when its class is not imported
    t = ungeneric(t).strip()
    base, first = t.replace('[]', '').replace('...', '').strip(), t.split('.')[0].split('[')[0]
    if base in PRIM: d = PRIM[base]
    elif first in imports: d = 'L' + internal(imports[first] + base[len(first):]) + ';'
    elif first in LANG: d = 'Ljava/lang/' + base + ';'
    elif first[:1].islower(): d = 'L' + internal(base) + ';'
    else: return None
    return '[' * (t.count('[]') + t.count('...')) + d


def parse_decl(decl, imports):  # -> name, descriptor, return type, parameter types (None for a field)
    decl = ungeneric(re.sub(r'@\w+(\s*\([^)]*\))?|\b(public|protected|private|static|final|abstract|native|'
                            r'synchronized|transient|volatile)\b', ' ', decl))
    if '(' not in decl:
        typ, name = decl.split('=')[0].split()[-2:]
        return name, jdesc(typ, imports), typ, None
    head, params = decl.split('(', 1)
    ret, name = head.split()[-2:]
    ps = [p.split()[-2] for p in params.rsplit(')', 1)[0].split(',') if p.strip()]
    ds = [jdesc(x, imports) for x in ps + [ret]]
    return name, None if None in ds else '(' + ''.join(ds[:-1]) + ')' + ds[-1], ret, ps


class Jar:
    def __init__(self, path):
        self.path, self.names, self.cache = path, set(zipfile.ZipFile(path).namelist()), {}

    def cls(self, name):
        if name not in self.cache:
            self.cache[name] = self.javap(name) if name + '.class' in self.names else None
        return self.cache[name]

    def javap(self, name):
        out = subprocess.run([JAVAP, '-c', '-p', '-s', '-cp', self.path, name.replace('/', '.')],
                             capture_output=True, text=True, encoding='utf-8', errors='replace').stdout
        cls, member, decl = dict(fields={}, methods=[], supers=[]), None, None
        for line in out.splitlines():
            head = re.match(r'[^ ].*?\b(?:class|interface|enum) [\w.$]+(.*)', line)
            if head and not line.startswith('Compiled'):
                cls['supers'] = [internal(t) for t in re.findall(r'[\w.$]+', ungeneric(head[1]))
                                 if t not in ('extends', 'implements')]
            elif re.match(r'  \S', line):
                decl, member = line.strip(), None
            elif line.startswith('    descriptor: '):
                desc = line.split(': ', 1)[1].strip()
                if not desc.startswith('('):
                    cls['fields'][re.search(r'([\w$]+);$', decl)[1]] = desc
                    continue
                n = re.search(r'([\w$]+)\(', decl)
                n = '<clinit>' if not n else '<init>' if n[1] == name.split('/')[-1] else n[1]
                member = dict(name=n, desc=desc, code=[], refs=[])
                cls['methods'].append(member)
            elif member and re.match(r'\s+\d+: ', line):
                op, _, rest = line.split(': ', 1)[1].partition(' ')
                member['code'].append(re.sub(r'#\d+(,\s*\d+)?|\s+', ' ', op + ' ' + rest).strip())
                ref = re.search(r'// (?:Method|InterfaceMethod|Field|class) (.*)', rest)
                r = ref[1].replace('"', '') if ref else rest.split('//')[0].strip()
                if ref and ':' in r and '.' not in r.split(':')[0]: r = name + '.' + r  # javap omits its class
                member['refs'].append((op, r, rest))
        return cls

    def methods(self, cls, name, desc=None):
        return [x for x in (self.cls(cls) or {'methods': []})['methods']
                if x['name'] == name and desc in (None, x['desc'])]

    def find(self, cls, kind, name, desc):  # the class, or the super, that declares the member
        c = self.cls(cls) or {'fields': {}, 'supers': []}
        if kind == 'method' and self.methods(cls, name, desc): return cls
        if kind == 'field' and name in c['fields'] and desc in (None, c['fields'][name]): return cls
        return next((f for s in c['supers'] for f in [self.find(s, kind, name, desc)] if f), None)


def hits(method, kind, target):  # how often the method's bytecode holds the injection point
    refs = method['refs']
    if kind == 'NEW': return sum(op == 'new' and r == target.strip('L;') for op, r, _ in refs)
    if kind == 'CONSTANT':
        return sum(op == 'iconst_' + target or (op in ('bipush', 'sipush') and r == target)
                   or (op.startswith('ldc') and rest.endswith('int ' + target)) for op, r, rest in refs)
    m, ops = re.match(r'L([^;]+);([^(:]+):?(.*)', target), ('get', 'put') if kind == 'FIELD' else ('invoke',)
    return sum(op.startswith(ops) and r == f'{m[1]}.{m[2]}:{m[3]}' for op, r, _ in refs) if m else 0


def check(jar, old):
    missing, targeted, mixins = 0, set(), 0
    for file in sorted(f for f in os.listdir(MIXINS) if f.endswith('.java')):
        src = re.sub(r'"(?:[^"\\\n]|\\.)*"|//[^\n]*|/\*.*?\*/', lambda m: m[0] if m[0][0] == '"' else ' ',
                     open(os.path.join(MIXINS, file), encoding='utf-8').read(), flags=re.S)
        imports = {i.split('.')[-1]: i for i in re.findall(r'^import\s+([\w.]+)\s*;', src, re.M)}
        consts, mixin = {}, re.search(r'@Mixin\s*' + ARGS, src)
        for k, v in re.findall(rf'static\s+final\s+String\s+(\w+)\s*=\s*({EXPR})\s*;', src):
            consts[k] = value(v, consts)
        if not mixin: continue
        mixins += 1
        targets = attr(mixin[1], 'targets', {}) + [imports[c.split('.')[0]] + c[len(c.split('.')[0]):]
                                                    for c in re.findall(r'([\w.]+)\.class', mixin[1])]

        def out(ok, what):
            nonlocal missing
            missing += not ok
            print(('OK      ' if ok else 'MISSING ') + file[:-5].ljust(40) + what)

        for cls in map(internal, targets):
            out(jar.cls(cls), cls)
            for m in re.finditer(INJECTORS, src) if jar.cls(cls) else []:
                total = 0
                for sel in attr(m[2], 'method', consts):
                    found = jar.methods(cls, *re.match(r'([^(]+)(\(.*)?', sel).groups())
                    out(found, f'  {sel} [{m[1]}]')
                    targeted |= {(cls, x['name'], x['desc']) for x in found}
                    for at in re.finditer(r'@(At|Constant)\s*' + ARGS, m[2]):
                        kind = 'CONSTANT' if at[1] == 'Constant' else (re.search(r'"([A-Z_]+)"', at[2]) or [0, ''])[1]
                        target = attr(at[2], 'target', consts) or re.findall(r'intValue\s*=\s*(-?\d+)', at[2])
                        if not target: continue
                        n = sum(hits(x, kind, target[0]) for x in found)
                        ordinal, total = int((re.findall(r'ordinal\s*=\s*(\d+)', at[2]) or [0])[0]), total + n
                        out(n > ordinal, f'    {kind} {target[0]} x{n}' + (f' ordinal {ordinal}' if ordinal else ''))
                req, allow = (re.findall(rf'\b{k}\s*=\s*(\d+)', m[2]) for k in ('require', 'allow'))
                if req or allow:
                    out(int((req or [1])[0]) <= total <= int((allow or [total])[0]),
                        f"    require {''.join(req) or '-'} allow {''.join(allow) or '-'}: {total} points")
            for m in re.finditer(r'@(Shadow|Accessor|Invoker)\b(?:\s*' + ARGS + ')?', src) if jar.cls(cls) else []:
                end = min(x for x in (src.find(';', m.end()), src.find('{', m.end())) if x >= 0)
                name, desc, ret, ps = parse_decl(src[m.end():end], imports)
                kind = 'field' if ps is None or m[1] == 'Accessor' else 'method'
                if m[1] != 'Shadow':
                    name = value(m[2], consts) if m[2] else re.sub(r'^(get|is|set|call|invoke)(.)',
                                                                  lambda g: g[2].lower(), name)
                if m[1] == 'Accessor': desc = jdesc(ps[0] if ret == 'void' and ps else ret, imports)
                where = jar.find(cls, kind, name, desc)
                out(where, f'  {name}{":" * (kind == "field")}{desc or " (name only)"} [@{m[1]}]'
                    + (f' in {where}' if where not in (None, cls) else ''))
    print(f'{mixins} mixins, {missing} missing')
    for cls, name, desc in sorted(targeted) if old else []:
        before, after = old.methods(cls, name, desc), jar.methods(cls, name, desc)
        overloads = {x['desc'] for x in old.methods(cls, name)} != {x['desc'] for x in jar.methods(cls, name)}
        if not before or before[0]['code'] != after[0]['code'] or overloads:
            print(f'CHANGED {cls}.{name}{desc}' + (' (overloads differ)' if overloads else ''))
    if old: print(f'{len(targeted)} targeted methods compared with {old.path}')
    return missing


if __name__ == '__main__':
    old = sys.argv[sys.argv.index('--old') + 1] if '--old' in sys.argv else None
    sys.exit(1 if check(Jar(sys.argv[1]), old and Jar(old)) else 0)
