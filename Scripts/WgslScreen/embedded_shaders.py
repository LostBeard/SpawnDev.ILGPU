"""The shaders that a library carries in its DLL (SpawnDevPrecompilePackaging = Embedded), read without .NET and without a GPU.

    py -3 embedded_shaders.py <library.dll or .nupkg> [folder]     lists them; with a folder, writes each into a file of its own

or, from another script:   bundle = embedded_shaders.read(path);  bundle['Entries'][0]['Source'], ['Binary'], ['Meta'], ['Wildcards']

Reads both formats: the packed one of SpawnDev.ILGPU 5.4.98 and later (EmbeddedShaderBundles.cs describes it), and the JSON of the versions before.
"""
import base64, gzip, json, os, re, struct, sys, zipfile

MAGIC, JSON_START = b'SDSHADE1', b'{"CodegenVersion"'


def _packed(data, at):
    """The bundle whose magic is at `at`, or None: the eight letters can also stand in code that only knows the format."""
    head = at + len(MAGIC)
    if head + 8 > len(data): return None
    index_length, count = struct.unpack_from('<ii', data, head)
    table, first = head + 8, head + 8 + 16 * count
    if count < 0 or index_length <= 0 or first + index_length > len(data) or data[first:first + 2] != b'\x1f\x8b': return None
    bundle = json.loads(gzip.decompress(data[first:first + index_length]))
    if len(bundle['Entries']) != count: raise ValueError(f'the index names {len(bundle["Entries"])} shaders, the table {count}')
    at = first + index_length
    for i, entry in enumerate(bundle['Entries']):
        text_packed, text, module_packed, module = struct.unpack_from('<iiii', data, table + 16 * i)
        for name, packed, length in (('Source', text_packed, text), ('Binary', module_packed, module)):
            if packed < 0: continue
            content = gzip.decompress(data[at:at + packed]); at += packed
            if len(content) != length: raise ValueError(f'shader {i}: {len(content)} bytes unpacked, {length} expected')
            entry[name] = content.decode('utf-8') if name == 'Source' else content
    return bundle


def read(path):
    """The bundle as a dictionary, or None when the library has no embedded shaders. A package is searched for the DLL that has them."""
    if path.lower().endswith('.nupkg'):
        with zipfile.ZipFile(path) as z:
            blobs = [z.read(n) for n in z.namelist() if re.fullmatch(r'lib/[^/]+/[^/]+\.dll', n)]
    else:
        with open(path, 'rb') as f: blobs = [f.read()]
    for data in blobs:
        for m in re.finditer(re.escape(MAGIC), data):
            bundle = _packed(data, m.start())
            if bundle: return bundle
        at = data.find(JSON_START)
        if at >= 0:
            # the text is decoded only as far as it is one: what follows it in the DLL is not text
            bundle, _ = json.JSONDecoder().raw_decode(data[at:].decode('utf-8', 'ignore'))
            for entry in bundle['Entries']:
                if entry.get('Binary'): entry['Binary'] = base64.b64decode(entry['Binary'])
            return bundle
    return None


def main():
    if len(sys.argv) < 2: sys.exit(__doc__)
    bundle = read(sys.argv[1])
    if not bundle: sys.exit(f'no embedded shaders in {sys.argv[1]}')
    out = sys.argv[2] if len(sys.argv) > 2 else None
    if out: os.makedirs(out, exist_ok=True)
    print(f'{len(bundle["Entries"])} shaders, generator {bundle["CodegenVersion"]}')
    for i, entry in enumerate(bundle['Entries']):
        meta, text, module = entry['Meta'], entry.get('Source'), entry.get('Binary')
        kind = 'wasm' if module else 'glsl' if '#version' in (text or '')[:200] else 'wgsl'
        content = module or (text or '').encode('utf-8')
        print(f'  {i:3} {kind} {len(content):8} bytes  {meta.get("ProfileName")}  {meta.get("KernelId")}'[:200])
        if out:
            with open(os.path.join(out, f'{i:03}.{kind}'), 'wb') as f: f.write(content)


if __name__ == '__main__': main()
