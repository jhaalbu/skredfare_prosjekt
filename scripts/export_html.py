"""Pack the perfect-weather road experiment into one HTML file.

Prepare inputs first: .venv/Scripts/python.exe scripts/prepare_perfect_map.py
Run from the project: .venv/Scripts/python.exe scripts/export_html.py
Only the first export needs internet to cache Leaflet's five small PNG icons.
"""

import base64
import hashlib
import json
import re
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'nettkart-2025' / 'dist'
DATA_SOURCE = ROOT / '.uv-cache' / 'alle_perfekte_veg_kartdata'
OUTPUT = ROOT / 'github-pages' / 'index.html'
CACHE = ROOT / '.uv-cache' / 'leaflet-export-images'


def data_uri(data, mime):
    return f'data:{mime};base64,' + base64.b64encode(data).decode('ascii')


def export():
    if not (DATA_SOURCE / 'metadata.json').exists():
        raise FileNotFoundError('Run scripts/prepare_perfect_map.py before exporting.')
    meta = json.loads((DATA_SOURCE / 'metadata.json').read_bytes())
    assert len(meta['model']['features']) == 43
    assert meta['model']['sha256'] == hashlib.sha256(
        (ROOT / 'assets/alle_perfekte_vegmodell.json').read_bytes()).hexdigest(), 'Rebuild map data for the current model.'
    CACHE.mkdir(parents=True, exist_ok=True)
    icons = {}
    for name in ['layers.png', 'layers-2x.png', 'marker-icon.png',
                 'marker-icon-2x.png', 'marker-shadow.png']:
        path = CACHE / name
        if not path.exists():
            with urlopen(f'https://unpkg.com/leaflet@1.9.4/dist/images/{name}', timeout=30) as response:
                path.write_bytes(response.read())
        data = path.read_bytes()
        if not data.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError(f'Invalid PNG: {name}')
        icons[name] = data_uri(data, 'image/png')

    html = (SOURCE / 'index.html').read_text(encoding='utf-8')
    evaluation_share = f"{100 * meta['evaluation']['selected_length_share']:.2f}".replace('.', ',')
    replacements = {
        'gjennom teståret 2025.': 'gjennom 2025, med perfekte prognosar for vêr og hydrologi.',
        '<title>Vegnett 2025 · Skredfare</title>': '<title>Vegnett 2025 · Perfekt vêr og hydrologi</title>',
        'Modellutforsking <span>/</span> Teståret 2025': 'Perfekt prognose <span>/</span> 2025',
        '>Historisk vising</span>': '>Historisk eksperiment</span>',
        '<p class="muted date-note">Eitt modelldøgn frå kl. 06 UTC.</p>':
            '<p class="muted date-note">Frå kl. 06 UTC til kl. 06 neste dag. Historiske verdiar for vêr og hydrologi blir brukte som perfekte prognosar.</p>',
        'XGBoost · fast terskel frå 2024': 'XGBoost · 43 features · terskel frå 2024',
        '<h2 id="about-heading">Eit historisk blikk på modellprioriteringa</h2>':
            '<h2 id="about-heading">Perfekte prognosar for vêr og hydrologi</h2>',
        '<div><dt>Vist testperiode</dt>':
            '<div><dt>Modellgrunnlag</dt><dd>22 historikkfeatures + 21 prognosevariantar av vêr og hydrologi</dd></div>'
            f'<div><dt>Målt vegandel i 2025</dt><dd>{evaluation_share} % av km-døgna med brukbar fasit</dd></div><div><dt>Vist testperiode</dt>',
        '<p>Modellskårane er ikkje kontrollerte for kalibrering. Datagrunnlaget er historiske analysar, og testperioden var brukt i det opphavlege prosjektet. Dette er modellutforsking, ikkje eit operativt skredvarsel.</p>':
            '<p>Me brukar historiske analysar som om vêr og hydrologiske forhold var kjende gjennom perfekte prognosar. Nedbør for dei første 3 og 6 timane, nedbørssum og middeltemperatur for heile døgnet, og 17 andre døgnprodukt inngår. Dei 17 produkta blir henta ved kl. 06 UTC neste dag; gyldigheitsvindauget må stadfestast per produkt. Tilstandar og indeksar blir tekne inn direkte.</p><p>Ekte prognosefeil er ikkje målte. Modellskårane er ikkje kontrollerte for kalibrering, og 2025 er brukt til utforsking. Dette er eit historisk eksperiment, ikkje eit operativt skredvarsel.</p>',
    }
    for original, updated in replacements.items():
        assert html.count(original) == 1, f'Page text changed; review export: {original[:60]}'
        html = html.replace(original, updated)
    css = (SOURCE / 'vendor/leaflet.css').read_text(encoding='utf-8')
    for name, uri in icons.items():
        css = css.replace(f'url(images/{name})', f'url("{uri}")')
    css += '\n' + (SOURCE / 'style.css').read_text(encoding='utf-8')
    css += '\n' + (SOURCE / 'mobile.css').read_text(encoding='utf-8')
    # Kartverket supplies a grayscale map; retain its original cartography.
    css = re.sub(r'\.leaflet-tile-pane\{filter:[^}]+\}', '', css)
    html, count = re.subn(r'  <link rel="stylesheet"[^>]+>\n', '', html)
    assert count == 3, 'Stylesheet references changed; review export.'
    html, count = re.subn(r'  <script src=[^\n]+\n', '', html)
    assert count == 2, 'Script references changed; review export.'
    favicon = data_uri((SOURCE / 'icon.svg').read_bytes(), 'image/svg+xml')
    html = html.replace('href="icon.svg"', f'href="{favicon}"')
    html = html.replace('</head>', f'<style>\n{css}\n</style>\n</head>')
    html = html.replace('Bakgrunnskart: © OpenStreetMap-bidragsytarar.',
                        'Bakgrunnskart: Topo gråtone, © Kartverket.')

    embedded = []
    for filename in ['metadata.json', 'roads.geojson', 'scores.bin', 'observations.bin']:
        raw = (DATA_SOURCE / filename).read_bytes()
        if filename.endswith('.bin'):
            mime = 'application/octet-stream'
            content = base64.b64encode(raw).decode('ascii')
        else:
            mime = 'application/json'
            # Escape HTML delimiters so dataset strings cannot end a script tag.
            content = json.dumps(json.loads(raw), ensure_ascii=False, separators=(',', ':'))
            content = content.replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
        embedded.append(f'<script id="embedded-{filename}" type="{mime}">{content}</script>')

    lib = (SOURCE / 'lib.mjs').read_text(encoding='utf-8')
    lib = re.sub(r'^export ', '', lib, flags=re.MULTILINE)
    app = (SOURCE / 'app.mjs').read_text(encoding='utf-8')
    # This standalone export uses Kartverket's official Web Mercator WMTS.
    # Keep the privately hosted source independent of the GitHub Pages export.
    original_tiles = """  const tiles = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19, attribution: '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap</a>',
  }).addTo(map);"""
    kartverket_tiles = """  const tiles = L.tileLayer('https://cache.kartverket.no/v1/wmts/1.0.0/topograatone/default/webmercator/{z}/{y}/{x}.png', {
    maxZoom: 18, attribution: '&copy; <a href="https://www.kartverket.no/" target="_blank" rel="noopener">Kartverket</a>',
  }).addTo(map);"""
    assert app.count(original_tiles) == 1, 'Basemap configuration changed; review export.'
    app = app.replace(original_tiles, kartverket_tiles)
    app, count = re.subn(r'^import [^\n]+\n', '', app)
    assert count == 1, 'Module imports changed; review export.'
    loader = '''async function fetchAsset(path, format = 'json') {
  const embedded = document.getElementById('embedded-' + path.split('/').pop());
  if (!embedded) throw new Error('Den innebygde datafila manglar.');
  if (format === 'json') return JSON.parse(embedded.textContent);
  const decoded = atob(embedded.textContent.trim());
  const bytes = new Uint8Array(decoded.length);
  for (let i = 0; i < decoded.length; i++) bytes[i] = decoded.charCodeAt(i);
  return bytes.buffer;
}'''
    app, count = re.subn(r'async function fetchAsset\(.*?\n}', lambda _: loader, app, count=1, flags=re.DOTALL)
    assert count == 1, 'Asset loader changed; review export.'
    app = app.replace("    history.replaceState(null, '', `#date=${date}`);", '''    const nextHash = `#date=${date}`;
    if (location.hash !== nextHash) {
      try { history.replaceState(null, '', nextHash); }
      catch { location.hash = nextHash; }
    }''')
    first_date = meta['dates'][0]
    html = html.replace('class="brand" href="./"', f'class="brand" href="#date={first_date}"')
    leaflet = (SOURCE / 'vendor/leaflet.js').read_text(encoding='utf-8')
    leaflet = re.sub(r'//# sourceMappingURL=.*', '', leaflet)
    defaults = "L.Icon.Default.imagePath = '';\nL.Icon.Default.mergeOptions(" + json.dumps({
        'iconUrl': icons['marker-icon.png'],
        'iconRetinaUrl': icons['marker-icon-2x.png'],
        'shadowUrl': icons['marker-shadow.png'],
    }) + ');'
    license_text = (SOURCE / 'vendor/LICENSE').read_text(encoding='utf-8')
    javascript = f"{leaflet}\n;(() => {{\n'use strict';\n{defaults}\n{lib}\n{app}\n}})();"
    assert '</script' not in javascript.lower(), 'Inline JavaScript needs HTML escaping.'
    payload = f'<!-- Leaflet 1.9.4\n{license_text}\n-->\n' + '\n'.join(embedded)
    payload += f'\n<script id="standalone-app">\n{javascript}\n</script>\n'
    html = html.replace('</body>', payload + '</body>')
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html, encoding='utf-8', newline='\n')
    print(f'Exported {OUTPUT} ({OUTPUT.stat().st_size / 1_000_000:.2f} MB)')


if __name__ == '__main__':
    export()
