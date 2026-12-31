// Test page of the map tiles written by heatmap-tiler (README.md).
// Address: ?region=alpes_nord&mode=heading&base=topo&opacity=0.8#zoom/lat/lon
const $ = (id) => document.getElementById(id);
const query = new URLSearchParams(location.search);
const region = query.get('region') ?? 'alpes_nord';
const root = `data/${encodeURIComponent(region)}/`;

const OSM = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>';
const bases = {
  topo: ['OpenTopoMap', 'https://tile.opentopomap.org/{z}/{x}/{y}.png', { maxNativeZoom: 16, attribution: `${OSM}, SRTM, OpenTopoMap (CC-BY-SA)` }],
  osm: ['OpenStreetMap', 'https://tile.openstreetmap.org/{z}/{x}/{y}.png', { attribution: OSM }],
  light: ['Plain light', null],
  dark: ['Plain dark', null],
};
const notes = {
  traffic: 'Number of different flights through the pixel. The end of the scale depends on the zoom.',
  heading: 'Mean direction of flight. Grey: the flights go in opposite directions, or thermal.',
  progression: 'Mean share of the flight time elapsed: 0 at take-off, 1 at landing.',
  altitude: 'Mean altitude above sea level.',
  climb: 'Mean vertical speed.',
  hour: 'Mean local solar time.',
};

const map = L.map('map', { maxZoom: 17, zoomSnap: 1 });
L.control.scale({ imperial: false }).addTo(map);
let meta, tiles, base;

function setParam(key, value) {
  query.set(key, value);
  history.replaceState(null, '', `?${query}${location.hash}`);
}

function setBase(id) {
  base?.remove();
  base = null;
  const [, url, options] = bases[id];
  if (url) base = L.tileLayer(url, { maxZoom: 17, zIndex: 1, ...options }).addTo(map);
  $('map').style.background = id === 'dark' ? '#10151c' : '#dfe3e6';
  setParam('base', id);
}

function setMode(id) {
  const mode = meta.modes.find((m) => m.id === id) ?? meta.modes[0];
  const [west, south, east, north] = meta.bounds;
  const previous = tiles;
  tiles = L.tileLayer(`${root}${mode.id}/{z}/{x}/{y}.png`, {
    minZoom: meta.minzoom, maxNativeZoom: meta.maxzoom, maxZoom: 17, zIndex: 2,
    bounds: [[south, west], [north, east]], opacity: +$('opacity').value, attribution: meta.attribution,
    // the tiles nobody flew over are not written
    errorTileUrl: 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7',
  }).addTo(map);
  previous?.remove();
  for (const b of $('modes').children) b.classList.toggle('on', b.dataset.id === mode.id);
  drawLegend(mode);
  setParam('mode', mode.id);
}

function drawLegend(mode) {
  const canvas = $('bar');
  const ctx = canvas.getContext('2d');
  const gradient = ctx.createLinearGradient(0, 0, canvas.width, 0);
  mode.colours.forEach((c, i) => gradient.addColorStop(i / (mode.colours.length - 1), c));
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  let ticks;
  if (mode.id === 'heading') ticks = ['N', 'E', 'S', 'W', 'N'];
  else if (mode.id === 'traffic') {
    const zoom = Math.min(Math.max(map.getZoom(), meta.minzoom), meta.maxzoom);
    const top = meta.traffic_max[zoom];
    ticks = [0, 1 / 3, 2 / 3, 1].map((t) => Math.round(top ** t));
    ticks[3] = `${ticks[3]} flights`;
  } else ticks = [mode.min, (mode.min + mode.max) / 2, `${mode.max}${mode.id === 'progression' ? '' : ` ${mode.unit.split(',')[0]}`}`];
  $('ticks').replaceChildren(...ticks.map((t, i) => {
    const span = Object.assign(document.createElement('span'), { textContent: t });
    const last = ticks.length - 1;
    span.style.left = `${100 * i / last}%`;
    // centred on its place, but inside the bar at both ends
    span.style.transform = `translateX(${i === 0 ? 0 : i === last ? -100 : -50}%)`;
    return span;
  }));
  $('note').textContent = notes[mode.id] ?? '';
}

function viewFromHash() {
  const [zoom, lat, lon] = location.hash.slice(1).split('/').map(Number);
  if (![zoom, lat, lon].every(Number.isFinite)) return false;
  map.setView([lat, lon], zoom);
  return true;
}

function saveView() {
  const c = map.getCenter();
  history.replaceState(null, '', `?${query}#${map.getZoom()}/${c.lat.toFixed(4)}/${c.lng.toFixed(4)}`);
}

async function start() {
  const reply = await fetch(`${root}tiles.json`);
  if (!reply.ok) throw new Error(`no tiles for ${region}: run "make tiles"`);
  meta = await reply.json();
  $('region').textContent = `${meta.name}, ${meta.flights.toLocaleString('en')} flights`;
  const [west, south, east, north] = meta.bounds;
  if (!viewFromHash()) map.fitBounds([[south, west], [north, east]]);

  for (const m of meta.modes) {
    const b = Object.assign(document.createElement('button'), { textContent: m.id, onclick: () => setMode(m.id) });
    b.dataset.id = m.id;
    $('modes').append(b);
  }
  for (const [id, [title]] of Object.entries(bases)) $('base').append(new Option(title, id));
  const baseId = Object.hasOwn(bases, query.get('base') ?? '') ? query.get('base') : 'topo';
  const opacity = Number.parseFloat(query.get('opacity'));
  $('opacity').value = Number.isFinite(opacity) ? opacity : 0.8;
  $('base').value = baseId;
  $('base').onchange = () => setBase($('base').value);
  $('opacity').oninput = () => { tiles.setOpacity(+$('opacity').value); setParam('opacity', $('opacity').value); };
  setBase(baseId);
  setMode(query.get('mode'));
  map.on('moveend', saveView);
  addEventListener('hashchange', viewFromHash);
  map.on('zoomend', () => drawLegend(meta.modes.find((m) => m.id === query.get('mode'))));
}

start().catch((e) => { $('note').textContent = e.message; });
