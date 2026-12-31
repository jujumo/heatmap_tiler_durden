# Map tiles of paragliding flights

One folder per rendering, each with the usual `{z}/{x}/{y}.png` tiles: 256 px, transparent PNG, Web
Mercator, y from the north (XYZ, not TMS). A tile that nobody flew over does not exist (404).

- `traffic`: number of different flights, rainbow, log scale.
- `heading`: mean direction of flight (hue), grey where directions disagree and in thermals.
- `progression`: mean share of the flight time elapsed, 0 at take-off, 1 at landing.
- `altitude`, `climb` (vertical speed), `hour` (local solar time): means.

In every rendering but `traffic`, the opacity shows the traffic. Pixels with too few flights are left
empty (`min_flights` in `tiles.json`), and so is everything outside the region. In `tiles.json`,
`tiles` is the address pattern, `{mode}` being one of the folders above; it also holds the zooms, the bounds and the
colours of each legend.

```js
L.tileLayer('https://example.org/tiles/heading/{z}/{x}/{y}.png', {
  minZoom: 5, maxNativeZoom: 13, opacity: 0.8,
  bounds: [[44.8, 5.3], [46.4, 7.2]], // `bounds` of tiles.json is [west, south, east, north]
}).addTo(map);
```
