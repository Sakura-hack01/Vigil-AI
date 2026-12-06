"""
Builds web-ui/world_countries.json from Natural Earth 110m Admin-0 Countries GeoJSON
plus sovereign microstates/financial hubs not resolved at 110m polygon scale.
"""

import json
import os

SRC_GEOJSON = r"C:\Users\Saket Dixit\.gemini\antigravity\brain\3df9cfc4-ab71-4e30-837b-022bfde3da5f\scratch\ne_110m_countries.geojson"
OUT_JSON = os.path.join("web-ui", "world_countries.json")

# High-risk corridor tiers based on producer.py + extended global threat topology
ELEVATED_CODES = {"RU", "NG", "CN", "BR", "UA", "VN", "AE", "KP", "IR", "VE", "BY", "RO", "ID", "PH", "PK", "BD", "KE", "GH", "MA", "TR", "MX", "CO"}
BASELINE_HOME_CODES = {"US", "GB", "CA", "FR", "DE", "AU", "JP", "SG", "CH", "NL", "SE", "NO", "DK", "FI", "IE", "NZ", "KR", "IN", "IT", "ES", "AT", "BE", "LU"}

# Sovereign microstates & key financial hubs absent from 110m Natural Earth polygons
EXTRA_MICROSTATES = [
    ("SG", "Singapore", "Asia", 1.35, 103.82),
    ("HK", "Hong Kong", "Asia", 22.32, 114.17),
    ("BH", "Bahrain", "Asia", 26.07, 50.55),
    ("MT", "Malta", "Europe", 35.94, 14.38),
    ("MC", "Monaco", "Europe", 43.74, 7.42),
    ("AD", "Andorra", "Europe", 42.55, 1.60),
    ("LI", "Liechtenstein", "Europe", 47.17, 9.55),
    ("SM", "San Marino", "Europe", 43.94, 12.46),
    ("VA", "Vatican City", "Europe", 41.90, 12.45),
    ("MV", "Maldives", "Asia", 3.20, 73.22),
    ("SC", "Seychelles", "Africa", -4.68, 55.49),
    ("MU", "Mauritius", "Africa", -20.35, 57.55),
    ("CV", "Cabo Verde", "Africa", 16.54, -23.04),
    ("ST", "Sao Tome and Principe", "Africa", 0.19, 6.61),
    ("KM", "Comoros", "Africa", -11.65, 43.33),
    ("BB", "Barbados", "North America", 13.19, -59.54),
    ("AG", "Antigua and Barbuda", "North America", 17.06, -61.80),
    ("DM", "Dominica", "North America", 15.41, -61.37),
    ("GD", "Grenada", "North America", 12.12, -61.68),
    ("KN", "Saint Kitts and Nevis", "North America", 17.36, -62.78),
    ("LC", "Saint Lucia", "North America", 13.91, -60.98),
    ("VC", "Saint Vincent and the Grenadines", "North America", 13.25, -61.20),
    ("FJ", "Fiji", "Oceania", -17.71, 178.07),
    ("WS", "Samoa", "Oceania", -13.76, -172.10),
    ("TO", "Tonga", "Oceania", -21.18, -175.20),
    ("PW", "Palau", "Oceania", 7.51, 134.58),
    ("FM", "Micronesia", "Oceania", 7.43, 150.55),
    ("MH", "Marshall Islands", "Oceania", 7.13, 171.18),
    ("NR", "Nauru", "Oceania", -0.52, 166.93),
    ("TV", "Tuvalu", "Oceania", -7.11, 177.65),
    ("KI", "Kiribati", "Oceania", 1.87, -157.36),
]


def simplify_ring(ring: list, step_deg: float = 0.25) -> list:
    """Keep polygon crisp at web map resolutions while pruning sub-pixel vertices."""
    if len(ring) <= 6:
        return [[round(pt[0], 2), round(pt[1], 2)] for pt in ring]
    out = []
    last = None
    for pt in ring:
        x, y = round(float(pt[0]), 2), round(float(pt[1]), 2)
        if last is None or abs(x - last[0]) >= step_deg or abs(y - last[1]) >= step_deg:
            out.append([x, y])
            last = (x, y)
    if out and out[0] != out[-1]:
        out.append(out[0])
    return out if len(out) >= 4 else [[round(pt[0], 2), round(pt[1], 2)] for pt in ring]


def resolve_iso(props: dict) -> str:
    iso = props.get("ISO_A2", "-99")
    if iso and iso != "-99":
        return iso
    eh = props.get("ISO_A2_EH", "-99")
    if eh and eh != "-99":
        return eh
    name = (props.get("NAME") or "").upper()
    if "CYPRUS" in name:
        return "NC"
    if "SOMALILAND" in name:
        return "SL"
    return (props.get("ADM0_A3") or "XX")[:2]


def main():
    with open(SRC_GEOJSON, encoding="utf-8") as f:
        gj = json.load(f)

    countries = []
    seen_codes = set()

    for feat in gj["features"]:
        props = feat["properties"]
        code = resolve_iso(props)
        if code == "AQ":
            # Keep Antarctica out of commerce scoring or keep as non-commerce outline?
            # Include all countries cleanly; mark AQ non-commerce backdrop or include!
            pass

        if code in seen_codes:
            code = (props.get("ADM0_A3") or code)[:3]
        seen_codes.add(code)

        geom = feat["geometry"]
        gtype = geom["type"]
        coords = geom["coordinates"]

        polys = []
        if gtype == "Polygon":
            polys.append(simplify_ring(coords[0]))
        elif gtype == "MultiPolygon":
            for poly in coords:
                ring = simplify_ring(poly[0])
                if len(ring) >= 4:
                    polys.append(ring)

        # Compute bounding box for fast hit-testing in JS
        all_pts = [pt for ring in polys for pt in ring]
        lons = [p[0] for p in all_pts]
        lats = [p[1] for p in all_pts]
        bbox = [min(lons), min(lats), max(lons), max(lats)] if all_pts else [0, 0, 0, 0]

        lat = round(float(props.get("LABEL_Y", (bbox[1] + bbox[3]) / 2)), 2)
        lon = round(float(props.get("LABEL_X", (bbox[0] + bbox[2]) / 2)), 2)
        name = props.get("NAME") or props.get("ADMIN") or code
        region = props.get("CONTINENT") or "Other"

        tier = "elevated" if code in ELEVATED_CODES else ("baseline" if code in BASELINE_HOME_CODES else "moderate")

        countries.append({
            "code": code,
            "name": name,
            "region": region,
            "lat": lat,
            "lon": lon,
            "tier": tier,
            "bbox": bbox,
            "polys": polys,
        })

    # Add microstates / city-states as small diamond/hex marker polygons so they render & hit-test identically
    for code, name, region, lat, lon in EXTRA_MICROSTATES:
        if code in seen_codes:
            continue
        seen_codes.add(code)
        d = 0.55
        poly = [[round(lon - d, 2), round(lat, 2)], [round(lon, 2), round(lat + d, 2)], [round(lon + d, 2), round(lat, 2)], [round(lon, 2), round(lat - d, 2)], [round(lon - d, 2), round(lat, 2)]]
        tier = "elevated" if code in ELEVATED_CODES else ("baseline" if code in BASELINE_HOME_CODES else "moderate")
        countries.append({
            "code": code,
            "name": name,
            "region": region,
            "lat": lat,
            "lon": lon,
            "tier": tier,
            "bbox": [round(lon - d, 2), round(lat - d, 2), round(lon + d, 2), round(lat + d, 2)],
            "polys": [poly],
            "isMicro": True,
        })

    countries.sort(key=lambda c: c["name"])
    os.makedirs("web-ui", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(countries, f, separators=(",", ":"))

    size_kb = os.path.getsize(OUT_JSON) / 1024.0
    print(f"Exported {len(countries)} countries to {OUT_JSON} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
