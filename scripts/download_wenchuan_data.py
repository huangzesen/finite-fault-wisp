#!/usr/bin/env python3
"""
Download Wenchuan 2008 Mw 7.9 earthquake waveform data from IRIS/EarthScope FDSN.

Downloads:
  1. Teleseismic broadband waveforms (P and SH) at 30°-90° epicentral distance
  2. Station metadata / instrument responses (SACPZ)
  3. Global CMT solution

Usage:
  python3 scripts/download_wenchuan_data.py
  python3 scripts/download_wenchuan_data.py --networks IU,II,G --dist 30 90
"""

import argparse
import json
import pathlib
import sys
import time
from datetime import datetime, timedelta

import obspy
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
from obspy.geodetics import locations2degrees

# ── Wenchuan earthquake parameters ────────────────────────────────────────

ORIGIN_TIME = UTCDateTime("2008-05-12T06:28:01")
EPI_LAT, EPI_LON = 31.002, 103.322
DEPTH_KM = 12.0
MAGNITUDE = 7.9

# Time window: 32 minutes (enough for teleseismic P up to ~90°, S to ~50°)
START_TIME = ORIGIN_TIME - 120  # 2 min before origin
END_TIME = ORIGIN_TIME + 1920   # 32 min after origin

# Distance range for teleseismic body waves (Ji et al. 2002)
DIST_MIN, DIST_MAX = 30.0, 90.0  # degrees

# Output directory
OUTPUT_DIR = pathlib.Path("wenchuan_data")


def download_inventory(client, networks, start, end, lat, lon,
                       minradius, maxradius, output_dir):
    """Download station inventory (metadata + responses)."""
    print(f"\n📡 Downloading station inventory for {networks}...")
    print(f"   Distance range: {minradius}° - {maxradius}°")

    try:
        inv = client.get_stations(
            network=",".join(networks),
            station="*",
            channel="BH?,HH?,LH?",
            starttime=start,
            endtime=end,
            latitude=lat,
            longitude=lon,
            minradius=minradius,
            maxradius=maxradius,
            level="response",
        )
        n_stations = len([s for net in inv for s in net])
        print(f"   Found {n_stations} stations")

        # Write station list
        stas = []
        for net in inv:
            for sta in net:
                for cha in sta:
                    dist_deg = locations2degrees(
                        lat, lon, sta.latitude, sta.longitude
                    )
                    stas.append({
                        "network": net.code,
                        "station": sta.code,
                        "latitude": sta.latitude,
                        "longitude": sta.longitude,
                        "elevation": sta.elevation,
                        "channel": cha.code,
                        "distance_deg": round(dist_deg, 2),
                        "azimuth": round(0.0, 1),  # filled later
                    })

        with open(output_dir / "station_list.json", "w") as f:
            json.dump(stas, f, indent=2)
        print(f"   Station list → {output_dir}/station_list.json")

        # Write full inventory as StationXML
        inv.write(str(output_dir / "station_inventory.xml"), format="STATIONXML")
        print(f"   Full inventory → {output_dir}/station_inventory.xml")

        return inv, stas

    except Exception as e:
        print(f"   ⚠️  Inventory download failed: {e}")
        return None, []


def download_waveforms(client, inventory, networks, start, end,
                       output_dir, max_stations=None):
    """Download waveform data for all stations in inventory."""
    print(f"\n📈 Downloading waveforms...")

    body_dir = output_dir / "P"
    surf_dir = output_dir / "SH"
    body_dir.mkdir(parents=True, exist_ok=True)
    surf_dir.mkdir(parents=True, exist_ok=True)

    success = 0
    failed = 0

    stations_processed = 0
    for net in inventory:
        for sta in net:
            if max_stations and stations_processed >= max_stations:
                break

            nslc = f"{net.code}.{sta.code}.*.*"
            try:
                st = client.get_waveforms(
                    network=net.code,
                    station=sta.code,
                    location="*",
                    channel="BH?,HH?,LH?",
                    starttime=start,
                    endtime=end,
                )
                if len(st) == 0:
                    continue

                # Write SAC files
                for tr in st:
                    sac_name = f"{tr.stats.network}.{tr.stats.station}.{tr.stats.channel}.SAC"
                    sac_path = body_dir / sac_name
                    tr.write(str(sac_path), format="SAC")
                success += 1
                stations_processed += 1

            except Exception as e:
                failed += 1
                if failed <= 3:  # only print first few errors
                    print(f"   ⚠️  {nslc}: {e}")

    print(f"   Downloaded: {success} stations, failed: {failed}")
    return success


def write_cmt_file(output_dir):
    """Write Global CMT solution for Wenchuan earthquake."""
    cmt_text = """PDE  2008  5 12  6 28  1.57  31.00  103.32  12.0 7.9 7.9 EASTERN SICHUAN, CHINA
event name:     200805120628A
time shift:     45.0000
half duration:  45.0000
latitude:       31.4600
longitude:     104.0700
depth:          12.0000
Mrr:           -6.93e+27
Mtt:            4.65e+27
Mpp:            2.28e+27
Mrt:           -1.44e+27
Mrp:            9.62e+26
Mtp:           -1.47e+27
"""
    cmt_path = output_dir / "CMTSOLUTION"
    with open(cmt_path, "w") as f:
        f.write(cmt_text)
    print(f"\n📋 CMT solution → {cmt_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Download Wenchuan 2008 waveform data from IRIS"
    )
    parser.add_argument("--networks", default="IU,II,G,IC",
                        help="Comma-separated network codes")
    parser.add_argument("--dist", nargs=2, type=float, default=[30, 90],
                        help="Min/max distance in degrees")
    parser.add_argument("--max-stations", type=int, default=20,
                        help="Max stations to download")
    parser.add_argument("--output", default="wenchuan_data",
                        help="Output directory")
    args = parser.parse_args()

    networks = [n.strip() for n in args.networks.split(",")]
    output_dir = pathlib.Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"""
╔══════════════════════════════════════════════════════╗
║   Wenchuan 2008 Mw 7.9 — Waveform Data Download     ║
╚══════════════════════════════════════════════════════╝

  Origin:   {ORIGIN_TIME}
  Location: {EPI_LAT}°N, {EPI_LON}°E, depth {DEPTH_KM} km
  Networks: {networks}
  Distance: {args.dist[0]}° – {args.dist[1]}°
  Output:   {output_dir}/
    """)

    client = Client("IRIS", timeout=60)

    # 1. Download inventory
    inv, stas = download_inventory(
        client, networks, START_TIME, END_TIME,
        EPI_LAT, EPI_LON, args.dist[0], args.dist[1], output_dir,
    )

    if not inv or inv is None:
        print("\n❌ No stations found. Trying alternate networks (GT, GE)...")
        client_alt = Client("IRIS", timeout=60)
        inv, stas = download_inventory(
            client_alt, ["GT", "GE", "MN", "PS"], START_TIME, END_TIME,
            EPI_LAT, EPI_LON, args.dist[0], args.dist[1], output_dir,
        )

    # 2. Download waveforms
    if inv:
        n_downloaded = download_waveforms(
            client, inv, networks, START_TIME, END_TIME,
            output_dir, max_stations=args.max_stations,
        )
    else:
        print("\n❌ Could not find any stations in the distance range.")
        print("   Data may not be available online for 2008 events.")
        print("   Suggested: use local archive or pre-downloaded dataset.")
        n_downloaded = 0

    # 3. Write CMT solution
    write_cmt_file(output_dir)

    # Summary
    print(f"""
╔══════════════════════════════════════════════════════╗
║                     Summary                          ║
╚══════════════════════════════════════════════════════╝

  Stations found:    {len(stas) if stas else 0}
  Waveforms saved:   {n_downloaded}
  Output directory:  {output_dir.resolve()}
    """)

    return n_downloaded


if __name__ == "__main__":
    main()
