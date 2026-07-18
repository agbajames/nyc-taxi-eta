from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


EARTH_RADIUS_M = 6_371_008.8
EXPECTED_ZONE_IDS = set(range(1, 264))


def haversine_metres(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(lambda x: np.radians(np.asarray(x, dtype="float64")), (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(a))


def load_zone_representatives(shapefile: str | Path):
    import geopandas as gpd

    zones = gpd.read_file(shapefile)
    required = {"LocationID", "borough", "zone", "geometry"}
    missing = sorted(required - set(zones.columns))
    if missing:
        raise ValueError(f"taxi-zone file is missing columns: {missing}")
    if zones["LocationID"].duplicated().any():
        raise ValueError("taxi-zone LocationID values must be unique")
    observed = set(zones["LocationID"].astype(int))
    if observed != EXPECTED_ZONE_IDS:
        raise ValueError(f"expected taxi zones 1..263; missing={sorted(EXPECTED_ZONE_IDS-observed)} extra={sorted(observed-EXPECTED_ZONE_IDS)}")
    if zones.crs is None:
        raise ValueError("taxi-zone geometry must declare a CRS")

    projected = zones.to_crs(2263)
    representatives = gpd.GeoDataFrame(
        projected[["LocationID", "borough", "zone"]].copy(),
        geometry=projected.geometry.representative_point(),
        crs=projected.crs,
    ).to_crs(4326)
    representatives["longitude"] = representatives.geometry.x
    representatives["latitude"] = representatives.geometry.y
    representatives = representatives.sort_values("LocationID").reset_index(drop=True)
    return zones, representatives


def build_drive_graph(shapefile: str | Path, graph_output: str | Path) -> None:
    import osmnx as ox
    from shapely.geometry import box

    zones, _ = load_zone_representatives(shapefile)
    left, bottom, right, top = zones.to_crs(4326).total_bounds
    query_polygon = box(left - 0.01, bottom - 0.01, right + 0.01, top + 0.01)
    ox.settings.use_cache = True
    ox.settings.requests_timeout = 300
    graph = ox.graph.graph_from_polygon(
        query_polygon,
        network_type="drive",
        simplify=True,
        retain_all=False,
        truncate_by_edge=True,
    )
    graph = ox.routing.add_edge_speeds(graph, fallback=35.0)
    graph = ox.routing.add_edge_travel_times(graph)
    output = Path(graph_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ox.io.save_graphml(graph, output)


def compute_route_matrix(
    shapefile: str | Path,
    graph_path: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    import networkx as nx
    import osmnx as ox

    _, representatives = load_zone_representatives(shapefile)
    graph = ox.io.load_graphml(graph_path)
    graph = ox.truncate.largest_component(graph, strongly=True)

    nodes, snap_distance = ox.distance.nearest_nodes(
        graph,
        X=representatives["longitude"].to_numpy(),
        Y=representatives["latitude"].to_numpy(),
        return_dist=True,
    )
    representatives = representatives.copy()
    representatives["node_id"] = nodes
    representatives["snap_distance_m"] = snap_distance

    rows: list[dict] = []
    destination_records = representatives.to_dict("records")
    for origin in representatives.to_dict("records"):
        distance_by_node = nx.single_source_dijkstra_path_length(graph, origin["node_id"], weight="length")
        time_by_node = nx.single_source_dijkstra_path_length(graph, origin["node_id"], weight="travel_time")
        for destination in destination_records:
            destination_node = destination["node_id"]
            if destination_node not in distance_by_node or destination_node not in time_by_node:
                raise ValueError(f"no driving route from zone {origin['LocationID']} to {destination['LocationID']}")
            straight = float(
                haversine_metres(
                    origin["longitude"], origin["latitude"],
                    destination["longitude"], destination["latitude"],
                )
            )
            same_zone = origin["LocationID"] == destination["LocationID"]
            network_distance = float(distance_by_node[destination_node])
            network_time = float(time_by_node[destination_node])
            connector_distance = float(origin["snap_distance_m"] + destination["snap_distance_m"])
            road = 0.0 if same_zone else network_distance + connector_distance
            free_flow_time = 0.0 if same_zone else network_time + connector_distance / (20_000 / 3_600)
            rows.append(
                {
                    "PULocationID": int(origin["LocationID"]),
                    "DOLocationID": int(destination["LocationID"]),
                    "pickup_borough": origin["borough"],
                    "dropoff_borough": destination["borough"],
                    "pickup_longitude": float(origin["longitude"]),
                    "pickup_latitude": float(origin["latitude"]),
                    "dropoff_longitude": float(destination["longitude"]),
                    "dropoff_latitude": float(destination["latitude"]),
                    "pickup_snap_distance_m": float(origin["snap_distance_m"]),
                    "dropoff_snap_distance_m": float(destination["snap_distance_m"]),
                    "connector_distance_m": 0.0 if same_zone else connector_distance,
                    "haversine_distance_m": straight,
                    "network_distance_m": network_distance,
                    "road_distance_m": road,
                    "network_free_flow_time_s": network_time,
                    "free_flow_time_s": free_flow_time,
                    "detour_ratio": road / straight if straight > 1.0 else 1.0,
                    "low_route_quality": bool(
                        not same_zone
                        and max(origin["snap_distance_m"], destination["snap_distance_m"]) > 500
                    ),
                }
            )

    matrix = pd.DataFrame(rows).sort_values(["PULocationID", "DOLocationID"]).reset_index(drop=True)
    if len(matrix) != 263 * 263:
        raise AssertionError(f"route matrix has {len(matrix)} rows, expected {263*263}")
    numeric = ["haversine_distance_m", "road_distance_m", "free_flow_time_s", "detour_ratio"]
    if matrix[numeric].isna().any().any() or (matrix[numeric] < 0).any().any():
        raise AssertionError("route matrix contains missing or negative features")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_parquet(output, index=False)
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Build local road-network features for all 263x263 taxi-zone pairs.")
    parser.add_argument("--zones", required=True, type=Path, help="Path to taxi_zones.shp")
    parser.add_argument("--graph", required=True, type=Path, help="Cached OSMnx GraphML")
    parser.add_argument("--output", required=True, type=Path, help="Route-matrix Parquet output")
    parser.add_argument("--build-graph", action="store_true", help="Download and build the local driving graph first")
    args = parser.parse_args()
    if args.build_graph or not args.graph.exists():
        build_drive_graph(args.zones, args.graph)
    matrix = compute_route_matrix(args.zones, args.graph, args.output)
    print({
        "rows": len(matrix),
        "max_snap_distance_m": round(max(matrix["pickup_snap_distance_m"].max(), matrix["dropoff_snap_distance_m"].max()), 1),
        "output": str(args.output),
    })


if __name__ == "__main__":
    main()
