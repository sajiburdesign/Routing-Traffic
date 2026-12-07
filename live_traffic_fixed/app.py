import os
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import networkx as nx
import osmnx as ox
import pydeck as pdk
import requests
import streamlit as st
from dotenv import load_dotenv
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    precision_recall_fscore_support,
)

try:
    from streamlit_autorefresh import st_autorefresh
except ImportError:
    st_autorefresh = None

load_dotenv()
st.set_page_config(page_title="Live Traffic Intelligence", page_icon="🚦", layout="wide")

GPS_API_BASE = os.getenv("GPS_API_BASE", "http://127.0.0.1:8000").rstrip("/")
TOMTOM_API_KEY = os.getenv("TOMTOM_API_KEY", "").strip()


# ------------------------------ utilities ------------------------------
def safe_float(value, default=np.nan):
    """Convert scalar/list-like OSM values safely to a numeric value."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else default
    try:
        result = float(value)
        return result if np.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def parse_bool(value):
    if isinstance(value, bool):
        return value
    if value is None or pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y", "t"}


def traffic_class(speed, free_speed):
    speed = safe_float(speed)
    free_speed = safe_float(free_speed)
    if not np.isfinite(speed) or not np.isfinite(free_speed) or free_speed <= 0:
        return "Unknown"
    ratio = speed / free_speed
    if ratio >= 0.80:
        return "Free"
    if ratio >= 0.50:
        return "Moderate"
    if ratio >= 0.20:
        return "Heavy"
    return "Severe"


def nearest_node(G, lat, lon):
    return ox.distance.nearest_nodes(G, X=float(lon), Y=float(lat))


def graph_to_frame(G):
    rows = []
    for u, v, k, data in G.edges(keys=True, data=True):
        geom = data.get("geometry")
        if geom is not None and not geom.is_empty:
            coords = list(geom.coords)
            mid_lon, mid_lat = coords[len(coords) // 2][:2]
        else:
            mid_lat = (float(G.nodes[u]["y"]) + float(G.nodes[v]["y"])) / 2
            mid_lon = (float(G.nodes[u]["x"]) + float(G.nodes[v]["x"])) / 2

        speed = safe_float(data.get("speed_kph"), 30.0)
        if not np.isfinite(speed) or speed <= 0:
            speed = 30.0
        length = safe_float(data.get("length"), 1.0)
        if not np.isfinite(length) or length <= 0:
            length = 1.0

        rows.append({
            "edge_id": f"{u}_{v}_{k}", "u": u, "v": v, "key": k,
            "length_m": length, "mid_lat": float(mid_lat), "mid_lon": float(mid_lon),
            "speed_limit_kmph": speed, "current_speed_kmph": np.nan,
            "free_flow_speed_kmph": speed, "confidence": np.nan,
            "road_closure": False, "data_source": "OSM fallback",
            "traffic_updated_at": None,
        })
    if not rows:
        raise ValueError("The loaded road network contains no edges.")
    return pd.DataFrame(rows)


def fetch_one_flow(lat, lon, api_key, timeout=12):
    url = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
    response = requests.get(
        url,
        params={"key": api_key, "point": f"{lat},{lon}", "unit": "KMPH"},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json().get("flowSegmentData")
    if not payload:
        raise ValueError("TomTom response did not contain flowSegmentData")

    current = safe_float(payload.get("currentSpeed"))
    free = safe_float(payload.get("freeFlowSpeed"))
    if not np.isfinite(current) or not np.isfinite(free) or current < 0 or free <= 0:
        raise ValueError("TomTom returned invalid speed values")

    confidence = safe_float(payload.get("confidence"))
    if np.isfinite(confidence):
        confidence = float(np.clip(confidence, 0, 1))

    return {
        "current_speed_kmph": current,
        "free_flow_speed_kmph": free,
        "confidence": confidence,
        "road_closure": bool(payload.get("roadClosure", False)),
        "current_travel_time_s": payload.get("currentTravelTime"),
        "free_flow_travel_time_s": payload.get("freeFlowTravelTime"),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def refresh_traffic(edges, api_key, max_requests):
    out = edges.copy()
    if not api_key:
        return out, "TomTom API key missing; showing OSM fallback speeds only."

    max_requests = max(1, int(max_requests))
    if len(out) > max_requests:
        idx = np.linspace(0, len(out) - 1, max_requests, dtype=int)
        selected = out.iloc[np.unique(idx)]
    else:
        selected = out

    updates, errors = {}, []
    with ThreadPoolExecutor(max_workers=min(5, len(selected))) as pool:
        futures = {
            pool.submit(fetch_one_flow, row.mid_lat, row.mid_lon, api_key): row.edge_id
            for row in selected.itertuples()
        }
        for future in as_completed(futures):
            edge_id = futures[future]
            try:
                updates[edge_id] = future.result()
            except Exception as exc:
                errors.append(str(exc))

    for edge_id, data in updates.items():
        mask = out.edge_id.eq(edge_id)
        for col, value in [
            ("current_speed_kmph", data["current_speed_kmph"]),
            ("free_flow_speed_kmph", data["free_flow_speed_kmph"]),
            ("confidence", data["confidence"]),
            ("road_closure", data["road_closure"]),
            ("traffic_updated_at", data["updated_at"]),
            ("data_source", "TomTom live"),
        ]:
            out.loc[mask, col] = value

    message = f"Live flow received for {len(updates)}/{len(selected)} sampled edges."
    if errors:
        message += f" {len(errors)} requests failed; first error: {errors[0][:160]}"
    return out, message


def apply_edge_weights(G, edge_df, risk_weight=0.0):
    lookup = edge_df.drop_duplicates("edge_id", keep="last").set_index("edge_id").to_dict("index")
    H = G.copy()
    closed_edges = []
    for u, v, k, data in list(H.edges(keys=True, data=True)):
        item = lookup.get(f"{u}_{v}_{k}", {})
        current = safe_float(item.get("current_speed_kmph"))
        free = safe_float(item.get("free_flow_speed_kmph"))
        fallback = safe_float(item.get("speed_limit_kmph"), 30.0)
        speed = current if np.isfinite(current) and current > 0 else (
            free if np.isfinite(free) and free > 0 else fallback
        )
        speed = max(float(speed), 3.0)
        length = max(safe_float(data.get("length"), 1.0), 1.0)
        travel_time_s = length / (speed * 1000 / 3600)

        confidence = safe_float(item.get("confidence"))
        uncertainty = 1.0 - float(np.clip(confidence, 0, 1)) if np.isfinite(confidence) else 0.0
        closure = parse_bool(item.get("road_closure", False))
        if closure:
            closed_edges.append((u, v, k))
        else:
            H[u][v][k] = {
                **data,
                "dynamic_cost": travel_time_s * (1 + risk_weight * uncertainty),
                "estimated_travel_time_s": travel_time_s,
            }
    # Remove closed directed edges entirely so Dijkstra cannot select them as a last resort.
    for u, v, k in closed_edges:
        if H.has_edge(u, v, k):
            H.remove_edge(u, v, k)
    return H


def find_route(H, origin, destination):
    try:
        return nx.shortest_path(H, origin, destination, weight="dynamic_cost", method="dijkstra")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []


def route_geometry(G, H, nodes):
    """Build a route from actual selected edge geometries, not straight node-to-node lines."""
    coords = []
    total_distance_m = 0.0
    total_time_s = 0.0
    for u, v in zip(nodes[:-1], nodes[1:]):
        candidates = H.get_edge_data(u, v, default={})
        usable = [(k, d) for k, d in candidates.items() if np.isfinite(safe_float(d.get("dynamic_cost"), np.inf))]
        if not usable:
            continue
        key, data = min(usable, key=lambda item: item[1].get("dynamic_cost", float("inf")))
        geom = data.get("geometry")
        if geom is not None and not geom.is_empty:
            segment = [[float(x), float(y)] for x, y in geom.coords]
            # Ensure geometry direction is u -> v.
            u_xy = (float(G.nodes[u]["x"]), float(G.nodes[u]["y"]))
            if segment and (segment[0][0] - u_xy[0]) ** 2 + (segment[0][1] - u_xy[1]) ** 2 > (segment[-1][0] - u_xy[0]) ** 2 + (segment[-1][1] - u_xy[1]) ** 2:
                segment.reverse()
        else:
            segment = [
                [float(G.nodes[u]["x"]), float(G.nodes[u]["y"])],
                [float(G.nodes[v]["x"]), float(G.nodes[v]["y"])],
            ]
        if coords and segment and coords[-1] == segment[0]:
            coords.extend(segment[1:])
        else:
            coords.extend(segment)
        total_distance_m += safe_float(data.get("length"), 0.0)
        total_time_s += safe_float(data.get("estimated_travel_time_s"), 0.0)
    return coords, total_distance_m, total_time_s


def make_map(G, edge_df, vehicles_df=None, route=None):
    path_data = []
    for row in edge_df.itertuples():
        edge_data = G.get_edge_data(row.u, row.v, default={}).get(row.key, {})
        geom = edge_data.get("geometry")
        if geom is not None and not geom.is_empty:
            coords = [[float(x), float(y)] for x, y in geom.coords]
        else:
            coords = [
                [float(G.nodes[row.u]["x"]), float(G.nodes[row.u]["y"])],
                [float(G.nodes[row.v]["x"]), float(G.nodes[row.v]["y"])],
            ]
        current, free = safe_float(row.current_speed_kmph), safe_float(row.free_flow_speed_kmph)
        ratio = current / free if np.isfinite(current) and np.isfinite(free) and free > 0 else np.nan
        if not np.isfinite(ratio):
            color = [130, 130, 130, 170]
        elif ratio >= .8:
            color = [30, 160, 70, 220]
        elif ratio >= .5:
            color = [240, 190, 30, 220]
        elif ratio >= .2:
            color = [240, 110, 30, 220]
        else:
            color = [200, 35, 35, 230]
        path_data.append({
            "path": coords, "color": color, "edge_id": row.edge_id,
            "speed": None if not np.isfinite(current) else round(float(current), 1),
            "source": row.data_source,
        })

    layers = [pdk.Layer(
        "PathLayer", data=path_data, get_path="path", get_color="color",
        width_scale=3, width_min_pixels=2, pickable=True,
    )]

    if vehicles_df is not None and not vehicles_df.empty:
        points = []
        for row in vehicles_df.itertuples():
            speed = safe_float(getattr(row, "speed_kmph", np.nan))
            points.append({
                "vehicle_id": str(row.vehicle_id),
                "longitude": float(row.longitude), "latitude": float(row.latitude),
                "speed": None if not np.isfinite(speed) else round(float(speed), 1),
            })
        layers.append(pdk.Layer(
            "ScatterplotLayer", data=points, get_position="[longitude, latitude]",
            get_radius=35, radius_min_pixels=6, get_fill_color=[20, 80, 230, 230],
            get_line_color=[255, 255, 255, 255], line_width_min_pixels=1, pickable=True,
        ))
        layers.append(pdk.Layer(
            "TextLayer", data=points, get_position="[longitude, latitude]",
            get_text="vehicle_id", get_size=12, get_color=[20, 20, 20, 255],
            get_alignment_baseline="bottom",
        ))

    if route:
        layers.append(pdk.Layer(
            "PathLayer", data=[{"path": route, "color": [160, 30, 220, 255]}],
            get_path="path", get_color="color", width_scale=8, width_min_pixels=5,
        ))

    node_data = list(G.nodes(data=True))
    center_lat = float(np.mean([d["y"] for _, d in node_data]))
    center_lon = float(np.mean([d["x"] for _, d in node_data]))
    return pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=13, pitch=35),
        tooltip={"html": "<b>{vehicle_id}</b><br/>Speed: {speed} km/h<br/>Edge: {edge_id}<br/>Source: {source}",
                 "style": {"backgroundColor": "steelblue", "color": "white"}},
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    )


def get_live_vehicles():
    try:
        response = requests.get(f"{GPS_API_BASE}/vehicles/latest", timeout=5)
        response.raise_for_status()
        payload = response.json()
        return pd.DataFrame(payload.get("vehicles", [])), None
    except Exception as exc:
        return pd.DataFrame(), str(exc)


def validate_traffic_upload(file, edges):
    df = pd.read_csv(file)
    required = {"edge_id", "current_speed_kmph", "free_flow_speed_kmph"}
    if not required.issubset(df.columns):
        raise ValueError("Traffic CSV must contain edge_id,current_speed_kmph,free_flow_speed_kmph.")
    df = df.copy()
    df["edge_id"] = df["edge_id"].astype(str)
    for col in ["current_speed_kmph", "free_flow_speed_kmph"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[["current_speed_kmph", "free_flow_speed_kmph"]].isna().any().any():
        raise ValueError("Traffic speeds must be valid numeric values.")
    if (df[["current_speed_kmph", "free_flow_speed_kmph"]] < 0).any().any():
        raise ValueError("Traffic speeds cannot be negative.")
    if (df["free_flow_speed_kmph"] <= 0).any():
        raise ValueError("free_flow_speed_kmph must be greater than zero.")
    unknown = set(df.edge_id) - set(edges.edge_id.astype(str))
    if unknown:
        raise ValueError(f"{len(unknown)} edge_id values do not match the loaded road graph.")
    df = df.drop_duplicates("edge_id", keep="last")
    df["confidence"] = pd.to_numeric(df.get("confidence", np.nan), errors="coerce")
    if "road_closure" not in df:
        df["road_closure"] = False
    else:
        df["road_closure"] = df["road_closure"].apply(parse_bool)
    df["data_source"] = "Uploaded traffic dataset"
    df["traffic_updated_at"] = df["timestamp"] if "timestamp" in df else datetime.now(timezone.utc).isoformat()
    return df


def validate_vehicle_upload(file):
    df = pd.read_csv(file)
    required = {"vehicle_id", "latitude", "longitude"}
    if not required.issubset(df.columns):
        raise ValueError("Vehicle CSV must contain vehicle_id, latitude, longitude.")
    df = df.copy()
    df["vehicle_id"] = df["vehicle_id"].astype(str).str.strip()
    if df["vehicle_id"].eq("").any():
        raise ValueError("vehicle_id cannot be empty.")
    for col in ["latitude", "longitude"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[["latitude", "longitude"]].isna().any().any():
        raise ValueError("Invalid latitude/longitude in vehicle CSV.")
    if not df.latitude.between(-90, 90).all() or not df.longitude.between(-180, 180).all():
        raise ValueError("Latitude/longitude out of range.")
    if "speed_kmph" in df:
        df["speed_kmph"] = pd.to_numeric(df["speed_kmph"], errors="coerce")
        if (df["speed_kmph"].dropna() < 0).any():
            raise ValueError("Vehicle speed cannot be negative.")
    return df


def congestion_labels(speed, free_speed):
    ratio = speed / free_speed
    return np.where(ratio >= .8, "Free", np.where(ratio >= .5, "Moderate", np.where(ratio >= .2, "Heavy", "Severe")))


def evaluate_labeled_predictions(file):
    df = pd.read_csv(file)
    required = {"actual_speed_kmph", "predicted_speed_kmph"}
    if not required.issubset(df.columns):
        raise ValueError("Evaluation CSV must contain actual_speed_kmph,predicted_speed_kmph.")
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=list(required)).copy()
    if df.empty:
        raise ValueError("No valid labelled prediction rows.")
    if (df[["actual_speed_kmph", "predicted_speed_kmph"]] < 0).any().any():
        raise ValueError("Evaluation speeds cannot be negative.")
    y = df.actual_speed_kmph.to_numpy(dtype=float)
    pred = df.predicted_speed_kmph.to_numpy(dtype=float)
    mae = mean_absolute_error(y, pred)
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    nonzero = np.abs(y) > 1e-6
    mape = float(np.mean(np.abs((y[nonzero] - pred[nonzero]) / y[nonzero])) * 100) if nonzero.any() else np.nan
    classification = None
    if "free_flow_speed_kmph" in df:
        free = pd.to_numeric(df.free_flow_speed_kmph, errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(free) & (free > 0)
        if valid.any():
            actual_class = congestion_labels(y[valid], free[valid])
            pred_class = congestion_labels(pred[valid], free[valid])
            acc = accuracy_score(actual_class, pred_class)
            precision, recall, f1, _ = precision_recall_fscore_support(
                actual_class, pred_class, average="weighted", zero_division=0
            )
            classification = {
                "accuracy_pct": acc * 100, "precision_pct": precision * 100,
                "recall_pct": recall * 100, "f1_pct": f1 * 100,
                "evaluated_rows": int(valid.sum()),
            }
    return {"rows": len(df), "mae": mae, "rmse": rmse, "mape_pct": mape, "classification": classification}


# ------------------------------ sidebar ------------------------------
st.title("🚦 Adaptive Traffic Aware Routing Under Dynamic and Live Traffic System ")
st.caption("OpenStreetMap road graph + live traffic flow + GPS telemetry + research evaluation")

with st.sidebar:
    st.header("1. Road network")
    road_mode = st.radio("Road network source", ["OpenStreetMap API", "Upload edge CSV"])
    if road_mode == "OpenStreetMap API":
        center_lat_text = st.text_input("Center latitude (WGS84)", value="23.8103")
        center_lon_text = st.text_input("Center longitude (WGS84)", value="90.4125")
        radius_m = st.slider("Download radius (metres)", 500, 5000, 1500, 250)
        load_graph = st.button("Load / refresh road network", type="primary")
        road_file = None
    else:
        road_file = st.file_uploader("Road edge CSV", type=["csv"])
        load_graph = st.button("Load uploaded road network", type="primary")
        center_lat_text, center_lon_text, radius_m = "", "", 1500

    st.header("2. Traffic data")
    traffic_file = st.file_uploader("Traffic observations CSV (optional)", type=["csv"], key="traffic_upload")
    max_flow_calls = st.slider("Maximum TomTom requests per refresh", 5, 100, 25, 5)
    risk_weight = st.slider("Uncertainty risk weight", 0.0, 2.0, 0.5, 0.1)
    refresh_seconds = st.selectbox("Auto-refresh interval", [0, 15, 30, 60], index=2)
    refresh_traffic_button = st.button("Fetch live traffic now")

    st.header("3. Vehicle data")
    vehicle_source = st.radio("Vehicle source", ["Live GPS API", "Upload GPS CSV", "Both"])
    vehicle_file = st.file_uploader("Vehicle GPS CSV (optional)", type=["csv"])


# ------------------------------ road graph loading ------------------------------
if load_graph:
    try:
        with st.spinner("Loading road network..."):
            if road_mode == "OpenStreetMap API":
                lat, lon = float(center_lat_text), float(center_lon_text)
                if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                    raise ValueError("Latitude/longitude is outside valid WGS84 range.")
                G_loaded = ox.graph_from_point(
                    center_point=(lat, lon), dist=radius_m, dist_type="bbox",
                    network_type="drive", simplify=True,
                )
            else:
                if road_file is None:
                    raise ValueError("Upload an edge CSV first.")
                rdf = pd.read_csv(road_file)
                required = {"u", "v", "lat_u", "lon_u", "lat_v", "lon_v", "length_m"}
                if not required.issubset(rdf.columns):
                    raise ValueError(f"Road CSV needs columns: {sorted(required)}")
                G_loaded = nx.MultiDiGraph()
                for row in rdf.to_dict("records"):
                    u, v = str(row["u"]), str(row["v"])
                    lat_u, lon_u = float(row["lat_u"]), float(row["lon_u"])
                    lat_v, lon_v = float(row["lat_v"]), float(row["lon_v"])
                    length = float(row["length_m"])
                    speed = safe_float(row.get("speed_limit_kmph"), 30.0)
                    if not (0 < length and 0 < speed and -90 <= lat_u <= 90 and -90 <= lat_v <= 90 and -180 <= lon_u <= 180 and -180 <= lon_v <= 180):
                        raise ValueError("Road CSV contains invalid coordinates, length or speed limit.")
                    G_loaded.add_node(u, y=lat_u, x=lon_u)
                    G_loaded.add_node(v, y=lat_v, x=lon_v)
                    G_loaded.add_edge(u, v, length=length, speed_kph=speed)
                    if not parse_bool(row.get("oneway", False)):
                        G_loaded.add_edge(v, u, length=length, speed_kph=speed)
                G_loaded.graph["crs"] = "EPSG:4326"

            st.session_state.G = G_loaded
            st.session_state.edge_df = graph_to_frame(G_loaded)
            for key in ["traffic_data", "route_nodes", "route_summary", "route_geometry", "route_graph"]:
                st.session_state.pop(key, None)
            st.session_state.traffic_message = "Road graph loaded. Fetch live traffic to populate observed speeds."
            st.session_state.last_traffic_fetch = 0.0
    except Exception as exc:
        st.error(f"Road network loading failed: {exc}")

if "G" not in st.session_state:
    st.info("শুরু করতে sidebar থেকে একটি area নির্বাচন করে road network load করুন অথবা edge CSV upload করুন।")
    st.markdown("""
**Road CSV:** `u,v,lat_u,lon_u,lat_v,lon_v,length_m,speed_limit_kmph,oneway`  
**Vehicle CSV:** `vehicle_id,latitude,longitude,timestamp,speed_kmph`  
**GPS API:** `POST /gps` with JSON and `X-API-Key` header.
""")
    st.stop()

G = st.session_state.G
base_edges = st.session_state.edge_df.copy()


# ------------------------------ traffic refresh ------------------------------
now = time.time()
last_fetch = float(st.session_state.get("last_traffic_fetch", 0.0))
if refresh_seconds > 0 and st_autorefresh is not None:
    st_autorefresh(interval=refresh_seconds * 1000, key="traffic_autorefresh")
    auto_due = now - last_fetch >= refresh_seconds
else:
    auto_due = False

should_fetch = refresh_traffic_button or ("traffic_data" not in st.session_state) or auto_due
if should_fetch:
    with st.spinner("Requesting live traffic flow..."):
        previous = st.session_state.get("traffic_data", base_edges).copy()
        # Keep prior observations for edges not sampled or temporarily unavailable.
        updated, message = refresh_traffic(previous, TOMTOM_API_KEY, max_flow_calls)
        st.session_state.traffic_data = updated
        st.session_state.traffic_message = message
        st.session_state.last_traffic_fetch = now

edge_df = st.session_state.get("traffic_data", base_edges).copy()
if traffic_file is not None:
    try:
        uploaded = validate_traffic_upload(traffic_file, edge_df)
        uploaded_lookup = uploaded.set_index("edge_id")
        for col in ["current_speed_kmph", "free_flow_speed_kmph", "confidence", "road_closure", "data_source", "traffic_updated_at"]:
            edge_df[col] = edge_df["edge_id"].map(uploaded_lookup[col]).combine_first(edge_df[col])
        st.caption(f"Loaded {len(uploaded)} uploaded traffic observations; matching edge IDs override API values.")
    except Exception as exc:
        st.error(f"Traffic upload error: {exc}")


# ------------------------------ vehicle data ------------------------------
live_df, live_error, upload_df = pd.DataFrame(), None, pd.DataFrame()
if vehicle_source in ["Live GPS API", "Both"]:
    live_df, live_error = get_live_vehicles()
if vehicle_source in ["Upload GPS CSV", "Both"] and vehicle_file is not None:
    try:
        upload_df = validate_vehicle_upload(vehicle_file)
    except Exception as exc:
        st.error(f"Vehicle upload error: {exc}")
if vehicle_source == "Live GPS API":
    vehicles_df = live_df
elif vehicle_source == "Upload GPS CSV":
    vehicles_df = upload_df
else:
    frames = [frame for frame in [live_df, upload_df] if not frame.empty]
    vehicles_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
if not vehicles_df.empty and "vehicle_id" in vehicles_df:
    vehicles_df = vehicles_df.drop_duplicates(subset=["vehicle_id"], keep="last")


# ------------------------------ dashboard summary ------------------------------
observed = int(edge_df.current_speed_kmph.notna().sum())
total_edges = len(edge_df)
coverage_pct = 100 * observed / max(total_edges, 1)
closed = int(edge_df.road_closure.fillna(False).apply(parse_bool).sum())
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Road nodes", f"{G.number_of_nodes():,}")
c2.metric("Road edges", f"{G.number_of_edges():,}")
c3.metric("Live flow coverage", f"{coverage_pct:.1f}%")
c4.metric("Vehicles visible", f"{len(vehicles_df):,}")
c5.metric("Reported closures", f"{closed:,}")
st.info(st.session_state.get("traffic_message", "No traffic status yet."))
if live_error and vehicle_source in ["Live GPS API", "Both"]:
    st.warning(f"GPS API unavailable: {live_error}. Start the FastAPI backend to receive live GPS.")


# ------------------------------ route selection ------------------------------
st.subheader("Live road network and vehicle positions")
st.caption("Road colours: green = free, yellow = moderate, orange = heavy, red = severe, grey = no live flow observation.")
if vehicles_df.empty:
    st.warning("No vehicle GPS points are currently available. Upload a GPS CSV or send positions to the GPS API.")
else:
    st.caption("Vehicle markers represent actual uploaded or API GPS records; they are not simulated.")

with st.expander("Calculate a dynamic route", expanded=True):
    node_list = list(G.nodes)
    left, right = st.columns(2)
    with left:
        origin_mode = st.radio("Origin input", ["Select road node", "Use selected vehicle"], horizontal=True)
    if origin_mode == "Select road node":
        origin = st.selectbox("Origin node", node_list, key="origin_node")
    elif vehicles_df.empty:
        st.warning("No vehicle positions available; selecting the first road node as origin.")
        origin = node_list[0]
    else:
        chosen_vehicle = st.selectbox("Vehicle", vehicles_df.vehicle_id.astype(str).tolist())
        vrow = vehicles_df[vehicles_df.vehicle_id.astype(str) == chosen_vehicle].iloc[-1]
        try:
            origin = nearest_node(G, vrow.latitude, vrow.longitude)
        except Exception as exc:
            st.warning(f"Could not snap vehicle to a road node: {exc}")
            origin = node_list[0]
    with right:
        destination = st.selectbox("Destination node", node_list, index=min(1, len(node_list) - 1), key="destination_node")
    if st.button("Find best route"):
        H = apply_edge_weights(G, edge_df, risk_weight=risk_weight)
        path_nodes = find_route(H, origin, destination)
        if path_nodes:
            path_coords, distance_m, travel_time_s = route_geometry(G, H, path_nodes)
            st.session_state.route_nodes = path_nodes
            st.session_state.route_geometry = path_coords
            st.session_state.route_graph = H
            st.session_state.route_summary = {"distance_m": distance_m, "travel_time_s": travel_time_s}
        else:
            for key in ["route_nodes", "route_geometry", "route_graph", "route_summary"]:
                st.session_state.pop(key, None)
            st.error("No available route found. Check road connectivity and closures.")

route_nodes_list = st.session_state.get("route_nodes", [])
route_path = st.session_state.get("route_geometry")
deck = make_map(G, edge_df, vehicles_df, route=route_path)
st.pydeck_chart(deck, use_container_width=True)
if route_nodes_list:
    summary = st.session_state.get("route_summary", {})
    st.success(f"Route found: {len(route_nodes_list)} nodes | {summary.get('distance_m', 0)/1000:.2f} km | estimated {summary.get('travel_time_s', 0)/60:.1f} min")
    st.write("Route node sequence:", " → ".join(map(str, route_nodes_list)))


# ------------------------------ data tables ------------------------------
st.subheader("Vehicle position table")
if not vehicles_df.empty:
    display_cols = [c for c in ["vehicle_id", "latitude", "longitude", "timestamp", "speed_kmph", "heading_deg", "received_at"] if c in vehicles_df]
    st.dataframe(vehicles_df[display_cols], use_container_width=True, hide_index=True)

st.subheader("Observed traffic segments")
traffic_view = edge_df.copy()
traffic_view["traffic_state"] = traffic_view.apply(lambda r: traffic_class(r.current_speed_kmph, r.free_flow_speed_kmph), axis=1)
show_cols = ["edge_id", "current_speed_kmph", "free_flow_speed_kmph", "confidence", "road_closure", "traffic_state", "data_source", "traffic_updated_at"]
st.dataframe(traffic_view[show_cols], use_container_width=True, hide_index=True)


# ------------------------------ research evaluation ------------------------------
st.subheader("Research evaluation: prediction performance")
st.warning("TomTom confidence is a provider data-quality score, not your model accuracy. Regression metrics require timestamp-aligned actual and predicted speed labels.")
eval_file = st.file_uploader("Upload labelled evaluation CSV (actual_speed_kmph,predicted_speed_kmph; optional free_flow_speed_kmph)", type=["csv"], key="evaluation_upload")
if eval_file is not None:
    try:
        metrics = evaluate_labeled_predictions(eval_file)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Evaluation rows", metrics["rows"])
        m2.metric("MAE (km/h)", f"{metrics['mae']:.3f}")
        m3.metric("RMSE (km/h)", f"{metrics['rmse']:.3f}")
        m4.metric("MAPE", "N/A" if np.isnan(metrics["mape_pct"]) else f"{metrics['mape_pct']:.2f}%")
        if metrics["classification"]:
            st.write("Congestion classification metrics")
            st.json(metrics["classification"])
        else:
            st.info("Congestion Accuracy/Precision/Recall/F1 requires valid free_flow_speed_kmph values in the evaluation CSV.")
    except Exception as exc:
        st.error(f"Evaluation file error: {exc}")
else:
    st.metric("Prediction accuracy", "N/A")
    st.caption("No labelled ground-truth evaluation file supplied. The application will not invent an accuracy percentage.")


# ------------------------------ exports ------------------------------
st.subheader("Export current observations")
st.download_button("Download traffic segments CSV", edge_df.to_csv(index=False), "traffic_segments.csv", "text/csv")
if not vehicles_df.empty:
    st.download_button("Download vehicle positions CSV", vehicles_df.to_csv(index=False), "vehicle_positions.csv", "text/csv")
st.divider()
st.caption("Research prototype. OSM provides road topology, not live traffic. Live speeds require successful TomTom observations. Vehicle locations come only from uploaded GPS data or the GPS ingestion API.")
