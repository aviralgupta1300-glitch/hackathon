# explanation_agent_realtime_full.py
"""
Realtime Logistics Explanation Agent — DeepSeek-R1 (GenAI Lab)
- Uses OpenAI-compatible /v1/chat/completions at https://genailab.tcs.in
- Auth header: Authorization: Bearer <api_key>
- SSL verify is configurable (default: disabled to avoid cert issues)
- Features: live GPS (simulate + WebSocket), pydeck/folium maps, OR-Tools VRP,
  multi-warehouse assignment, automatic dispatch, cold-chain checks, ETA model,
  alerts, LLM explanations per vehicle, notifications, charts.
"""

import streamlit as st
import json
import math
import time
import threading
from datetime import datetime, timezone
from typing import Dict, Any, List, Tuple, Optional
import requests
import pandas as pd
import numpy as np
import pydeck as pdk
import plotly.express as px

# Optional: folium and streamlit-folium
try:
    import folium
    from streamlit_folium import st_folium
except Exception:
    folium = None

# Optional: OR-Tools
try:
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    ORTOOLS_AVAILABLE = True
except Exception:
    ORTOOLS_AVAILABLE = False

# Optional: websocket-client
try:
    import websocket
    WEBSOCKET_AVAILABLE = True
except Exception:
    WEBSOCKET_AVAILABLE = False

# ---------------------
# Utilities
# ---------------------
def now_iso():
    return datetime.now(timezone.utc).astimezone().isoformat()

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def estimate_eta_minutes(distance_km: float, speed_kph: Optional[float]) -> int:
    if not speed_kph or speed_kph < 1:
        speed_kph = 30.0
    minutes = int((distance_km / speed_kph) * 60)
    return max(1, minutes)

# ---------------------
# LLM client (OpenAI-compatible)
# ---------------------
class GenAIClient:
    def __init__(self, base_url: str, api_key: str, verify: bool = False, timeout: int = 12, max_retries: int = 2):
        self.base_url = base_url.rstrip("/")
        self.url = f"{self.base_url}/openai/deployments/azure_ai/genailab-maas-DeepSeek-R1/chat/completions"
        self.api_key = api_key
        self.verify = verify
        self.timeout = timeout
        self.max_retries = max_retries
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        # optionally disable warnings if verify is False
        if not self.verify:
            try:
                requests.packages.urllib3.disable_warnings()
            except Exception:
                pass

    def ask(self, prompt: str, model: str = "genailab-maas-DeepSeek-R1", temperature: float = 0.2, max_tokens: int = 600) -> str:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        last_err = None
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(self.url, headers=self.headers, json=payload, timeout=self.timeout, verify=self.verify)
                resp.raise_for_status()
                j = resp.json()
                # expect OpenAI-like: choices[0].message.content
                if isinstance(j, dict) and "choices" in j and len(j["choices"]) > 0:
                    choice = j["choices"][0]
                    # message.content shape
                    if isinstance(choice.get("message"), dict):
                        content = choice["message"].get("content")
                        if isinstance(content, str):
                            return content
                    # fallback to text
                    if "text" in choice and isinstance(choice["text"], str):
                        return choice["text"]
                # fallback top-level keys
                for k in ("output","text","result"):
                    if k in j and isinstance(j[k], str):
                        return j[k]
                return json.dumps(j)
            except requests.exceptions.SSLError as se:
                last_err = f"SSL error: {se}"
                break
            except requests.exceptions.HTTPError as he:
                last_err = f"HTTP error: {he} (status {getattr(he.response,'status_code',None)})"
                status = getattr(he.response, "status_code", None)
                # don't retry on 4xx
                if status and 400 <= status < 500:
                    break
            except Exception as e:
                last_err = f"Request error: {e}"
                time.sleep(0.5 * attempt)
        return f"[DeepSeek-R1 ERROR] {last_err or 'unknown error'}"

# ---------------------
# WebSocket GPS (background)
# ---------------------
class WebSocketGPS:
    def __init__(self, ws_url: str, verify_cert: bool):
        self.ws_url = ws_url
        self.verify_cert = verify_cert
        self.thread = None
        self.ws = None
        self.stop_event = threading.Event()

    def _on_message(self, ws, message):
        try:
            msg = json.loads(message)
        except Exception:
            return
        if isinstance(msg, dict):
            if "vehicles" in msg:
                st.session_state.setdefault("gps_feed_batches", []).append(msg["vehicles"])
            elif "vehicle" in msg:
                st.session_state.setdefault("gps_feed_batches", []).append([msg["vehicle"]])
            else:
                st.session_state.setdefault("gps_feed_raw", []).append(msg)

    def _on_error(self, ws, error):
        st.session_state.setdefault("ws_errors", []).append(str(error))

    def _on_close(self, ws, close_status_code, close_msg):
        st.session_state.setdefault("ws_events", []).append(f"closed {close_status_code} {close_msg}")

    def _on_open(self, ws):
        st.session_state.setdefault("ws_events", []).append("opened websocket")

    def _run(self):
        kwargs = {}
        if not self.verify_cert:
            kwargs["sslopt"] = {"cert_reqs": False}
        try:
            self.ws = websocket.WebSocketApp(self.ws_url,
                                             on_message=self._on_message,
                                             on_error=self._on_error,
                                             on_close=self._on_close,
                                             on_open=self._on_open)
            self.ws.run_forever(**kwargs)
        except Exception as e:
            st.session_state.setdefault("ws_errors", []).append(f"ws run failed: {e}")

    def start(self):
        if not WEBSOCKET_AVAILABLE:
            st.warning("websocket-client not installed; WS disabled.")
            return
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        try:
            if self.ws:
                self.ws.close()
        except Exception:
            pass

# ---------------------
# OR-Tools VRP helpers (simple)
# ---------------------
def solve_cvrp(locations: List[Tuple[float,float]], demands: List[int], capacities: List[int], num_vehicles: int, depot_index: int = 0, time_limit_sec: int = 5):
    if not ORTOOLS_AVAILABLE:
        return None, "OR-Tools not installed"
    N = len(locations)
    # distance matrix in meters as ints
    dist = [[0]*N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if i==j:
                dist[i][j]=0
            else:
                dist_km = haversine(locations[i][0], locations[i][1], locations[j][0], locations[j][1])
                dist[i][j]=int(dist_km*1000)
    manager = pywrapcp.RoutingIndexManager(N, num_vehicles, depot_index)
    routing = pywrapcp.RoutingModel(manager)
    def distance_cb(from_index, to_index):
        return dist[manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]
    transit_idx = routing.RegisterTransitCallback(distance_cb)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_idx)
    def demand_cb(from_index):
        return demands[manager.IndexToNode(from_index)]
    demand_idx = routing.RegisterUnaryTransitCallback(demand_cb)
    routing.AddDimensionWithVehicleCapacity(demand_idx, 0, capacities, True, "Capacity")
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.time_limit.seconds = time_limit_sec
    solution = routing.SolveWithParameters(params)
    if not solution:
        return None, "No solution"
    routes=[]
    for v in range(num_vehicles):
        index = routing.Start(v)
        route=[]
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            route.append(node)
            index = solution.Value(routing.NextVar(index))
        route.append(manager.IndexToNode(index))
        routes.append(route)
    return routes, None

# ---------------------
# Heuristics: multi-warehouse & dispatch
# ---------------------
def nearest_warehouse_for_order(order: Dict[str,Any], warehouses: List[Dict[str,Any]]) -> Tuple[Dict[str,Any], float]:
    lat = order["address"]["lat"]; lon = order["address"]["lon"]
    best = None; best_d = float("inf")
    for w in warehouses:
        d = haversine(lat, lon, w["lat"], w["lon"])
        if d < best_d:
            best_d = d; best = w
    return best, best_d

def automatic_dispatch_assign(orders: List[Dict[str,Any]], vehicles: List[Dict[str,Any]], warehouses: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    assignments=[]
    # simple greedy assign: nearest available vehicle with capacity
    veh_caps = {}
    for v in vehicles:
        veh_caps[v["vehicle_id"]] = {
            "remain_vol": v.get("capacity_volume_m3", 1000) - v.get("load",{}).get("volume_m3", 0),
            "remain_wt": v.get("capacity_weight_kg", 10000) - v.get("load",{}).get("weight_kg", 0)
        }
    for o in orders:
        if o.get("assigned_vehicle"):
            assignments.append({"order_id": o["order_id"], "assigned_vehicle": o["assigned_vehicle"], "note":"already assigned"})
            continue
        wh, wd = nearest_warehouse_for_order(o, warehouses) if warehouses else (None, None)
        candidates=[]
        for v in vehicles:
            if v.get("status") in ("maintenance",):
                continue
            cap = veh_caps.get(v["vehicle_id"], {})
            if cap.get("remain_vol",0) < o.get("volume_m3",0) or cap.get("remain_wt",0) < o.get("weight_kg",0):
                continue
            dkm = haversine(v["location"]["lat"], v["location"]["lon"], o["address"]["lat"], o["address"]["lon"])
            eta = estimate_eta_minutes(dkm, v.get("speed_kph"))
            candidates.append({"vehicle": v, "dkm": dkm, "eta": eta})
        candidates.sort(key=lambda x:(x["eta"], x["dkm"]))
        if candidates:
            chosen = candidates[0]["vehicle"]
            assignments.append({"order_id": o["order_id"], "assigned_vehicle": chosen["vehicle_id"], "eta_min": candidates[0]["eta"], "dkm": round(candidates[0]["dkm"],2), "warehouse": wh})
            veh_caps[chosen["vehicle_id"]]["remain_vol"] -= o.get("volume_m3",0)
            veh_caps[chosen["vehicle_id"]]["remain_wt"] -= o.get("weight_kg",0)
        else:
            assignments.append({"order_id": o["order_id"], "assigned_vehicle": None, "note":"no candidate"})
    return assignments

def cold_chain_violation(order: Dict[str,Any], vehicle: Dict[str,Any]) -> Optional[str]:
    tr = order.get("temperature_requirement_c")
    if not tr:
        return None
    vt = vehicle.get("temperature_c")
    if vt is None:
        return f"Missing vehicle temperature telemetry"
    if not (tr["min"] <= vt <= tr["max"]):
        return f"Vehicle temp {vt}C outside required {tr}"
    return None

# ---------------------
# Streamlit UI start
# ---------------------
st.set_page_config(page_title="Realtime Logistics — DeepSeek-R1", layout="wide")
st.title("Realtime Logistics Explanation Agent — DeepSeek-R1")

# Sidebar config
st.sidebar.header("Configuration")
base_url = st.sidebar.text_input("GenAI base URL (e.g. https://genailab.tcs.in)", value="https://genailab.tcs.in")
api_key = st.sidebar.text_input("API Key (Authorization: Bearer ...)", type="password")
verify_ssl_choice = st.sidebar.selectbox("SSL verification", ["Disable verification (insecure)", "Enable verification (secure)"])
verify_ssl = False if verify_ssl_choice.startswith("Disable") else True

enable_ws = st.sidebar.checkbox("Enable WebSocket GPS feed", value=False)
ws_url = st.sidebar.text_input("WebSocket URL (ws:// or wss://)", value="")
enable_sim_gps = st.sidebar.checkbox("Enable simulated GPS motion", value=True)
enable_llm = st.sidebar.checkbox("Enable LLM explanations (DeepSeek-R1)", value=bool(api_key))
map_choice = st.sidebar.selectbox("Map", ["PyDeck", "Folium (if installed)"])
enable_ortools = st.sidebar.checkbox("Enable OR-Tools optimization", value=ORTOOLS_AVAILABLE)

# Data input
st.sidebar.markdown("---")
data_source = st.sidebar.selectbox("Data source", ["Embedded sample", "Paste JSON", "Upload JSON", "Fetch URL (GET)"])
paste_text = None; uploaded_file = None; fetch_url = None
if data_source == "Paste JSON":
    paste_text = st.sidebar.text_area("Paste JSON", height=220)
elif data_source == "Upload JSON":
    uploaded_file = st.sidebar.file_uploader("Upload JSON file", type=["json"])
elif data_source == "Fetch URL (GET)":
    fetch_url = st.sidebar.text_input("Enter URL to fetch JSON")

if st.sidebar.button("Load snapshot"):
    st.session_state["last_loaded"] = now_iso()

# Session init
if "notifications" not in st.session_state:
    st.session_state["notifications"] = []
if "gps_feed_batches" not in st.session_state:
    st.session_state["gps_feed_batches"] = []
if "ws_runner" not in st.session_state:
    st.session_state["ws_runner"] = None

# Load snapshot
def load_snapshot():
    if data_source == "Embedded sample":
        sample = {
            "generated_at": now_iso(),
            "warehouses":[
                {"id":"W-1","name":"Hub-A","lat":12.9600,"lon":77.5800},
                {"id":"W-2","name":"Hub-B","lat":12.9900,"lon":77.5900}
            ],
            "vehicles":[
                {"vehicle_id":"V-101","vehicle_type":"van","status":"enroute","last_update":now_iso(),"location":{"lat":12.97512,"lon":77.59789},"speed_kph":32.5,"fuel_percent":56,"load":{"volume_m3":1.4,"weight_kg":420},"capacity_volume_m3":3.0,"capacity_weight_kg":1000,"temperature_c": None,"next_stop":{"order_id":"O-3007","eta":None,"distance_km":4.2},"deviation":{"is_deviated":False,"reason":None}},
                {"vehicle_id":"V-102","vehicle_type":"truck","status":"idle","last_update":now_iso(),"location":{"lat":12.96145,"lon":77.5952},"speed_kph":0,"fuel_percent":72,"load":{"volume_m3":8.6,"weight_kg":1820},"capacity_volume_m3":12.0,"capacity_weight_kg":5000,"temperature_c":2.0,"next_stop":None,"deviation":{"is_deviated":False,"reason":None}},
                {"vehicle_id":"V-103","vehicle_type":"e-bike","status":"enroute","last_update":now_iso(),"location":{"lat":12.9683,"lon":77.5849},"speed_kph":18.0,"battery_percent":28,"load":{"volume_m3":0.12,"weight_kg":12},"capacity_volume_m3":0.2,"capacity_weight_kg":20,"temperature_c":None,"next_stop":{"order_id":"O-3012","eta":None,"distance_km":1.1},"deviation":{"is_deviated":True,"reason":"roadworks"}},
            ],
            "orders":[
                {"order_id":"O-3007","customer":{"customer_id":"C-102","priority":"normal"},"status":"pending","assigned_vehicle":None,"pickup_or_delivery":"delivery","time_window":{"earliest":now_iso(),"latest":now_iso()},"service_duration_min":8,"volume_m3":0.5,"weight_kg":50,"address":{"line":"Cust A","lat":12.9750,"lon":77.5990},"temperature_requirement_c":None},
                {"order_id":"O-3012","customer":{"customer_id":"C-120","priority":"coldchain"},"status":"pending","assigned_vehicle":None,"pickup_or_delivery":"delivery","time_window":{"earliest":now_iso(),"latest":now_iso()},"service_duration_min":6,"volume_m3":6.0,"weight_kg":1000,"address":{"line":"Hospital H7","lat":12.9532,"lon":77.5910},"temperature_requirement_c":{"min":-5,"max":2}}
            ]
        }
        return sample
    elif data_source == "Paste JSON":
        if not paste_text:
            st.error("Paste JSON in sidebar.")
            st.stop()
        try:
            return json.loads(paste_text)
        except Exception as e:
            st.error(f"Invalid JSON: {e}")
            st.stop()
    elif data_source == "Upload JSON":
        if not uploaded_file:
            st.error("Upload file")
            st.stop()
        try:
            return json.load(uploaded_file)
        except Exception as e:
            st.error(f"Invalid file: {e}")
            st.stop()
    elif data_source == "Fetch URL (GET)":
        if not fetch_url:
            st.error("Enter URL")
            st.stop()
        try:
            resp = requests.get(fetch_url, timeout=10, verify=verify_ssl)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            st.error(f"Fetch error: {e}")
            st.stop()
    else:
        st.error("Unsupported source")
        st.stop()

data = load_snapshot()

warehouses = data.get("warehouses", [])
vehicles = data.get("vehicles", [])
orders = data.get("orders", [])

# Start WebSocket if requested
if enable_ws and WEBSOCKET_AVAILABLE and ws_url:
    if st.session_state["ws_runner"] is None:
        runner = WebSocketGPS(ws_url, verify_ssl)
        st.session_state["ws_runner"] = runner
        runner.start()
        st.sidebar.success("WebSocket started")
    else:
        runner = st.session_state["ws_runner"]
        if not runner.thread or not runner.thread.is_alive():
            runner.start()
            st.sidebar.success("WebSocket restarted")

# merge latest gps_feed batch if present
if st.session_state.get("gps_feed_batches"):
    last = st.session_state["gps_feed_batches"][-1]
    for incoming in last:
        if isinstance(incoming, dict) and incoming.get("vehicle_id"):
            for v in vehicles:
                if v["vehicle_id"] == incoming["vehicle_id"]:
                    if "location" in incoming: v["location"] = incoming["location"]
                    if "speed_kph" in incoming: v["speed_kph"] = incoming["speed_kph"]
                    if "fuel_percent" in incoming: v["fuel_percent"] = incoming["fuel_percent"]
                    if "temperature_c" in incoming: v["temperature_c"] = incoming["temperature_c"]
                    v["last_update"] = now_iso()

# simulate GPS jitter
if enable_sim_gps:
    jitter = 0.00008
    for v in vehicles:
        v["location"]["lat"] += jitter * (0.5 - (time.time() % 1))
        v["location"]["lon"] += jitter * (0.5 - (time.time() % 1))

# Detect alerts
detected_alerts=[]
for v in vehicles:
    if v.get("fuel_percent") is not None and v["fuel_percent"] < 20:
        detected_alerts.append({"time":now_iso(),"vehicle_id":v["vehicle_id"],"type":"low_fuel","msg":f"Fuel {v['fuel_percent']}%"})
    if v.get("battery_percent") is not None and v["battery_percent"] < 25:
        detected_alerts.append({"time":now_iso(),"vehicle_id":v["vehicle_id"],"type":"low_battery","msg":f"Battery {v['battery_percent']}%"})
    if v.get("deviation",{}).get("is_deviated"):
        detected_alerts.append({"time":now_iso(),"vehicle_id":v["vehicle_id"],"type":"deviation","msg":v.get("deviation",{}).get("reason")})
    if v.get("delay"):
        detected_alerts.append({"time":now_iso(),"vehicle_id":v["vehicle_id"],"type":"delay","msg":f"{v['delay'].get('expected_delay_minutes')} min"})
# cold chain
for o in orders:
    if o.get("assigned_vehicle"):
        veh = next((x for x in vehicles if x["vehicle_id"]==o["assigned_vehicle"]), None)
        if veh:
            br = cold_chain_violation(o, veh)
            if br:
                detected_alerts.append({"time":now_iso(),"order_id":o["order_id"],"vehicle_id":veh["vehicle_id"],"type":"temp_breach","msg":br})
# add to session notifications
for a in detected_alerts:
    st.session_state["notifications"].append(a)

# Automatic dispatch assignments
assignments = automatic_dispatch_assign(orders, vehicles, warehouses)
# apply to orders in-memory (simulation)
for a in assignments:
    for o in orders:
        if o["order_id"] == a["order_id"]:
            if a.get("assigned_vehicle"):
                o["assigned_vehicle"] = a["assigned_vehicle"]
                o["status"] = "assigned"
            break

# Dashboard
st.header("Dashboard")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Vehicles", len(vehicles))
c2.metric("Orders", len(orders))
c3.metric("Pending Orders", sum(1 for o in orders if o.get("status")!="delivered"))
c4.metric("Notifications", len(st.session_state["notifications"]))

# Charts
st.subheader("Fleet charts")
if vehicles:
    vdf = pd.DataFrame([{"vehicle_id":v["vehicle_id"], "type":v.get("vehicle_type"), "status":v.get("status"), "fuel":v.get("fuel_percent",np.nan)} for v in vehicles])
    fig_status = px.histogram(vdf, x="status", title="Vehicle status")
    fig_fuel = px.box(vdf, y="fuel", title="Fuel %")
    st.plotly_chart(fig_status, use_container_width=True)
    st.plotly_chart(fig_fuel, use_container_width=True)

# Map
st.subheader("Map")
vehicle_points=[{"lon":v["location"]["lon"], "lat":v["location"]["lat"], "label":v["vehicle_id"], "status":v.get("status")} for v in vehicles]
order_points=[]
for o in orders:
    a = o.get("address")
    if a and "lat" in a:
        order_points.append({"lon": a["lon"], "lat": a["lat"], "label": o["order_id"], "priority": o.get("customer",{}).get("priority")})
if map_choice=="PyDeck":
    layers=[]
    if vehicle_points:
        layers.append(pdk.Layer("ScatterplotLayer", vehicle_points, get_position='[lon, lat]', get_fill_color=[0,128,255], get_radius=120, pickable=True))
    if order_points:
        layers.append(pdk.Layer("ScatterplotLayer", order_points, get_position='[lon, lat]', get_fill_color=[255,64,64], get_radius=80, pickable=True))
    if vehicle_points:
        mid=(vehicle_points[0]["lat"], vehicle_points[0]["lon"])
    elif order_points:
        mid=(order_points[0]["lat"], order_points[0]["lon"])
    else:
        mid=(12.97,77.59)
    view=pdk.ViewState(latitude=mid[0], longitude=mid[1], zoom=12)
    st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view, tooltip={"text":"{label}"}))
else:
    if folium is None:
        st.warning("Folium not installed.")
    else:
        m=folium.Map(location=[12.97,77.59], zoom_start=12)
        for v in vehicle_points:
            folium.CircleMarker([v["lat"], v["lon"]], radius=6, color="blue", popup=v["label"]).add_to(m)
        for o in order_points:
            folium.CircleMarker([o["lat"], o["lon"]], radius=4, color="red", popup=o["label"]).add_to(m)
        st_folium(m, width=700, height=450)

# Per-vehicle LLM explanations
st.subheader("Per-vehicle analysis & LLM explanations")
genai_client = None
if enable_llm:
    if not base_url or not api_key:
        st.warning("Set base URL and API key to enable LLM.")
    else:
        genai_client = GenAIClient(base_url, api_key, verify=verify_ssl)

for v in vehicles:
    st.markdown(f"### 🚚 {v['vehicle_id']} — {v.get('status')}")
    analysis = {
        "vehicle_id": v["vehicle_id"],
        "status": v.get("status"),
        "location": v.get("location"),
        "speed_kph": v.get("speed_kph"),
        "fuel_percent": v.get("fuel_percent"),
        "battery_percent": v.get("battery_percent"),
        "next_stop": v.get("next_stop"),
        "issues": []
    }
    if v.get("fuel_percent") is not None and v["fuel_percent"]<20:
        analysis["issues"].append("low_fuel")
    if v.get("battery_percent") is not None and v["battery_percent"]<25:
        analysis["issues"].append("low_battery")
    if v.get("deviation",{}).get("is_deviated"):
        analysis["issues"].append("deviation")
    if v.get("delay"):
        analysis["issues"].append("delay")
    st.write(analysis)
    if genai_client:
        prompt = f"Convert this analysis into a short operational explanation for dispatchers (rationale, immediate actions, alternatives):\n\n{json.dumps(analysis, indent=2)}"
        explanation = genai_client.ask(prompt)
        st.info(explanation)
    else:
        st.info("LLM disabled. Provide API key & base URL in sidebar.")

# Assignments & reroute suggestions
st.subheader("Assignments & Reroute suggestions")
st.write("Auto-assignments applied (simulated):")
st.table(pd.DataFrame(assignments))
reroute_sugs = []
# simple reroute: for vehicles with issues, propose nearest idle
for v in vehicles:
    issues = []
    if v.get("fuel_percent") is not None and v["fuel_percent"] < 20: issues.append("low_fuel")
    if v.get("deviation",{}).get("is_deviated"): issues.append("deviation")
    if v.get("delay"): issues.append("delay")
    if issues:
        idle = [x for x in vehicles if x.get("status") in ("idle","stopped_loading") and x["vehicle_id"]!=v["vehicle_id"]]
        if idle:
            dlist = [{"vehicle_id":c["vehicle_id"], "dist": round(haversine(c["location"]["lat"],c["location"]["lon"], v["location"]["lat"], v["location"]["lon"]),2)} for c in idle]
            dlist.sort(key=lambda x:x["dist"])
            reroute_sugs.append({"from":v["vehicle_id"], "issues":issues, "suggest_reassign_to": dlist[0], "candidates": dlist[:3]})
        else:
            reroute_sugs.append({"from":v["vehicle_id"], "issues":issues, "note":"no idle candidate"})

if reroute_sugs:
    st.json(reroute_sugs)
else:
    st.write("No reroute suggestions.")

# Notifications
st.subheader("Notifications / Alerts")
if st.session_state["notifications"]:
    st.table(pd.DataFrame(st.session_state["notifications"]).sort_values("time", ascending=False).head(50))
else:
    st.write("No notifications.")

# VRP user-run
st.subheader("VRP Optimization (demo)")
if enable_ortools:
    if not ORTOOLS_AVAILABLE:
        st.warning("OR-Tools not installed.")
    else:
        if st.button("Run VRP (vehicles + orders)"):
            vehicle_positions = [(v["location"]["lat"], v["location"]["lon"]) for v in vehicles]
            order_positions = [(o["address"]["lat"], o["address"]["lon"]) for o in orders if o.get("status")!="delivered"]
            demands = [int(o.get("weight_kg",0)) for o in orders if o.get("status")!="delivered"]
            capacities=[]
            for v in vehicles:
                caps = v.get("capacity_weight_kg") or (10000 if v.get("vehicle_type") in ("truck","reefer-truck") else 2000)
                capacities.append(int(caps))
            if not vehicle_positions or not order_positions:
                st.warning("Need vehicles and orders")
            else:
                try:
                    locs = vehicle_positions + order_positions
                    routes, err = solve_cvrp(locs, [0]*len(vehicle_positions) + demands, capacities, num_vehicles=len(vehicle_positions), depot_index=0)
                    if routes:
                        st.success("VRP solved (demo).")
                        st.write(routes)
                    else:
                        st.error(f"VRP failed: {err}")
                except Exception as e:
                    st.error(f"VRP exception: {e}")
else:
    st.info("OR-Tools optimization disabled in sidebar.")

st.markdown("---")
st.markdown("Notes: This demo uses `Authorization: Bearer <key>` and posts to `/v1/chat/completions` (OpenAI-compatible). SSL verification is configurable in the sidebar (default is disabled to avoid cert issues). For production, prefer proper CA installation and secure secret management.")