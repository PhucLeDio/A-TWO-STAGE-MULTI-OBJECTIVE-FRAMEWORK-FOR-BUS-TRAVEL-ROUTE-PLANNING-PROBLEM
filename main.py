# streamlit run main.py

import streamlit as st
import pandas as pd
import numpy as np
import folium
from streamlit_folium import st_folium
from numba import njit
import time
from streamlit_js_eval import get_geolocation
from math import radians, sin, cos, sqrt, asin
import streamlit.components.v1 as components

eps = 1e-6
MAX_WALK_KM = 0.8 # Đi bộ tối đa 800m

# ============================================================================== 
# 1. CẤU HÌNH & LOAD DỮ LIỆU
# ==============================================================================
st.set_page_config(page_title="HCM Smart Tour", layout="wide")

if 'tour_result' not in st.session_state:
    st.session_state.tour_result = None
if 'is_calculating' not in st.session_state:
    st.session_state.is_calculating = False
    
if 'my_lat' not in st.session_state:
    st.session_state.my_lat = 10.818547
if 'my_lon' not in st.session_state:
    st.session_state.my_lon = 106.628572

@st.cache_data
def load_data():
    # CHÚ Ý: Đảm bảo đường dẫn này trỏ đúng vào thư mục chứa data của bạn
    places = pd.read_csv('data v2/processed_data/places_cleaned.csv')
    buses_unique = pd.read_csv('data v2/processed_data/buses_unique.csv')
    bus_full = pd.read_csv('data v2/processed_data/busmap_hcm_full.csv')
    
    dist_places = np.load('data v2/processed_data/dist_places.npy').astype(np.float64)
    dist_place_to_bus = np.load('data v2/processed_data/dist_place_to_bus.npy')
    
    ratings = places['rating'].to_numpy(dtype=np.float64)
    visit_times = places['time_visit'].values.astype(np.float64)
    
    if ratings.max() > 0:
        ratings = ratings / ratings.max()
    
    return places, buses_unique, bus_full, dist_places, dist_place_to_bus, ratings, visit_times

places, buses_unique, bus_full, dist_places, dist_place_to_bus, ratings, visit_times = load_data()

# ============================================================================== 
# 2. CORE ALGORITHMS (MOACO - Phase 1)
# ==============================================================================
@njit(fastmath=True)
def haversine_vectorized_numba(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2)**2
    c = 2 * asin(sqrt(a))
    return R * c

@njit(fastmath=True)
def fast_evaluate(route, ratings, visit_times, start_dist, dist_matrix, speed_kmh):
    n_route = len(route)
    if n_route == 0: return 0.0, 99999.0
    total_sat = 0.0
    total_time = start_dist[route[0]] * 60 / (speed_kmh + eps)
    for i in range(n_route):
        node = route[i]
        total_sat += ratings[node]
        total_time += visit_times[node]
        if i < n_route - 1:
            total_time += dist_matrix[node, route[i+1]] * 60 / (speed_kmh + eps)
    return total_sat, total_time

@njit(fastmath=True)
def fast_two_opt(route, dist_matrix):
    n = len(route)
    if n < 4: return route
    best_route = route.copy()
    improved = True
    while improved:
        improved = False
        for i in range(n - 2):
            for j in range(i + 2, n):
                if j - i == 1: continue
                a, b = best_route[i], best_route[i+1]
                if j < n - 1:
                    c, d = best_route[j], best_route[j+1]
                else:
                    c, d = best_route[j], best_route[n-1]
                if dist_matrix[a, c] + dist_matrix[b, d] < dist_matrix[a, b] + dist_matrix[c, d] - 1e-6:
                    seg = best_route[i+1:j+1].copy()[::-1]
                    best_route[i+1:j+1] = seg
                    improved = True
    return best_route

@njit(fastmath=True)
def roulette_wheel_selection(candidates, probs):
    cumsum = np.cumsum(probs)
    val = np.random.random() * cumsum[-1]
    idx = np.searchsorted(cumsum, val)
    return candidates[min(idx, len(candidates)-1)]

@njit(fastmath=True)
def run_moaco_numba(n_ants, max_iter, n_nodes, k, dist_matrix, ratings, visit_times, start_dist, max_time, speed_kmh, alpha, beta, rho):
    EPS = 1e-9
    W_R, W_D = 1.0, 2.0
    phero_sat = np.full((n_nodes, n_nodes), 0.1)
    phero_time = np.full((n_nodes, n_nodes), 0.1)
    collected_routes = np.zeros((max_iter * n_ants, k + 2))
    count = 0

    for it in range(max_iter):
        delta_sat = np.zeros((n_nodes, n_nodes))
        delta_time = np.zeros((n_nodes, n_nodes))
        for ant in range(n_ants):
            route = np.empty(k, dtype=np.int64)
            visited = np.zeros(n_nodes, dtype=np.bool_)
            candidates_tmp = np.empty(n_nodes, dtype=np.int64)
            probs_tmp = np.empty(n_nodes, dtype=np.float64)
            cand_count = 0

            for i in range(n_nodes):
                t_estim = start_dist[i] * 60 / (speed_kmh + EPS) + visit_times[i]
                if t_estim <= max_time:
                    dist_safe = max(start_dist[i], 0.1)
                    inv_dist = 1.0 / dist_safe
                    h = (W_R * ratings[i]) + (W_D * inv_dist)
                    if h > 0:
                        candidates_tmp[cand_count] = i
                        probs_tmp[cand_count] = h
                        cand_count += 1
            if cand_count == 0: continue
            probs_arr = probs_tmp[:cand_count].copy()
            s = probs_arr.sum()
            if s > EPS: probs_arr = probs_arr / s
            else: probs_arr[:] = 1.0 / cand_count
            cand_arr = candidates_tmp[:cand_count]
            current = roulette_wheel_selection(cand_arr, probs_arr)

            route[0] = current
            visited[current] = True
            route_len = 1

            while route_len < k:
                cand_count_step = 0
                _, t_curr = fast_evaluate(route[:route_len], ratings, visit_times, start_dist, dist_matrix, speed_kmh)
                for j in range(n_nodes):
                    if not visited[j]:
                        travel_time = dist_matrix[current, j] * 60 / (speed_kmh + EPS)
                        if t_curr + travel_time + visit_times[j] <= max_time:
                            tau_s = phero_sat[current, j] ** alpha
                            tau_t = phero_time[current, j] ** alpha
                            sat_per_time = ratings[j] / (visit_times[j] + travel_time + EPS)
                            dist_factor = 1.0 / (dist_matrix[current, j] + EPS)
                            heur = 0.5*sat_per_time + 0.5*dist_factor
                            h = 0.5*(tau_s + tau_t) + 0.5*heur
                            if h > 0:
                                candidates_tmp[cand_count_step] = j
                                probs_tmp[cand_count_step] = h
                                cand_count_step += 1
                if cand_count_step == 0: break
                probs_sel = probs_tmp[:cand_count_step].copy()
                s2 = probs_sel.sum()
                if s2 > EPS: probs_sel = probs_sel / s2
                else: probs_sel[:] = 1.0 / cand_count_step
                cand_sel = candidates_tmp[:cand_count_step]
                next_node = roulette_wheel_selection(cand_sel, probs_sel)
                route[route_len] = next_node
                visited[next_node] = True
                current = next_node
                route_len += 1

            final_route = route[:route_len]
            if route_len > 1:
                first = final_route[0]
                last = final_route[-1]
                if start_dist[last] < start_dist[first]:
                    final_route = final_route[::-1]
            if route_len >= 4:
                final_route = fast_two_opt(final_route, dist_matrix)

            f_sat, f_time = fast_evaluate(final_route, ratings, visit_times, start_dist, dist_matrix, speed_kmh)
            if f_time <= max_time and route_len == k:
                collected_routes[count, 0] = f_sat
                collected_routes[count, 1] = f_time
                for idx_r in range(route_len):
                    collected_routes[count, 2 + idx_r] = final_route[idx_r]
                count += 1
                d_sat = (f_sat / route_len) / (1.0 + f_sat)
                d_time = 1.0 / (1.0 + (f_time / max_time))
                for r_idx in range(route_len - 1):
                    u = final_route[r_idx]
                    v = final_route[r_idx + 1]
                    delta_sat[u, v] += d_sat
                    delta_time[u, v] += d_time
        
        phero_sat = (1 - rho) * phero_sat + delta_sat
        phero_time = (1 - rho) * phero_time + delta_time
        
    return collected_routes[:count]

# ============================================================================== 
# 3. TRANSIT ROUTING FUNCTIONS (Phase 2)
# ==============================================================================
def haversine_vectorized_pd(lat1, lon1, lat2, lon2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    a = np.sin((lat2 - lat1)/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1)/2)**2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))

def get_nearby_stations(place_idx, max_dist=MAX_WALK_KM):
    distances = dist_place_to_bus[place_idx]
    nearby_indices = np.where(distances <= max_dist)[0]
    nearby_phys_lats = buses_unique.iloc[nearby_indices]['lat'].values
    nearby_phys_lngs = buses_unique.iloc[nearby_indices]['lng'].values
    matches = bus_full[bus_full['lat'].isin(nearby_phys_lats) & bus_full['lng'].isin(nearby_phys_lngs)].copy()
    p_lat, p_lon = places.iloc[place_idx]['lat'], places.iloc[place_idx]['lon']
    matches['walk_dist'] = haversine_vectorized_pd(p_lat, p_lon, matches['lat'].values, matches['lng'].values)
    return matches

def get_nearby_stations_by_coord(lat, lon, max_dist=MAX_WALK_KM):
    matches = bus_full.copy()
    matches['walk_dist'] = haversine_vectorized_pd(lat, lon, matches['lat'].values, matches['lng'].values)
    return matches[matches['walk_dist'] <= max_dist]

def find_direct_bus(placeA_idx, placeB_idx):
    cands_A = get_nearby_stations(placeA_idx)
    cands_B = get_nearby_stations(placeB_idx)
    if cands_A.empty or cands_B.empty: return None
    merged = pd.merge(cands_A, cands_B, on=['route_id', 'station_direction'], suffixes=('_A', '_B'))
    valid = merged[merged['station_order_A'] < merged['station_order_B']].copy()
    if valid.empty: return None
    valid['total_walk'] = valid['walk_dist_A'] + valid['walk_dist_B']
    return valid.sort_values('total_walk').iloc[0]

def find_direct_bus_from_coord(latA, lonA, placeB_idx):
    cands_A = get_nearby_stations_by_coord(latA, lonA)
    cands_B = get_nearby_stations(placeB_idx)
    if cands_A.empty or cands_B.empty: return None
    merged = pd.merge(cands_A, cands_B, on=['route_id', 'station_direction'], suffixes=('_A', '_B'))
    valid = merged[merged['station_order_A'] < merged['station_order_B']].copy()
    if valid.empty: return None
    valid['total_walk'] = valid['walk_dist_A'] + valid['walk_dist_B']
    return valid.sort_values('total_walk').iloc[0]

def find_1_transfer_bus(placeA_idx, placeB_idx):
    cands_A = get_nearby_stations(placeA_idx)
    cands_B = get_nearby_stations(placeB_idx)
    if cands_A.empty or cands_B.empty: return None
    
    cands_A_sub = cands_A[['route_id', 'station_direction', 'station_order', 'lat', 'lng', 'station_name', 'walk_dist', 'route_no']].rename(columns={
        'station_order': 'station_order_board', 'lat': 'lat_board', 'lng': 'lng_board', 
        'station_name': 'station_name_board', 'walk_dist': 'walk_dist_board', 'route_no': 'route_no_1_board'
    })
    downstream = pd.merge(bus_full, cands_A_sub, on=['route_id', 'station_direction'])
    downstream = downstream[downstream['station_order'] > downstream['station_order_board']]
    downstream = downstream.rename(columns={'route_id': 'route_id_1', 'station_direction': 'station_direction_1', 'station_order': 'station_order_1', 'station_name': 'station_name_1', 'route_no': 'route_no_1'})
    
    cands_B_sub = cands_B[['route_id', 'station_direction', 'station_order', 'lat', 'lng', 'station_name', 'walk_dist', 'route_no']].rename(columns={
        'station_order': 'station_order_alight', 'lat': 'lat_alight', 'lng': 'lng_alight', 
        'station_name': 'station_name_alight', 'walk_dist': 'walk_dist_alight', 'route_no': 'route_no_2_alight'
    })
    upstream = pd.merge(bus_full, cands_B_sub, on=['route_id', 'station_direction'])
    upstream = upstream[upstream['station_order'] < upstream['station_order_alight']]
    upstream = upstream.rename(columns={'route_id': 'route_id_2', 'station_direction': 'station_direction_2', 'station_order': 'station_order_2', 'station_name': 'station_name_2', 'route_no': 'route_no_2'})
    
    transfers = pd.merge(downstream, upstream, on=['lat', 'lng'])
    if transfers.empty: return None
    transfers['total_walk'] = transfers['walk_dist_board'] + transfers['walk_dist_alight']
    return transfers.sort_values('total_walk').iloc[0]

def find_1_transfer_bus_from_coord(latA, lonA, placeB_idx):
    cands_A = get_nearby_stations_by_coord(latA, lonA)
    cands_B = get_nearby_stations(placeB_idx)
    if cands_A.empty or cands_B.empty: return None
    
    cands_A_sub = cands_A[['route_id', 'station_direction', 'station_order', 'lat', 'lng', 'station_name', 'walk_dist', 'route_no']].rename(columns={
        'station_order': 'station_order_board', 'lat': 'lat_board', 'lng': 'lng_board', 
        'station_name': 'station_name_board', 'walk_dist': 'walk_dist_board', 'route_no': 'route_no_1_board'
    })
    downstream = pd.merge(bus_full, cands_A_sub, on=['route_id', 'station_direction'])
    downstream = downstream[downstream['station_order'] > downstream['station_order_board']]
    downstream = downstream.rename(columns={'route_id': 'route_id_1', 'station_direction': 'station_direction_1', 'station_order': 'station_order_1', 'station_name': 'station_name_1', 'route_no': 'route_no_1'})
    
    cands_B_sub = cands_B[['route_id', 'station_direction', 'station_order', 'lat', 'lng', 'station_name', 'walk_dist', 'route_no']].rename(columns={
        'station_order': 'station_order_alight', 'lat': 'lat_alight', 'lng': 'lng_alight', 
        'station_name': 'station_name_alight', 'walk_dist': 'walk_dist_alight', 'route_no': 'route_no_2_alight'
    })
    upstream = pd.merge(bus_full, cands_B_sub, on=['route_id', 'station_direction'])
    upstream = upstream[upstream['station_order'] < upstream['station_order_alight']]
    upstream = upstream.rename(columns={'route_id': 'route_id_2', 'station_direction': 'station_direction_2', 'station_order': 'station_order_2', 'station_name': 'station_name_2', 'route_no': 'route_no_2'})
    
    transfers = pd.merge(downstream, upstream, on=['lat', 'lng'])
    if transfers.empty: return None
    transfers['total_walk'] = transfers['walk_dist_board'] + transfers['walk_dist_alight']
    return transfers.sort_values('total_walk').iloc[0]

def parse_path_points(path_str):
    if pd.isna(path_str): return []
    points = []
    for pt in path_str.split():
        try:
            lon, lat = pt.split(',')
            points.append([float(lat), float(lon)])
        except: pass
    return points

def get_polyline_for_segment(route_id, direction, start_order, end_order):
    segment = bus_full[
        (bus_full['route_id'] == route_id) & 
        (bus_full['station_direction'] == direction) & 
        (bus_full['station_order'] > start_order) & 
        (bus_full['station_order'] <= end_order)
    ].sort_values('station_order')
    
    full_path = []
    for _, row in segment.iterrows():
        full_path.extend(parse_path_points(row['path_points']))
    return full_path

# ==============================================================================
# 4. CHỨC NĂNG CHÍNH (Kết hợp MOACO + Transit Mapping)
# ==============================================================================
def solve_and_build_map(user_lat, user_lon, k_target, max_time_min):
    lat2, lon2 = places['lat'].values, places['lon'].values
    dlat = np.radians(lat2) - np.radians(user_lat)
    dlon = np.radians(lon2) - np.radians(user_lon)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(user_lat))*np.cos(np.radians(lat2))*np.sin(dlon/2)**2
    start_dist = (6371 * 2 * np.arcsin(np.sqrt(a))).astype(np.float64)
    
    N_ANTS, MAX_ITER = 60, 150
    SPEED_KMH = 25.0
    
    # 1. Chạy thuật toán MOACO
    raw = run_moaco_numba(N_ANTS, MAX_ITER, len(places), k_target, dist_places, ratings, visit_times, start_dist, float(max_time_min), SPEED_KMH, 1.0, 3.0, 0.1)
    if len(raw) == 0: return None
    
    df_res = pd.DataFrame(raw[:, :k_target+2])
    best_row = df_res.sort_values(by=df_res.columns[0], ascending=False).iloc[0]
    route_indices = best_row[2:].astype(int).tolist()
    satisfaction = best_row[0]
    total_time = best_row[1]

    # 2. Xây dựng bản đồ Folium và chi tiết hành trình
    m = folium.Map(location=[user_lat, user_lon], zoom_start=13, tiles="cartodbpositron")
    folium.Marker([user_lat, user_lon], popup="Vị trí của bạn", icon=folium.Icon(color='green', icon='user', prefix='fa')).add_to(m)
    
    detailed_route = []
    total_walking_m = 0
    colors = ['#d62728', '#2ca02c', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#ff7f0e']

    # --- CHẶNG 0: Từ Khách đến POI 1 ---
    first_poi_idx = route_indices[0]
    first_poi = places.iloc[first_poi_idx]
    
    bus_from_home = find_direct_bus_from_coord(user_lat, user_lon, first_poi_idx)
    transfer_from_home = None if bus_from_home is not None else find_1_transfer_bus_from_coord(user_lat, user_lon, first_poi_idx)
    
    if bus_from_home is not None:
        walk_m = int(bus_from_home['total_walk'] * 1000)
        total_walking_m += walk_m
        detailed_route.append({
            'order': "Bắt đầu", 'place_name': "Vị trí xuất phát",
            'action': f"Đi bộ ra trạm {bus_from_home['station_name_A']} ➔ Lên tuyến {bus_from_home['route_no_A']} ➔ Xuống tại {bus_from_home['station_name_B']}", 'walk_m': f"{walk_m} m"
        })
        folium.PolyLine([[user_lat, user_lon], [bus_from_home['lat_A'], bus_from_home['lng_A']]], color='gray', weight=3, dash_array='4,4').add_to(m)
        board_popup = f"<b>🚌 Trạm Lên: {bus_from_home['station_name_A']}</b><br>Tuyến: {bus_from_home['route_no_A']}"
        folium.Marker([bus_from_home['lat_A'], bus_from_home['lng_A']], icon=folium.Icon(color='blue', icon='bus', prefix='fa'), popup=folium.Popup(board_popup, max_width=250)).add_to(m)
        path = get_polyline_for_segment(bus_from_home['route_id'], bus_from_home['station_direction'], bus_from_home['station_order_A'], bus_from_home['station_order_B'])
        if path: folium.PolyLine(path, color='#1f77b4', weight=5, opacity=0.8).add_to(m)
        folium.PolyLine([[bus_from_home['lat_B'], bus_from_home['lng_B']], [first_poi['lat'], first_poi['lon']]], color='gray', weight=3, dash_array='4,4').add_to(m)
    elif transfer_from_home is not None:
        walk_m = int(transfer_from_home['total_walk'] * 1000)
        total_walking_m += walk_m
        detailed_route.append({
            'order': "Bắt đầu", 'place_name': "Vị trí xuất phát",
            'action': f"Lên Tuyến {transfer_from_home['route_no_1_board']} tại {transfer_from_home['station_name_board']} ➔ Đổi sang Tuyến {transfer_from_home['route_no_2_alight']} tại {transfer_from_home['station_name_1']} ➔ Xuống {transfer_from_home['station_name_alight']}", 'walk_m': f"{walk_m} m"
        })
        folium.PolyLine([[user_lat, user_lon], [transfer_from_home['lat_board'], transfer_from_home['lng_board']]], color='gray', weight=3, dash_array='4,4').add_to(m)
        b_pop = f"<b>🚌 Trạm Lên: {transfer_from_home['station_name_board']}</b><br>Tuyến: {transfer_from_home['route_no_1_board']}"
        folium.Marker([transfer_from_home['lat_board'], transfer_from_home['lng_board']], icon=folium.Icon(color='blue', icon='bus', prefix='fa'), popup=folium.Popup(b_pop, max_width=250)).add_to(m)
        path1 = get_polyline_for_segment(transfer_from_home['route_id_1'], transfer_from_home['station_direction_1'], transfer_from_home['station_order_board'], transfer_from_home['station_order_1'])
        if path1: folium.PolyLine(path1, color='#1f77b4', weight=5, opacity=0.8).add_to(m)
        t_pop = f"<b>🔄 Trạm Nối Tuyến: {transfer_from_home['station_name_1']}</b><br>Đổi sang tuyến: {transfer_from_home['route_no_2_alight']}"
        folium.Marker([transfer_from_home['lat'], transfer_from_home['lng']], icon=folium.Icon(color='purple', icon='exchange', prefix='fa'), popup=folium.Popup(t_pop, max_width=250)).add_to(m)
        path2 = get_polyline_for_segment(transfer_from_home['route_id_2'], transfer_from_home['station_direction_2'], transfer_from_home['station_order_2'], transfer_from_home['station_order_alight'])
        if path2: folium.PolyLine(path2, color='#ff7f0e', weight=5, opacity=0.8).add_to(m)
        folium.PolyLine([[transfer_from_home['lat_alight'], transfer_from_home['lng_alight']], [first_poi['lat'], first_poi['lon']]], color='gray', weight=3, dash_array='4,4').add_to(m)
    else:
        detailed_route.append({'order': "Bắt đầu", 'place_name': "Vị trí xuất phát", 'action': "Không có tuyến. Bắt Grab/Taxi.", 'walk_m': "0 m"})
        folium.PolyLine([[user_lat, user_lon], [first_poi['lat'], first_poi['lon']]], color='#e74c3c', weight=4, dash_array='8,8', popup="Grab/Taxi").add_to(m)

    # --- CHẶNG 1 -> K: Giữa các POI ---
    for i in range(len(route_indices)):
        pA_idx = route_indices[i]
        place_A = places.iloc[pA_idx]
        
        folium.Marker(
            [place_A['lat'], place_A['lon']], 
            popup=f"<b>{i+1}. {place_A['name']}</b>", 
            icon=folium.Icon(color='red', icon=str(i+1), prefix='fa')
        ).add_to(m)
        
        if i < len(route_indices) - 1:
            pB_idx = route_indices[i+1]
            place_B = places.iloc[pB_idx]
            
            bus_opt = find_direct_bus(pA_idx, pB_idx)
            transfer_opt = None if bus_opt is not None else find_1_transfer_bus(pA_idx, pB_idx)
            
            if bus_opt is not None:
                walk_m = int(bus_opt['total_walk'] * 1000)
                total_walking_m += walk_m
                detailed_route.append({
                    'order': i+1, 'place_name': place_A['name'][:40],
                    'action': f"Đi bộ ra {bus_opt['station_name_A']} ➔ Bắt Tuyến {bus_opt['route_no_A']} ➔ Xuống tại {bus_opt['station_name_B']}", 'walk_m': f"{walk_m} m"
                })
                folium.PolyLine([[place_A['lat'], place_A['lon']], [bus_opt['lat_A'], bus_opt['lng_A']]], color='gray', weight=3, dash_array='4,4').add_to(m)
                board_popup = f"<b>🚌 Trạm Lên: {bus_opt['station_name_A']}</b><br>Tuyến: {bus_opt['route_no_A']}"
                folium.Marker([bus_opt['lat_A'], bus_opt['lng_A']], icon=folium.Icon(color='blue', icon='bus', prefix='fa'), popup=folium.Popup(board_popup, max_width=250)).add_to(m)
                path = get_polyline_for_segment(bus_opt['route_id'], bus_opt['station_direction'], bus_opt['station_order_A'], bus_opt['station_order_B'])
                if path: folium.PolyLine(path, color='#1f77b4', weight=5, opacity=0.8).add_to(m)
                folium.PolyLine([[bus_opt['lat_B'], bus_opt['lng_B']], [place_B['lat'], place_B['lon']]], color='gray', weight=3, dash_array='4,4').add_to(m)
                
            elif transfer_opt is not None:
                walk_m = int(transfer_opt['total_walk'] * 1000)
                total_walking_m += walk_m
                detailed_route.append({
                    'order': i+1, 'place_name': place_A['name'][:40],
                    'action': f"Lên Tuyến {transfer_opt['route_no_1_board']} tại {transfer_opt['station_name_board']} ➔ Đổi Tuyến {transfer_opt['route_no_2_alight']} tại {transfer_opt['station_name_1']} ➔ Xuống {transfer_opt['station_name_alight']}", 'walk_m': f"{walk_m} m"
                })
                folium.PolyLine([[place_A['lat'], place_A['lon']], [transfer_opt['lat_board'], transfer_opt['lng_board']]], color='gray', weight=3, dash_array='4,4').add_to(m)
                b_pop = f"<b>🚌 Trạm Lên: {transfer_opt['station_name_board']}</b><br>Tuyến: {transfer_opt['route_no_1_board']}"
                folium.Marker([transfer_opt['lat_board'], transfer_opt['lng_board']], icon=folium.Icon(color='blue', icon='bus', prefix='fa'), popup=folium.Popup(b_pop, max_width=250)).add_to(m)
                path1 = get_polyline_for_segment(transfer_opt['route_id_1'], transfer_opt['station_direction_1'], transfer_opt['station_order_board'], transfer_opt['station_order_1'])
                if path1: folium.PolyLine(path1, color='#1f77b4', weight=5, opacity=0.8).add_to(m)
                t_pop = f"<b>🔄 Trạm Nối Tuyến: {transfer_opt['station_name_1']}</b><br>Đổi sang tuyến: {transfer_opt['route_no_2_alight']}"
                folium.Marker([transfer_opt['lat'], transfer_opt['lng']], icon=folium.Icon(color='purple', icon='exchange', prefix='fa'), popup=folium.Popup(t_pop, max_width=250)).add_to(m)
                path2 = get_polyline_for_segment(transfer_opt['route_id_2'], transfer_opt['station_direction_2'], transfer_opt['station_order_2'], transfer_opt['station_order_alight'])
                if path2: folium.PolyLine(path2, color='#ff7f0e', weight=5, opacity=0.8).add_to(m)
                folium.PolyLine([[transfer_opt['lat_alight'], transfer_opt['lng_alight']], [place_B['lat'], place_B['lon']]], color='gray', weight=3, dash_array='4,4').add_to(m)
                
            else:
                detailed_route.append({'order': i+1, 'place_name': place_A['name'][:40], 'action': "Không có tuyến. Bắt Grab/Taxi.", 'walk_m': "0 m"})
                folium.PolyLine([[place_A['lat'], place_A['lon']], [place_B['lat'], place_B['lon']]], color='#e74c3c', weight=4, dash_array='8,8').add_to(m)
        
        if i == len(route_indices) - 1:
            detailed_route.append({'order': i+1, 'place_name': place_A['name'][:40], 'action': "Kết thúc hành trình. Chúc bạn vui vẻ!", 'walk_m': "0 m"})
            
    return {'map': m, 'route': detailed_route, 'sat': satisfaction, 'time': total_time, 'total_walk': total_walking_m, 'calc_time': 0}

# ==============================================================================
# 5. GIAO DIỆN STREAMLIT (UI)
# ==============================================================================

st.sidebar.title("⚙️ Cấu Hình Chuyến Đi")
st.sidebar.subheader("📍 Vị trí của bạn")

geolocation = get_geolocation()
if geolocation:
    new_lat = geolocation['coords']['latitude']
    new_lon = geolocation['coords']['longitude']
    if abs(new_lat - st.session_state.my_lat) > 0.0001 or abs(new_lon - st.session_state.my_lon) > 0.0001:
        st.session_state.my_lat = new_lat
        st.session_state.my_lon = new_lon
        st.rerun()

user_lat = st.sidebar.number_input("Vĩ độ (Latitude)", key="my_lat", format="%.5f")
user_lon = st.sidebar.number_input("Kinh độ (Longitude)", key="my_lon", format="%.5f")

if geolocation: st.sidebar.success("✅ Đã lấy tọa độ thực tế!")
else: st.sidebar.info("ℹ️ Cho phép trình duyệt truy cập vị trí để tự động điền.")

st.sidebar.subheader("🎯 Mong muốn")
k_input = st.sidebar.slider("Số địa điểm muốn đi (k)", 3, 12, 6)
time_input = st.sidebar.slider("Thời gian tối đa (giờ)", 2.0, 12.0, 8.0, 0.5)
max_time_min = time_input * 60

def on_click_run(): st.session_state.is_calculating = True
st.sidebar.button("🚀 TÌM LỘ TRÌNH TỐI ƯU", type="primary", on_click=on_click_run)

if st.session_state.is_calculating:
    with st.spinner(f'Đang tính toán tối ưu và khớp mạng lưới xe buýt TP.HCM...'):
        start_t = time.time()
        result = solve_and_build_map(user_lat, user_lon, k_input, max_time_min)
        if result:
            result['calc_time'] = time.time() - start_t
            st.session_state.tour_result = result
        else:
            st.session_state.tour_result = "ERROR"
    st.session_state.is_calculating = False

st.title("🗺️ HCM CITY INTELLIGENT TRANSIT TOUR PLANNER")

if st.session_state.tour_result == "ERROR":
    st.error("Không tìm thấy lộ trình nào thỏa mãn! Vui lòng tăng thời gian hoặc giảm số điểm.")
elif st.session_state.tour_result is not None:
    res = st.session_state.tour_result
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Độ hài lòng (Rating)", f"{res['sat']:.1f}/50")
    col2.metric("Thời gian ước tính", f"{res['time']:.0f} phút", f"/{max_time_min:.0f} phút")
    col3.metric("Tổng đi bộ ra trạm", f"{res['total_walk']} m")
    col4.metric("Tốc độ xử lý", f"{res['calc_time']:.2f}s")
    
    # Render bản đồ sinh sẵn từ Backend
    # st_folium(res['map'], width=1200, height=550)

    # THAY BẰNG DÒNG NÀY:
    components.html(res['map']._repr_html_(), height=550)
    
    st.subheader("📝 Lộ trình di chuyển chi tiết")
    display_data = []
    for stop in res['route']:
        display_data.append({
            "Chặng": str(stop['order']), # Ép kiểu tất cả về chuỗi (String) để PyArrow không bị bối rối
            "Địa điểm": str(stop['place_name']),
            "Hướng dẫn di chuyển đến trạm kế tiếp": str(stop['action']),
            "Đi bộ": str(stop['walk_m'])
        })
    # Thay use_container_width thành width='stretch' theo chuẩn Streamlit mới
    st.dataframe(pd.DataFrame(display_data), width="stretch", hide_index=True)

else:
    st.info("👈 Nhập thông tin và bấm 'TÌM LỘ TRÌNH' để hệ thống quét mạng lưới xe buýt tự động.")
    m_start = folium.Map(location=[user_lat, user_lon], zoom_start=13)
    folium.Marker([user_lat, user_lon], popup="Bạn ở đây", icon=folium.Icon(color='green', icon='user')).add_to(m_start)
    # st_folium(m_start, height=450, width=1200)
    components.html(m_start._repr_html_(), height=450)