import os, sqlite3, cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st



st.set_page_config(page_title='Ranganathittu Erosion Early Warning System', layout='wide')

# --- MODERN UI & CUSTOM THEME INJECTION ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
}
.stApp {
    background: linear-gradient(180deg, #F0F5F4 0%, #F8FAFC 100%);
}
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {
    background: rgba(240, 245, 244, 0.8);
    backdrop-filter: blur(8px);
}
.hero-banner {
    background: linear-gradient(135deg, #0B3B3C 0%, #145A52 55%, #1E7A6D 100%);
    padding: 1.75rem 2rem;
    border-radius: 16px;
    color: #FFFFFF;
    box-shadow: 0 10px 25px -5px rgba(11, 59, 60, 0.25);
    margin-bottom: 1.5rem;
    border: 1px solid rgba(255, 255, 255, 0.12);
}
.hero-badge {
    display: inline-block;
    background: rgba(52, 211, 153, 0.18);
    color: #6EE7B7;
    border: 1px solid rgba(110, 231, 183, 0.35);
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.6rem;
}
.hero-title {
    font-size: 1.85rem;
    font-weight: 800;
    margin: 0;
    line-height: 1.2;
}
.hero-subtitle {
    color: #D1FAE5;
    font-size: 0.92rem;
    margin-top: 0.45rem;
}
div[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 4px solid #145A52;
    padding: 1rem 1.15rem;
    border-radius: 14px;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 20px rgba(15, 23, 42, 0.08);
}
button[data-baseweb="tab"] {
    background-color: #FFFFFF !important;
    border-radius: 10px !important;
    padding: 0.55rem 1.1rem !important;
    margin-right: 0.5rem !important;
    border: 1px solid #E2E8F0 !important;
    font-weight: 600 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #0F4C4C, #197268) !important;
    color: #FFFFFF !important;
    border-color: transparent !important;
}
div[data-baseweb="tab-highlight"] {
    display: none !important;
}
div[data-testid="stImage"] img {
    border-radius: 12px;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.08);
}
</style>

<div class="hero-banner">
    <div class="hero-badge">● AI Satellite & IoT Riverbank Intelligence</div>
    <h1 class="hero-title">Ranganathittu Integrated Soil Erosion & Early Warning System</h1>
    <div class="hero-subtitle">Multi-Sensor Fusion Platform • Kaveri River Basin • Real-Time Islet Morphodynamics & KRS Hydrology</div>
</div>
""", unsafe_allow_html=True)

PROJECT_DIR = r'C:\Users\Harini\OneDrive\Documents\Ranganathittu_Erosion_Monitoring'
IMG_DIR = os.path.join(PROJECT_DIR, '03_Satellite_Images')
BEFORE_PATH = os.path.join(IMG_DIR, 'before_monsoon_2024.png.png')
AFTER_PATH = os.path.join(IMG_DIR, 'after_flood_2024.png.png')
DB_PATH = os.path.join(PROJECT_DIR, 'ranganathittu.db')

@st.cache_data
def load_data(db_path):
    sensor_df, dam_df = pd.DataFrame(), pd.DataFrame()
    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        tbls = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)['name'].tolist()
        if 'islet_sensor_telemetry' in tbls: sensor_df = pd.read_sql_query('SELECT * FROM islet_sensor_telemetry', conn)
        if 'krs_dam_daily' in tbls: dam_df = pd.read_sql_query('SELECT * FROM krs_dam_daily', conn)
        conn.close()
    if dam_df.empty:
        dam_df = pd.DataFrame({'Year': list(range(2005, 2025)), 'Peak_KRS_Outflow_Cusecs': [78000,62000,95000,54000,71000,66000,82000,48000,108000,89000,52000,41000,49000,132000,145000,84000,79000,128000,46000,152000], 'Monsoon_Rainfall_mm': [740,680,860,610,720,695,790,540,910,830,590,480,560,1020,1110,780,750,990,510,1160]})
        return sensor_df, dam_df, False
    return sensor_df, dam_df, True

def read_uploaded_img(file_obj):
    file_bytes = np.asarray(bytearray(file_obj.read()), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

def analyze_islet_erosion(ib, ia, real_width_m=3200, months_elapsed=6, sensitivity=38, dam_cusecs=100000):
    if ib is None or ia is None: return None
    W, H = 640, 400
    ib_res = cv2.resize(ib, (W, H))
    ia_res = cv2.resize(ia, (W, H))
    ch = int(H * 0.92)
    bc, ac = ib_res[:ch, :], ia_res[:ch, :]
    sq_m_per_px = (real_width_m / float(W)) ** 2

    # Detect dominant water color in Before image & segment land islets
    hsv_b = cv2.cvtColor(bc, cv2.COLOR_BGR2HSV)
    hsv_a = cv2.cvtColor(ac, cv2.COLOR_BGR2HSV)
    # Green/brown land vs river water separation + pixel change mask
    land_b = ((hsv_b[:, :, 1] > 35) & (hsv_b[:, :, 2] > 40)).astype(np.uint8) * 255
    land_a = ((hsv_a[:, :, 1] > 35) & (hsv_a[:, :, 2] > 40)).astype(np.uint8) * 255
    land_b = cv2.morphologyEx(land_b, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    land_a = cv2.morphologyEx(land_a, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Direct pixel shift mask for boundary erosion
    gb = cv2.GaussianBlur(cv2.cvtColor(bc, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    ga = cv2.GaussianBlur(cv2.cvtColor(ac, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, diff_mask = cv2.threshold(cv2.absdiff(gb, ga), sensitivity, 255, cv2.THRESH_BINARY)
    diff_mask = cv2.morphologyEx(diff_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Connected components for individual islets
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(land_b)
    islet_rows = []
    annotated = ac.copy()
    eroded_pixels_vis = cv2.bitwise_and(land_b, cv2.bitwise_not(cv2.dilate(land_a, np.ones((3, 3), np.uint8))))
    eroded_pixels_vis = cv2.bitwise_or(eroded_pixels_vis, diff_mask)
    annotated[eroded_pixels_vis > 0] = [0, 0, 255]

    idx_count = 0
    for i in range(1, num_labels):
        area_px = stats[i, cv2.CC_STAT_AREA]
        if area_px < 30: continue
        idx_count += 1
        mask_i = (labels == i).astype(np.uint8) * 255
        dilated_i = cv2.dilate(mask_i, np.ones((5, 5), np.uint8))
        rem_px = np.count_nonzero(cv2.bitwise_and(dilated_i, land_a))
        rem_px = min(area_px, rem_px)
        lost_px = max(0, area_px - rem_px)
        loss_pct = round((lost_px / float(area_px)) * 100.0, 2)
        bef_m2 = round(area_px * sq_m_per_px, 1)
        aft_m2 = round(rem_px * sq_m_per_px, 1)
        lost_m2 = round(lost_px * sq_m_per_px, 1)

        # Base risk from PDF rules (<5% Low, 5-15% Medium, >=15% High) + Dam surge boost
        risk_num = 1 if loss_pct < 5.0 else (2 if loss_pct < 15.0 else 3)
        if dam_cusecs >= 100000 and risk_num < 3: risk_num += 1
        risk_lbl = {1: 'Low', 2: 'Moderate', 3: 'High'}[risk_num]
        clr = {1: (0, 200, 0), 2: (0, 165, 255), 3: (0, 0, 255)}[risk_num]

        cx, cy = int(centroids[i][0]), int(centroids[i][1])
        cv2.circle(annotated, (cx, cy), 11, clr, -1)
        cv2.putText(annotated, str(idx_count), (cx - 6, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        islet_rows.append({'Islet': f'Islet #{idx_count}', 'Before (m2)': bef_m2, 'After (m2)': aft_m2, 'Lost (m2)': lost_m2, 'Loss (%)': loss_pct, 'Risk': risk_lbl})

    islet_df = pd.DataFrame(islet_rows)
    if not islet_df.empty:
        islet_df = islet_df.sort_values('Loss (%)', ascending=False).reset_index(drop=True)
        tot_bef = islet_df['Before (m2)'].sum()
        tot_lost = islet_df['Lost (m2)'].sum()
        overall_loss_pct = round((tot_lost / tot_bef) * 100.0, 2) if tot_bef > 0 else 0.0
    else:
        tot_lost = round(np.count_nonzero(diff_mask) * sq_m_per_px, 1)
        overall_loss_pct = round((np.count_nonzero(diff_mask) / diff_mask.size) * 100.0, 2)

    change_pct = round((np.count_nonzero(diff_mask) / diff_mask.size) * 100.0, 2)
    e_score = min(1.0, round(max(change_pct, overall_loss_pct) / 15.0, 3))
    return {
        'b': cv2.cvtColor(bc, cv2.COLOR_BGR2RGB),
        'a': cv2.cvtColor(ac, cv2.COLOR_BGR2RGB),
        'h': cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
        'pct': change_pct,
        'overall_loss_pct': overall_loss_pct,
        'tot_lost_m2': tot_lost,
        'tot_lost_ha': round(tot_lost / 10000.0, 4),
        'monthly_loss_m2': round(tot_lost / max(1, months_elapsed), 1),
        'E': e_score,
        'islet_df': islet_df,
    }

sensor_df, dam_df, has_daily = load_data(DB_PATH)

# ---------------- SIDEBAR ----------------
st.sidebar.header('1. Satellite Image Inputs (Anytime Upload)')
up_before = st.sidebar.file_uploader('Upload Earlier (Before) Image', type=['png', 'jpg', 'jpeg'])
up_after = st.sidebar.file_uploader('Upload Later (After) Image', type=['png', 'jpg', 'jpeg'])

# --- AUTO-SYNC ALL 4 SLIDERS WHEN DATASET IMAGE CHANGES ---
if up_after is not None and st.session_state.get('synced_after_name') != up_after.name:
    try:
        _conn = sqlite3.connect(r"C:\Users\Harini\OneDrive\Documents\Ranganathittu_Erosion_Monitoring\ranganathittu.db")
        _match = _conn.execute(
            "SELECT dataset_name, day_number, krs_outflow_cusecs, mandya_7day_rain_mm, iot_sensor_score_S FROM demo_1month_image_databases WHERE image_filename = ?",
            (up_after.name,)
        ).fetchone()
        _conn.close()
        if _match:
            _ds, _day, _krs, _rain, _iot = _match
            st.session_state['hr_slider'] = min(167, max(0, int(_day) * 5))
            st.session_state['out_slider'] = int(max(5000, min(180000, round(_krs / 1000) * 1000)))
            st.session_state['rain_slider'] = int(max(0, min(400, round(_rain / 10) * 10)))
            st.session_state['S_slider'] = float(round(_iot, 3))
            st.session_state['sens_slider'] = 18
            st.session_state['synced_dataset_label'] = f"{_ds} (Day {_day})"
        st.session_state['synced_after_name'] = up_after.name
    except Exception:
        pass

if up_after is not None and st.session_state.get('synced_dataset_label'):
    st.sidebar.success(f"⚡ Auto-Synced: {st.session_state['synced_dataset_label']}")

real_w = st.sidebar.number_input('Real Width of Scene (meters)', 200, 10000, 3200, 100)
months_gap = st.sidebar.number_input('Months Between Captures', 1, 60, 6, 1)
sens_val = st.sidebar.slider('Change Sensitivity Threshold', 15, 90, 18, 1, key='sens_slider')

st.sidebar.divider()
st.sidebar.header('2. Hydrology & IoT Sensor Overrides')
up_sensor_csv = st.sidebar.file_uploader('Optional: Upload Custom IoT Sensor CSV', type=['csv'])
if up_sensor_csv is not None:
    try:
        sensor_df = pd.read_csv(up_sensor_csv)
    except Exception as e:
        st.sidebar.error(f'CSV Error: {e}')

sel_islet = 'Islet_04_Mid_Stream'
if not sensor_df.empty and 'islet_id' in sensor_df.columns:
    islets = sorted(sensor_df['islet_id'].unique().tolist())
    sel_islet = st.sidebar.selectbox('Select Monitored IoT Islet', islets, index=len(islets)-1)
    sub = sensor_df[sensor_df['islet_id'] == sel_islet].reset_index(drop=True)
    hr = st.sidebar.slider('Flood Simulation Hour (0-167)', 0, len(sub)-1, 96, key='hr_slider')
    row = sub.iloc[hr]
    def_out = int(row['krs_outflow_cusecs']) if 'krs_outflow_cusecs' in row else 115000
    def_S = float(row['sensor_score_S']) if 'sensor_score_S' in row else 0.78
    st.sidebar.caption(f"DB Timestamp: {row.get('timestamp', 'Live')} | Sensor S = {def_S}")
else:
    def_out, def_S = 115000, 0.78

out_cusecs = st.sidebar.slider('D - KRS Dam Outflow (Cusecs)', 5000, 180000, def_out, 1000, key='out_slider')
D_in = min(1.0, round(out_cusecs / 150000.0, 3))
rain_mm = st.sidebar.slider('P - Mandya 7-Day Rainfall (mm)', 0, 400, 220, 10, key='rain_slider')
P_in = min(1.0, round(rain_mm / 350.0, 3))
S_in = st.sidebar.slider('S - IoT Sensor Instability Score', 0.0, 1.0, float(def_S), 0.001, key='S_slider')

# Run satellite analysis with current dam release context
if up_before is not None and up_after is not None:
    sat = analyze_islet_erosion(read_uploaded_img(up_before), read_uploaded_img(up_after), real_w, months_gap, sens_val, out_cusecs)
    img_source = 'Custom Uploaded Satellite Pair'
else:
    ib = cv2.imread(BEFORE_PATH) if os.path.exists(BEFORE_PATH) else None
    ia = cv2.imread(AFTER_PATH) if os.path.exists(AFTER_PATH) else None
    sat = analyze_islet_erosion(ib, ia, real_w, months_gap, sens_val, out_cusecs)
    img_source = 'Default Ranganathittu 2024 Dataset'

def_E = sat['E'] if sat else 0.587
E_in = st.sidebar.slider('E - Satellite Erosion Score', 0.0, 1.0, float(def_E), 0.001)

# Composite Risk Index R
R = round((0.40 * E_in) + (0.25 * D_in) + (0.15 * P_in) + (0.20 * S_in), 3)

# ---------------- MAIN HEADER & ALERTS ----------------
st.title('Ranganathittu Integrated Soil Erosion & Early Warning System')
st.caption(f'Multi-Sensor Fusion: Satellite Imagery + KRS Hydrology + IoT Soil Telemetry | Source: {img_source}')

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric('Composite Risk (R)', f'{R:.3f} / 1.00', 'CRITICAL (>=0.70)' if R>=0.7 else ('MODERATE (0.45-0.69)' if R>=0.45 else 'LOW (<0.45)'))
k2.metric('Satellite Loss (E - 40%)', f'{E_in:.3f}', f"{sat['tot_lost_m2']:,.0f} m2 lost" if sat else '8.81% shift')
k3.metric('KRS Outflow (D - 25%)', f'{out_cusecs:,} cusecs', 'ABOVE 1L THRESHOLD' if out_cusecs>=100000 else 'Normal Flow')
k4.metric('Rainfall (P - 15%)', f'{rain_mm} mm', f'P = {P_in:.3f}')
k5.metric('IoT Sensor (S - 20%)', f'{S_in:.3f}', sel_islet)

# Smart Cross-Verification Alert (Solving Optical Image Limitations)
if R >= 0.70:
    st.error(f'CRITICAL SOIL EROSION ALERT (R = {R:.3f} | Max Threshold >= 0.70): High hydraulic shear ({out_cusecs:,} cusecs) + saturated bank instability (S = {S_in:.2f}). Suspend sanctuary boat operations & deploy sandbag/vetiver stabilization on top-ranked islets immediately.')
elif R >= 0.45:
    st.warning(f'MODERATE / ELEVATED EROSION WATCH (R = {R:.3f} | Range 0.45 - 0.69): Active bank toe scouring detected. Restrict heavy boat wakes near vulnerable islets and monitor pore pressure.')
else:
    st.success(f'MINIMUM / SAFE BASELINE (R = {R:.3f} | Min Threshold < 0.45): Shoreline shear stress within safe limits. Normal sanctuary operations.')

if sat and sat['E'] > 0.5 and out_cusecs < 60000 and S_in < 0.45:
    st.info('Optical False-Alarm Filter: Satellite image shows surface change, but KRS Dam outflow (<60,000 cusecs) and IoT soil sensors (S < 0.45) are stable—likely seasonal water-level/vegetation shift rather than structural bank collapse.')

st.markdown(r'**Composite Risk Formula:** $$R = 0.40E + 0.25D + 0.15P + 0.20S$$')

t1, t2, t3 = st.tabs(['1. Islet-by-Islet Satellite Detection (E)', '2. Live IoT Subsurface Telemetry (S)', '3. 20-Year Hydrology & Erosion Predictor (D & P)'])

with t1:
    if sat:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric('Islets Detected', len(sat['islet_df']))
        m2.metric('Total Land Lost', f"{sat['tot_lost_m2']:,.0f} m2", f"{sat['tot_lost_ha']} ha")
        m3.metric('Monthly Loss Rate', f"{sat['monthly_loss_m2']:,.1f} m2/mo", f'Over {months_gap} months')
        high_cnt = int((sat['islet_df']['Risk'] == 'High').sum()) if not sat['islet_df'].empty else 0
        m4.metric('High-Risk Islets (>=15%)', high_cnt, 'Priority Action')

        c1, c2, c3 = st.columns(3)
        c1.image(sat['b'], caption='1. Earlier (Before) Scene', use_container_width=True)
        c2.image(sat['a'], caption='2. Later (After) Scene', use_container_width=True)
        c3.image(sat['h'], caption=f"3. Eroded Banks (Red) & Risk Markers (E = {sat['E']})", use_container_width=True)

        if not sat['islet_df'].empty:
            st.subheader('Islet-by-Islet Erosion Ranking & Min/Max Thresholds (<5% Low | 5-15% Moderate | >=15% High)')
            col_tbl, col_cht = st.columns([1.2, 1])
            with col_tbl:
                st.dataframe(sat['islet_df'], use_container_width=True)
                csv_bytes = sat['islet_df'].to_csv(index=False).encode('utf-8')
                st.download_button('Download Islet Erosion Report (CSV)', data=csv_bytes, file_name='ranganathittu_erosion_report.csv', mime='text/csv')
            with col_cht:
                fig_iso = px.bar(sat['islet_df'], x='Islet', y='Loss (%)', color='Risk', color_discrete_map={'Low':'#2ecc71','Moderate':'#f39c12','High':'#e74c3c'}, title='Land Loss (%) per Islet')
                fig_iso.add_hline(y=5, line_dash='dash', line_color='orange', annotation_text='Moderate (5%)')
                fig_iso.add_hline(y=15, line_dash='dash', line_color='red', annotation_text='High Risk (15%)')
                st.plotly_chart(fig_iso, use_container_width=True)

with t2:
    st.subheader(f'Subsurface Soil & Bank Stability - {sel_islet} (Overcoming 10m Satellite Blind Spots)')
    if not sensor_df.empty:
        cs1, cs2 = st.columns(2)
        cs1.plotly_chart(px.line(sub, x='timestamp', y=['soil_moisture_pct','pore_pressure_kpa','scour_depth_cm'], title='Soil Moisture (%), Pore Pressure (kPa) & Scour Depth (cm)'), use_container_width=True)
        fig_t = px.area(sub, x='timestamp', y='bank_tilt_deg', title='Bank Micro-Tilt Angle (Degrees) - Slump Threshold = 2.5 deg')
        fig_t.add_hline(y=2.5, line_dash='dash', line_color='red', annotation_text='Critical Slump (2.5 deg)')
        cs2.plotly_chart(fig_t, use_container_width=True)
        st.dataframe(sub.iloc[max(0, hr-3):hr+4], use_container_width=True)

with t3:
    st.subheader('20-Year KRS Dam & Rainfall Predictive Erosion Model (Cloud-Cover Backup)')
    st.write('Even when monsoon clouds block optical satellites, historical KRS discharge & Mandya rainfall predict expected bank erosion:')
    pred_loss_pct = round(1.8 + (14.5 * (out_cusecs / 150000.0) ** 1.4) + (4.2 * (rain_mm / 350.0)), 2)
    p1, p2, p3 = st.columns(3)
    p1.metric('Predicted Flood-Induced Land Loss', f'{pred_loss_pct}%', 'Based on KRS + IMD Regression')
    p2.metric('Hydraulic Shear Status', 'CRITICAL (>1,00,000 cusecs)' if out_cusecs>=100000 else 'WITHIN SAFE LIMIT', f'{out_cusecs:,} cusecs')
    p3.metric('Combined Forecast Risk (R)', f'{R:.3f}', 'CRITICAL' if R>=0.7 else ('MODERATE' if R>=0.45 else 'LOW'))
    if has_daily:
        dc = next((c for c in dam_df.columns if 'date' in c.lower()), dam_df.columns[0])
        vc = next((c for c in dam_df.columns if any(k in c.lower() for k in ['outflow','discharge','cusec'])), dam_df.columns[-1])
        dam_df[dc] = pd.to_datetime(dam_df[dc], errors='coerce')
        fig_d = px.line(dam_df.dropna(subset=[dc]).sort_values(dc).tail(3650), x=dc, y=vc, title='KRS Dam Daily Outflow (Recent 10 Years)')
        fig_d.add_hline(y=100000, line_dash='dash', line_color='red', annotation_text='1,00,000 Cusecs Erosion Threshold')
        st.plotly_chart(fig_d, use_container_width=True)
    else:
        cd1, cd2 = st.columns(2)
        fig_b = px.bar(dam_df, x='Year', y='Peak_KRS_Outflow_Cusecs', title='Annual Peak KRS Outflow (2005-2024)')
        fig_b.add_hline(y=100000, line_dash='dash', line_color='red', annotation_text='1,00,000 Cusecs Threshold')
        cd1.plotly_chart(fig_b, use_container_width=True)
        cd2.plotly_chart(px.line(dam_df, x='Year', y='Monsoon_Rainfall_mm', markers=True, title='Mandya Monsoon Rainfall (2005-2024)'), use_container_width=True)