import streamlit as st
import pandas as pd
from ortools.sat.python import cp_model

# Sayfa Ayarları
st.set_page_config(layout="wide", page_title="Hattı Dengeleme Sistemi")
st.title("🏭 Montaj Hattı Dengeleme & Operatör Atama Sistemi (Yüksek Hassasiyet)")

# =========================================================
# VERİ TANIMLARI
# =========================================================
t_raw = {
    1: 2.43,  2: 9.79,  3: 2.12,  4: 9.92,  5: 4.66,  6: 11.58, 7: 1.01,  8: 1.44,  9: 9.66, 10: 10.30, 
    11: 0.49, 12: 7.13, 13: 7.18, 14: 2.44, 15: 3.58, 16: 4.90, 17: 3.21, 18: 7.78, 19: 11.27, 20: 11.35, 
    21: 0.80, 22: 3.31, 23: 9.83, 24: 0.80, 25: 4.61, 26: 5.20, 27: 11.89, 28: 6.30, 29: 13.32, 30: 0.98,
    31: 14.20, 32: 6.13, 33: 0.98, 34: 14.49, 35: 3.14, 36: 12.12, 37: 1.07, 38: 5.14, 39: 5.63, 40: 0.57, 
    41: 10.13, 42: 0.90, 43: 1.39, 44: 1.43, 45: 0.51, 46: 10.74, 47: 5.65, 48: 7.38, 49: 1.71, 50: 15.09, 
    51: 7.31, 52: 6.93, 53: 10.72, 54: 1.31, 55: 6.45, 56: 2.39, 57: 0.89, 58: 11.06, 59: 8.02, 60: 6.48,
    61: 3.13, 62: 0.53, 63: 7.74
}

# Tam sayı hassasiyeti için 100 ile çarpıyoruz
SCALE = 100 
t = {i: int(round(val * SCALE)) for i, val in t_raw.items()}
I = range(1, 64)
J = range(1, 37)
W = range(1, 37)
P = [(i, i + 1) for i in range(1, 63)]
d_dist = {j: {k: 2 * abs(j - k) for k in J} for j in J}
BIG_M = sum(t.values())

# =========================================================
# YAN MENÜ (SIDEBAR)
# =========================================================
with st.sidebar:
    st.header("⚙️ Ayarlar")
    L = st.number_input("Maksimum Yürüme Mesafesi (L)", value=4)
    D_target = st.number_input("Hedef Üretim Miktarı (D)", value=32)
    T_shift = st.number_input("Vardiya Süresi (T - dk)", value=510)
    U_MAX = st.slider("Maks. Operatör Doluluğu (U_MAX)", 0.1, 1.0, 1.0, step=0.05)
    st.markdown("---")
    target_workers = st.slider("Detaylı Rapor İçin Operatör Seç", 1, 36, 29)

# =========================================================
# OPTİMİZE EDİLMİŞ OR-TOOLS ÇÖZÜCÜ
# =========================================================
@st.cache_data(show_spinner=False)
def solve_precision_model(num_w, L_val, D_val, T_val, U_limit):
    model = cp_model.CpModel()
    
    x = {(i, j): model.NewBoolVar(f'x{i}{j}') for i in I for j in J}
    y = {(w, j): model.NewBoolVar(f'y{w}{j}') for w in W for j in J}
    z = {w: model.NewBoolVar(f'z{w}') for w in W}
    l = {j: model.NewIntVar(0, BIG_M, f'l{j}') for j in J}
    q = {(w, j): model.NewIntVar(0, BIG_M, f'q{w}{j}') for w in W for j in J}
    C = model.NewIntVar(0, BIG_M, 'C')

    # Atama ve Öncelik Kısıtları
    for i in I: model.Add(sum(x[i, j] for j in J) == 1)
    for i, h in P: model.Add(sum(j * x[i, j] for j in J) <= sum(j * x[h, j] for j in J))
    for j in J: model.Add(l[j] == sum(t[i] * x[i, j] for i in I))
    for j in J: model.Add(sum(y[w, j] for w in W) == 1)
    for w in W:
        for j in J: model.Add(y[w, j] <= z[w])

    # Yük Dağıtımı ve Çevrim Süresi
    for w in W:
        for j in J:
            model.Add(q[w, j] <= l[j])
            model.Add(q[w, j] <= BIG_M * y[w, j])
            model.Add(q[w, j] >= l[j] - BIG_M * (1 - y[w, j]))
        model.Add(sum(q[w, j] for j in J) <= C)
    
    for j in J: model.Add(l[j] <= C)
    
    # Mesafe ve Doluluk Kısıtı (Hassas Hesaplama)
    for w in W:
        for j in J:
            for k in J:
                if j < k and d_dist[j][k] > L_val: model.Add(y[w, j] + y[w, k] <= 1)
        
        # D * Yük <= U * T (Tüm değerler SCALE ile çarpıldı)
        model.Add(D_val * sum(q[w, j] for j in J) <= int(round(U_limit * T_val * SCALE)))

    model.Add(sum(z[w] for w in W) == num_w)
    model.Minimize(C)
    
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 3
    status = solver.Solve(model)

    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        c_val = solver.Value(C) / SCALE
        return {
            "C": c_val,
            "ops": {j: [i for i in I if solver.Value(x[i, j]) == 1] for j in J},
            "w_st": {w: [j for j in J if solver.Value(y[w, j]) == 1] for w in W},
            "loads": {j: solver.Value(l[j]) / SCALE for j in J},
            "util": {w: (D_val * (sum(solver.Value(q[w, j]) for j in J) / SCALE) / T_val) * 100 for w in W}
        }
    return None

# =========================================================
# ANA EKRAN
# =========================================================
if st.button("🚀 Hattı Dengele"):
    summary_list = []
    results_store = {}
    
    with st.spinner("Analiz ediliyor..."):
        for n in range(1, 37):
            res = solve_precision_model(n, L, D_target, T_shift, U_MAX)
            if res:
                cap = T_shift / res['C']
                summary_list.append([n, f"{res['C']:.2f} dk", f"{cap:.2f} Adet", "✅" if cap >= D_target - 0.1 else "⚠️"])
                results_store[n] = res
            else:
                summary_list.append([n, "-", "-", "❌"])

    st.subheader("📊 Senaryo Özeti")
    st.table(pd.DataFrame(summary_list, columns=["İşçi Sayısı", "Çevrim Süresi", "Kapasite", "Durum"]))

    if target_workers in results_store:
        st.divider()
        res_t = results_store[target_workers]
        st.success(f"🎯 {target_workers} İşçi İçin Detaylar")
        
        c1, c2 = st.columns(2)
        with c1:
            st.write("**İstasyon Atamaları**")
            st.table(pd.DataFrame([[j, str(res_t['ops'][j]), f"{res_t['loads'][j]:.2f} dk"] for j in J if res_t['loads'][j] > 0], columns=["İst", "Operasyonlar", "Yük"]))
        with c2:
            st.write("**İşçi Verimliliği**")
            st.table(pd.DataFrame([[w, str(res_t['w_st'][w]), f"%{res_t['util'][w]:.2f}"] for w in W if res_t['w_st'][w]], columns=["Op", "İstasyonlar", "Doluluk"]))
