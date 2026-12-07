import streamlit as st
import requests
import numpy as np
from scipy.stats import poisson
from datetime import date

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="Mi Pronosticador Pro", page_icon="⚽", layout="wide")

API_FOOTBALL_KEY = st.secrets["API_FOOTBALL_KEY"]
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]

HEADERS_AF = {
    "x-apisports-key": API_FOOTBALL_KEY
}

# --- FUNCIONES DE API-FOOTBALL ---
@st.cache_data(ttl=3600)
def obtener_partidos(fecha_str):
    url = f"https://v3.football.api-sports.io/fixtures?date={fecha_str}"
    r = requests.get(url, headers=HEADERS_AF, timeout=15)
    if r.status_code == 200:
        return r.json().get("response", [])
    return []

@st.cache_data(ttl=3600)
def obtener_prediccion_y_stats(fixture_id):
    url = f"https://v3.football.api-sports.io/predictions?fixture={fixture_id}"
    r = requests.get(url, headers=HEADERS_AF, timeout=15)
    if r.status_code == 200 and r.json().get("response"):
        return r.json()["response"][0]
    return None

@st.cache_data(ttl=1800)
def obtener_cuotas(fixture_id):
    url = f"https://v3.football.api-sports.io/odds?fixture={fixture_id}"
    r = requests.get(url, headers=HEADERS_AF, timeout=15)
    cuotas = {"1": None, "X": None, "2": None, "Over 2.5": None, "Under 2.5": None}
    if r.status_code == 200 and r.json().get("response"):
        bookmakers = r.json()["response"][0].get("bookmakers", [])
        for bk in bookmakers:
            for bet in bk.get("bets", []):
                if bet["name"] == "Match Winner" and not cuotas["1"]:
                    for v in bet["values"]:
                        if v["value"] == "Home": cuotas["1"] = float(v["odd"])
                        elif v["value"] == "Draw": cuotas["X"] = float(v["odd"])
                        elif v["value"] == "Away": cuotas["2"] = float(v["odd"])
                if bet["name"] == "Goals Over/Under" and not cuotas["Over 2.5"]:
                    for v in bet["values"]:
                        if v["value"] == "Over 2.5": cuotas["Over 2.5"] = float(v["odd"])
                        elif v["value"] == "Under 2.5": cuotas["Under 2.5"] = float(v["odd"])
            if cuotas["1"] and cuotas["Over 2.5"]:
                break
    return cuotas

# --- MOTOR MATEMÁTICO (POISSON + DIXON-COLES + DE-VIG + KELLY) ---
def dixon_coles_tau(x, y, lam, mu, rho=-0.10):
    if x == 0 and y == 0: return 1 - (lam * mu * rho)
    if x == 0 and y == 1: return 1 + (lam * rho)
    if x == 1 and y == 0: return 1 + (mu * rho)
    if x == 1 and y == 1: return 1 - rho
    return 1.0

def calcular_probabilidades(lam_home, lam_away):
    max_goles = 8
    matriz = np.zeros((max_goles, max_goles))
    for i in range(max_goles):
        for j in range(max_goles):
            p = poisson.pmf(i, lam_home) * poisson.pmf(j, lam_away)
            matriz[i, j] = p * dixon_coles_tau(i, j, lam_home, lam_away)
    matriz /= matriz.sum()

    p_home = np.sum(np.tril(matriz, -1))
    p_draw = np.sum(np.diag(matriz))
    p_away = np.sum(np.triu(matriz, 1))
    
    p_over25 = 0.0
    for i in range(max_goles):
        for j in range(max_goles):
            if i + j > 2.5:
                p_over25 += matriz[i, j]
    p_under25 = 1.0 - p_over25

    return {
        "1": p_home, "X": p_draw, "2": p_away,
        "Over 2.5": p_over25, "Under 2.5": p_under25
    }

def calcular_ev_y_kelly(prob, cuota, banca, fraccion=0.25):
    if not cuota or cuota <= 1.01:
        return 0.0, 0.0
    ev = (prob * cuota) - 1.0
    b = cuota - 1.0
    kelly = ((b * prob) - (1.0 - prob)) / b
    stake_pct = max(0.0, kelly * fraccion)
    stake_pct = min(stake_pct, 0.08)  # Tope de seguridad: máx 8% de la banca
    return ev, round(banca * stake_pct, 2)

# --- ANÁLISIS CON GEMINI ---
def analizar_con_ia(partido_nombre, datos_resumen):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    prompt = f"""Eres un analista deportivo cuantitativo. Analiza este partido en máximo 3 líneas directas y claras en español:
Partido: {partido_nombre}
Datos calculados: {datos_resumen}
Indica por qué la opción recomendada tiene sustento matemático y menciona el principal riesgo del partido."""
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    try:
        r = requests.post(url, json=payload, timeout=15)
        if r.status_code == 200:
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
        return f"IA no disponible (código {r.status_code}). Revisa tu clave de Google AI Studio."
    except Exception as e:
        return f"Error al conectar con IA: {e}"

# --- INTERFAZ DE USUARIO ---
st.title("⚽ Mi Pronosticador Cuantitativo + IA")
st.caption("Modelo Poisson + Ajuste Dixon-Coles + Valor Esperado (EV) + Criterio de Kelly (1/4)")

with st.sidebar:
    st.header("⚙️ Configuración")
    banca = st.number_input("Tu Banca actual (S/)", min_value=10.0, value=200.0, step=10.0)
    fecha_sel = st.date_input("Fecha de partidos", value=date.today())
    st.info("💡 Plan gratuito de API-Football: 100 consultas/día. Selecciona solo los partidos que te interesen analizar.")

partidos = obtener_partidos(fecha_sel.strftime("%Y-%m-%d"))

if not partidos:
    st.warning("No se encontraron partidos para esta fecha o se alcanzó el límite diario de la API.")
    st.stop()

# Filtro por ligas
ligas = sorted(list(set(f"{p['league']['country']} - {p['league']['name']}" for p in partidos)))
liga_sel = st.selectbox("Filtrar por Liga (opcional)", ["Todas las ligas"] + ligas)

partidos_filtrados = partidos if liga_sel == "Todas las ligas" else [
    p for p in partidos if f"{p['league']['country']} - {p['league']['name']}" == liga_sel
]

opciones = {
    f"{p['teams']['home']['name']} vs {p['teams']['away']['name']} ({p['league']['name']})": p
    for p in partidos_filtrados
}

seleccionados = st.multiselect(
    "Elige los partidos a analizar (recomendado: 2 a 6 partidos):",
    options=list(opciones.keys())
)

if st.button("🚀 Analizar Partidos Seleccionados", type="primary") and seleccionados:
    resultados_globales = []
    
    for nombre in seleccionados:
        p = opciones[nombre]
        fid = p["fixture"]["id"]
        
        with st.spinner(f"Analizando {nombre}..."):
            pred = obtener_prediccion_y_stats(fid)
            cuotas = obtener_cuotas(fid)
            
            # Estimar lambdas (goles esperados) desde estadísticas recientes
            lam_h, lam_a = 1.35, 1.15
            if pred and pred.get("teams"):
                try:
                    gf_h = float(pred["teams"]["home"]["last_5"]["goals"]["for"]["average"] or 1.3)
                    ga_a = float(pred["teams"]["away"]["last_5"]["goals"]["against"]["average"] or 1.2)
                    gf_a = float(pred["teams"]["away"]["last_5"]["goals"]["for"]["average"] or 1.1)
                    ga_h = float(pred["teams"]["home"]["last_5"]["goals"]["against"]["average"] or 1.2)
                    lam_h = max(0.3, (gf_h * 0.6 + ga_a * 0.4))
                    lam_a = max(0.3, (gf_a * 0.6 + ga_h * 0.4))
                except Exception:
                    pass

            probs = calcular_probabilidades(lam_h, lam_a)
            
            # Evaluar mercados
            mercados = []
            for m_nombre, prob in probs.items():
                cuota = cuotas.get(m_nombre)
                ev, stake = calcular_ev_y_kelly(prob, cuota, banca)
                mercados.append({
                    "partido": nombre, "mercado": m_nombre, "prob": prob,
                    "cuota": cuota, "ev": ev, "stake": stake
                })

            conservador = max(mercados, key=lambda x: x["prob"])
            valor = max(mercados, key=lambda x: x["ev"])
            riesgo_lista = [m for m in mercados if m["cuota"] and m["cuota"] >= 2.20]
            riesgo = max(riesgo_lista, key=lambda x: x["ev"]) if riesgo_lista else valor
            
            # Mejor opción (equilibrio prob + EV)
            recomendado = valor if valor["ev"] > 0.03 else conservador
            
            resumen_ia = f"xG Local: {lam_h:.2f}, xG Visita: {lam_a:.2f}. Recomendado: {recomendado['mercado']} (Prob: {recomendado['prob']*100:.1f}%, Cuota: {recomendado['cuota']}, EV: {recomendado['ev']*100:.1f}%)."
            texto_ia = analizar_con_ia(nombre, resumen_ia)
            
            resultados_globales.append({
                "nombre": nombre, "conservador": conservador, "valor": valor,
                "riesgo": riesgo, "recomendado": recomendado, "ia": texto_ia
            })

    # --- PICK DESTACADO Y COMBINADA RAZONABLE ---
    st.divider()
    col1, col2 = st.columns(2)
    
    with col1:
        destacado = max(resultados_globales, key=lambda x: x["recomendado"]["ev"] + x["recomendado"]["prob"] * 0.5)
        rec = destacado["recomendado"]
        st.success(f"### ⭐ Pick Destacado del Día\n**{destacado['nombre']}**\n\n"
                   f"**Jugada:** {rec['mercado']} | **Cuota:** {rec['cuota'] or 'N/D'}\n\n"
                   f"**Probabilidad:** {rec['prob']*100:.1f}% | **EV:** {rec['ev']*100:+.1f}%\n\n"
                   f"**Stake sugerido (1/4 Kelly):** S/ {rec['stake']:.2f}")

    with col2:
        # Combinada razonable: 2 o 3 picks más seguros con cuota disponible
        seguros = sorted(
            [r["conservador"] for r in resultados_globales if r["conservador"]["cuota"]],
            key=lambda x: x["prob"], reverse=True
        )[:3]
        if len(seguros) >= 2:
            cuota_comb = np.prod([s["cuota"] for s in seguros])
            prob_comb = np.prod([s["prob"] for s in seguros])
            _, stake_comb = calcular_ev_y_kelly(prob_comb, cuota_comb, banca, fraccion=0.15)
            stake_comb = max(round(banca * 0.02, 2), stake_comb)
            lista_txt = "\n".join([f"- {s['partido']} → **{s['mercado']}** (@{s['cuota']})" for s in seguros])
            st.info(f"### 🎟️ Combinada Razonable\n{lista_txt}\n\n"
                    f"**Cuota Total:** {cuota_comb:.2f} | **Prob. Conjunta:** {prob_comb*100:.1f}%\n\n"
                    f"**Stake sugerido:** S/ {stake_comb:.2f}")
        else:
            st.info("### 🎟️ Combinada Razonable\nSelecciona al menos 2 partidos con cuotas disponibles para armar un ticket.")

    # --- TARJETAS POR PARTIDO ---
    st.divider()
    st.subheader("📊 Análisis Detallado por Partido")
    for res in resultados_globales:
        with st.expander(f"⚽ {res['nombre']} — Recomendado: {res['recomendado']['mercado']}", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("🛡️ Conservador", res["conservador"]["mercado"], f"{res['conservador']['prob']*100:.1f}% (@{res['conservador']['cuota'] or 'N/D'})")
            c2.metric("💎 Valor (EV)", res["valor"]["mercado"], f"EV: {res['valor']['ev']*100:+.1f}% (@{res['valor']['cuota'] or 'N/D'})")
            c3.metric("🔥 Riesgo", res["riesgo"]["mercado"], f"{res['riesgo']['prob']*100:.1f}% (@{res['riesgo']['cuota'] or 'N/D'})")
            st.markdown(f"**🤖 Análisis IA:** {res['ia']}")
