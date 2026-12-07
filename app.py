import streamlit as st
import requests
import numpy as np
import pandas as pd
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
    cuotas = {}
    if r.status_code == 200 and r.json().get("response"):
        bookmakers = r.json()["response"][0].get("bookmakers", [])
        for bk in bookmakers:
            for bet in bk.get("bets", []):
                bname = bet["name"]
                vals = bet.get("values", [])
                if bname == "Match Winner":
                    for v in vals:
                        if v["value"] == "Home": cuotas.setdefault("Gana Local (1)", float(v["odd"]))
                        elif v["value"] == "Draw": cuotas.setdefault("Empate (X)", float(v["odd"]))
                        elif v["value"] == "Away": cuotas.setdefault("Gana Visita (2)", float(v["odd"]))
                elif bname == "Double Chance":
                    for v in vals:
                        if v["value"] == "Home/Draw": cuotas.setdefault("Local o Empate (1X)", float(v["odd"]))
                        elif v["value"] == "Draw/Away": cuotas.setdefault("Visita o Empate (X2)", float(v["odd"]))
                        elif v["value"] == "Home/Away": cuotas.setdefault("Local o Visita (12)", float(v["odd"]))
                elif bname == "Draw No Bet":
                    for v in vals:
                        if v["value"] == "Home": cuotas.setdefault("Local Sin Empate (DNB 1)", float(v["odd"]))
                        elif v["value"] == "Away": cuotas.setdefault("Visita Sin Empate (DNB 2)", float(v["odd"]))
                elif bname == "Goals Over/Under":
                    for v in vals:
                        mapa = {
                            "Over 0.5": "Más de 0.5 goles", "Over 1.5": "Más de 1.5 goles",
                            "Under 1.5": "Menos de 1.5 goles", "Over 2.5": "Más de 2.5 goles",
                            "Under 2.5": "Menos de 2.5 goles", "Over 3.5": "Más de 3.5 goles",
                            "Under 3.5": "Menos de 3.5 goles", "Under 4.5": "Menos de 4.5 goles"
                        }
                        if v["value"] in mapa:
                            cuotas.setdefault(mapa[v["value"]], float(v["odd"]))
                elif bname == "Both Teams Score":
                    for v in vals:
                        if v["value"] == "Yes": cuotas.setdefault("Ambos Anotan (Sí)", float(v["odd"]))
                        elif v["value"] == "No": cuotas.setdefault("Ambos Anotan (No)", float(v["odd"]))
                elif bname == "Goals Over/Under First Half":
                    for v in vals:
                        if v["value"] == "Over 0.5": cuotas.setdefault("1er Tiempo: Más de 0.5 goles", float(v["odd"]))
                        elif v["value"] == "Under 1.5": cuotas.setdefault("1er Tiempo: Menos de 1.5 goles", float(v["odd"]))
                elif bname == "Home Team Goals":
                    for v in vals:
                        if v["value"] == "Over 0.5": cuotas.setdefault("Local: Más de 0.5 goles", float(v["odd"]))
                        elif v["value"] == "Over 1.5": cuotas.setdefault("Local: Más de 1.5 goles", float(v["odd"]))
                elif bname == "Away Team Goals":
                    for v in vals:
                        if v["value"] == "Over 0.5": cuotas.setdefault("Visita: Más de 0.5 goles", float(v["odd"]))
                        elif v["value"] == "Over 1.5": cuotas.setdefault("Visita: Más de 1.5 goles", float(v["odd"]))
                elif bname == "Asian Handicap":
                    for v in vals:
                        if v["value"] == "Home -1.5": cuotas.setdefault("Hándicap: Local -1.5", float(v["odd"]))
                        elif v["value"] == "Home +1.5": cuotas.setdefault("Hándicap: Local +1.5", float(v["odd"]))
                        elif v["value"] == "Away -1.5": cuotas.setdefault("Hándicap: Visita -1.5", float(v["odd"]))
                        elif v["value"] == "Away +1.5": cuotas.setdefault("Hándicap: Visita +1.5", float(v["odd"]))
    return cuotas

# --- MOTOR MATEMÁTICO (POISSON + DIXON-COLES + 26 MERCADOS) ---
def dixon_coles_tau(x, y, lam, mu, rho=-0.10):
    if x == 0 and y == 0: return 1 - (lam * mu * rho)
    if x == 0 and y == 1: return 1 + (lam * rho)
    if x == 1 and y == 0: return 1 + (mu * rho)
    if x == 1 and y == 1: return 1 - rho
    return 1.0

def calcular_probabilidades(lam_home, lam_away):
    max_g = 9
    m = np.zeros((max_g, max_g))
    for i in range(max_g):
        for j in range(max_g):
            m[i, j] = poisson.pmf(i, lam_home) * poisson.pmf(j, lam_away) * dixon_coles_tau(i, j, lam_home, lam_away)
    m /= m.sum()

    p_home = float(np.sum(np.tril(m, -1)))
    p_draw = float(np.sum(np.diag(m)))
    p_away = float(np.sum(np.triu(m, 1)))
    p_sin_emp = max(p_home + p_away, 1e-6)

    # 1er tiempo (aprox 44% de los goles ocurren en el 1T)
    lam_1t = (lam_home + lam_away) * 0.44
    p_1t_over05 = float(1.0 - poisson.pmf(0, lam_1t))
    p_1t_under15 = float(poisson.cdf(1, lam_1t))

    probs = {
        "Gana Local (1)": p_home,
        "Empate (X)": p_draw,
        "Gana Visita (2)": p_away,
        "Local o Empate (1X)": p_home + p_draw,
        "Visita o Empate (X2)": p_away + p_draw,
        "Local o Visita (12)": p_home + p_away,
        "Local Sin Empate (DNB 1)": p_home / p_sin_emp,
        "Visita Sin Empate (DNB 2)": p_away / p_sin_emp,
        "Más de 0.5 goles": float(1.0 - m[0, 0]),
        "Más de 1.5 goles": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i + j > 1.5)),
        "Menos de 1.5 goles": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i + j < 1.5)),
        "Más de 2.5 goles": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i + j > 2.5)),
        "Menos de 2.5 goles": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i + j < 2.5)),
        "Más de 3.5 goles": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i + j > 3.5)),
        "Menos de 3.5 goles": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i + j < 3.5)),
        "Menos de 4.5 goles": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i + j < 4.5)),
        "Ambos Anotan (Sí)": float(sum(m[i, j] for i in range(1, max_g) for j in range(1, max_g))),
        "Ambos Anotan (No)": float(1.0 - sum(m[i, j] for i in range(1, max_g) for j in range(1, max_g))),
        "Local: Más de 0.5 goles": float(1.0 - np.sum(m[0, :])),
        "Local: Más de 1.5 goles": float(np.sum(m[2:, :])),
        "Visita: Más de 0.5 goles": float(1.0 - np.sum(m[:, 0])),
        "Visita: Más de 1.5 goles": float(np.sum(m[:, 2:])),
        "Hándicap: Local -1.5": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i - j >= 2)),
        "Hándicap: Local +1.5": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if j - i <= 1)),
        "Hándicap: Visita -1.5": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if j - i >= 2)),
        "Hándicap: Visita +1.5": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i - j <= 1)),
        "1er Tiempo: Más de 0.5 goles": p_1t_over05,
        "1er Tiempo: Menos de 1.5 goles": p_1t_under15,
        "Combo: 1X y Más de 1.5": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i >= j and i + j >= 2)),
        "Combo: 1X y Menos de 3.5": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if i >= j and i + j <= 3)),
        "Combo: X2 y Más de 1.5": float(sum(m[i, j] for i in range(max_g) for j in range(max_g) if j >= i and i + j >= 2)),
        "Combo: Ambos Anotan y +2.5": float(sum(m[i, j] for i in range(1, max_g) for j in range(1, max_g) if i + j >= 3)),
    }
    return probs

def calcular_ev_y_kelly(prob, cuota, banca, fraccion=0.25):
    if not cuota or cuota <= 1.01:
        return None, 0.0
    ev = (prob * cuota) - 1.0
    # Filtro de seguridad: descartar cuotas corruptas o invertidas de la API (EV > 35%)
    if ev > 0.35:
        return None, 0.0
    b = cuota - 1.0
    kelly = ((b * prob) - (1.0 - prob)) / b
    stake_pct = max(0.0, min(kelly * fraccion, 0.08))
    return ev, round(banca * stake_pct, 2)

# --- ANÁLISIS CON GEMINI ---
def analizar_con_ia(partido_nombre, datos_resumen):
    modelos = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"]
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": GEMINI_API_KEY
    }
    prompt = f"""Eres un analista deportivo cuantitativo experto en apuestas de fútbol.
Analiza este partido en máximo 3 líneas directas, claras y en español:
Partido: {partido_nombre}
Mejores mercados detectados por el modelo: {datos_resumen}
Indica cuál es el mercado más inteligente para jugar, por qué tiene sustento y cuál es el principal riesgo."""
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    ultimo_error = ""

    for modelo in modelos:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent"
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=15)
            if r.status_code == 200:
                return r.json()["candidates"][0]["content"]["parts"][0]["text"]
            ultimo_error = f"{modelo} ({r.status_code})"
        except Exception as e:
            ultimo_error = str(e)

    return f"IA saturada temporalmente ({ultimo_error}). Intenta analizar de nuevo en unos segundos."
# --- INTERFAZ DE USUARIO ---
st.title("⚽ Mi Pronosticador Cuantitativo + IA")
st.caption("32 Mercados • Poisson + Dixon-Coles • Valor Esperado (EV) • Criterio de Kelly (1/4)")

with st.sidebar:
    st.header("⚙️ Configuración")
    banca = st.number_input("Tu Banca actual (S/)", min_value=10.0, value=100.0, step=10.0)
    fecha_sel = st.date_input("Fecha de partidos", value=date.today())
    st.info("💡 Plan gratuito de API-Football: 100 consultas/día. Selecciona solo los partidos que te interesen analizar.")

partidos = obtener_partidos(fecha_sel.strftime("%Y-%m-%d"))

if not partidos:
    st.warning("No se encontraron partidos para esta fecha o se alcanzó el límite diario de la API.")
    st.stop()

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

        with st.spinner(f"Analizando {nombre} en 32 mercados..."):
            pred = obtener_prediccion_y_stats(fid)
            cuotas = obtener_cuotas(fid)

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

            mercados = []
            for m_nombre, prob in probs.items():
                cuota = cuotas.get(m_nombre)
                ev, stake = calcular_ev_y_kelly(prob, cuota, banca)
                mercados.append({
                    "partido": nombre, "mercado": m_nombre, "prob": prob,
                    "cuota": cuota, "ev": ev, "stake": stake
                })

            con_cuota = [m for m in mercados if m["cuota"]]
            base = con_cuota if con_cuota else mercados

            # Conservador: alta probabilidad con cuota jugable (>= 1.22)
            cand_cons = [m for m in base if (m["cuota"] or 0) >= 1.22] or base
            conservador = max(cand_cons, key=lambda x: x["prob"])

            # Valor: mejor EV positivo
            con_ev = [m for m in base if m["ev"] is not None]
            valor = max(con_ev, key=lambda x: x["ev"]) if con_ev else conservador

            # Riesgo: cuota >= 2.15 con mejor EV
            cand_riesgo = [m for m in con_ev if (m["cuota"] or 0) >= 2.15]
            riesgo = max(cand_riesgo, key=lambda x: x["ev"]) if cand_riesgo else valor

            # Mejor opción recomendada
            recomendado = valor if (valor["ev"] is not None and valor["ev"] > 0.04 and valor["prob"] >= 0.42) else conservador

            # Top 8 mercados para tabla y para darle contexto a la IA
            top_mercados = sorted(
                mercados,
                key=lambda x: (x["ev"] if x["ev"] is not None else -0.5) + x["prob"] * 0.6,
                reverse=True
            )[:8]

            resumen_ia = f"xG Local {lam_h:.2f} vs Visita {lam_a:.2f}. Top opciones: " + ", ".join(
                [f"{m['mercado']} (Prob {m['prob']*100:.0f}%, Cuota {m['cuota'] or 'N/D'})" for m in top_mercados[:4]]
            )
            texto_ia = analizar_con_ia(nombre, resumen_ia)

            resultados_globales.append({
                "nombre": nombre, "conservador": conservador, "valor": valor,
                "riesgo": riesgo, "recomendado": recomendado, "ia": texto_ia,
                "top_mercados": top_mercados
            })

    # --- PICK DESTACADO Y COMBINADA RAZONABLE ---
    st.divider()
    col1, col2 = st.columns(2)

    with col1:
        destacado = max(
            resultados_globales,
            key=lambda x: (x["recomendado"]["ev"] or 0) + x["recomendado"]["prob"] * 0.5
        )
        rec = destacado["recomendado"]
        ev_txt = f"{rec['ev']*100:+.1f}%" if rec["ev"] is not None else "N/D"
        st.success(f"### ⭐ Pick Destacado del Día\n**{destacado['nombre']}**\n\n"
                   f"**Jugada:** {rec['mercado']} | **Cuota:** {rec['cuota'] or 'N/D'}\n\n"
                   f"**Probabilidad:** {rec['prob']*100:.1f}% | **EV:** {ev_txt}\n\n"
                   f"**Stake sugerido (1/4 Kelly):** S/ {rec['stake']:.2f}")

    with col2:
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
            ev_v = f"EV: {res['valor']['ev']*100:+.1f}%" if res["valor"]["ev"] is not None else "Sin cuota"
            c2.metric("💎 Valor (EV)", res["valor"]["mercado"], f"{ev_v} (@{res['valor']['cuota'] or 'N/D'})")
            c3.metric("🔥 Riesgo", res["riesgo"]["mercado"], f"{res['riesgo']['prob']*100:.1f}% (@{res['riesgo']['cuota'] or 'N/D'})")
            st.markdown(f"**🤖 Análisis IA:** {res['ia']}")

            df_top = pd.DataFrame([
                {
                    "Mercado": m["mercado"],
                    "Probabilidad": f"{m['prob']*100:.1f}%",
                    "Cuota": m["cuota"] if m["cuota"] else "N/D",
                    "Valor (EV)": f"{m['ev']*100:+.1f}%" if m["ev"] is not None else "—",
                    "Stake (S/)": f"S/ {m['stake']:.2f}" if m["stake"] > 0 else "—"
                }
                for m in res["top_mercados"]
            ])
            st.dataframe(df_top, use_container_width=True, hide_index=True)
