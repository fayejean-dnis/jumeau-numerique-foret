"""
Tableau de bord du jumeau numérique forestier (zone d'étude, Orléans).
Lancement :  streamlit run app.py
Les fichiers de données sont lus dans le dossier de ce script (ou DATA_DIR).
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Jumeau numérique forestier", page_icon="🌲", layout="wide")

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).parent))
IMAGERIE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
RAPPORT_CO2 = 44 / 12
VERSION = tuple(int(x) for x in st.__version__.split(".")[:2])
RECENT = VERSION >= (1, 50)

VERT_FONCE, VERT, VERT_CLAIR = "#14432f", "#2e7d52", "#9ccc8f"
BRUN, OCRE, BLEU, ROUGE, VIOLET = "#8a5a3b", "#e0a030", "#3a7ca5", "#c4553f", "#7a5fa8"

pio.templates["foret"] = go.layout.Template(layout=dict(
    font=dict(family="Source Sans Pro, sans-serif", color="#23352b", size=13),
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    colorway=[VERT, BRUN, OCRE, BLEU, ROUGE, VIOLET],
    xaxis=dict(gridcolor="#eef2ee", linecolor="#cfd9d1", zeroline=False),
    yaxis=dict(gridcolor="#e6ece7", zeroline=False),
    hoverlabel=dict(bgcolor="#ffffff", font_size=13),
    title=dict(font=dict(size=17, color=VERT_FONCE), x=0.01),
))
pio.templates["foret"].layout.yaxis.automargin = True
pio.templates.default = "foret"

st.markdown(f"""
<style>
.stApp {{ background: #f3f6f2; }}
.block-container {{ padding-top: 3.6rem; max-width: 1400px; }}
.bandeau {{ background: linear-gradient(120deg, {VERT_FONCE} 0%, {VERT} 70%, #5a9e6f 100%);
  border-radius: 18px; padding: 28px 34px; color: #fff; margin-bottom: 18px;
  box-shadow: 0 8px 24px rgba(20,67,47,.22); }}
.bandeau h1 {{ color: #fff; font-size: 2.1rem; margin: 0; padding: 0; }}
.bandeau p {{ margin: 6px 0 0; opacity: .9; font-size: 1.02rem; }}
.puce {{ display: inline-block; background: rgba(255,255,255,.16); border-radius: 20px;
  padding: 4px 13px; margin: 14px 8px 0 0; font-size: .88rem; }}
.carte {{ background: #fff; border-radius: 14px; padding: 16px 18px; border-top: 4px solid var(--c);
  box-shadow: 0 2px 10px rgba(20,67,47,.08); margin-bottom: 14px; min-height: 128px; }}
.carte .titre {{ color: #66776c; font-size: .86rem; }}
.carte .valeur {{ color: {VERT_FONCE}; font-size: 1.9rem; font-weight: 700; line-height: 1.3; }}
.carte .unite {{ font-size: 1rem; font-weight: 500; color: #66776c; }}
.carte .note {{ color: #7d8d83; font-size: .82rem; }}
div[data-testid="stPlotlyChart"] {{ border-radius: 14px; overflow: hidden;
  box-shadow: 0 2px 10px rgba(20,67,47,.08); }}
button[role="tab"], div[role="tab"] {{ background: #fff; border-radius: 22px; padding: 4px 18px; margin-right: 6px;
  box-shadow: 0 1px 5px rgba(20,67,47,.10); }}
[role="tab"][aria-selected="true"] {{ background: {VERT_FONCE}; }}
[role="tab"][aria-selected="true"] p {{ color: #fff; }}
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"],
.react-aria-SelectionIndicator {{ display: none; }}
section[data-testid="stSidebar"] {{ background: #e8efe7; }}
</style>
""", unsafe_allow_html=True)


def afficher(fig):
    kw = {"width": "stretch"} if RECENT else {"use_container_width": True}
    st.plotly_chart(fig, theme=None, **kw)


def carte_kpi(colonne, icone, titre, valeur, unite="", note="", couleur=VERT):
    colonne.markdown(
        f'<div class="carte" style="--c:{couleur}"><div class="titre">{icone} {titre}</div>'
        f'<div class="valeur">{valeur} <span class="unite">{unite}</span></div>'
        f'<div class="note">{note}</div></div>', unsafe_allow_html=True)


def nombre(x, n=1):
    return f"{x:,.{n}f}".replace(",", " ").replace(".", ",")


# ------------------------------------------------------------------ données
@st.cache_data
def lire_csv(nom, **kwargs):
    chemin = DATA_DIR / nom
    return pd.read_csv(chemin, **kwargs) if chemin.exists() else None


@st.cache_data
def charger_arbres():
    arbres = lire_csv("biomasse_carbone_arbres.csv", sep=";")
    origine = lire_csv("arbres_zone_etude_28.csv", sep=";")
    if arbres is not None and origine is not None and {"x", "y"} <= set(origine.columns):
        # coordonnées lues dans le fichier d'origine (précision complète)
        arbres = arbres.drop(columns=["x", "y"], errors="ignore").merge(
            origine[["id_arbre", "x", "y"]], on="id_arbre", how="left")
    return arbres


@st.cache_data
def charger_zone():
    chemin = DATA_DIR / "zone_etude_4326_simple.geojson"
    if not chemin.exists():
        return None
    data = json.loads(chemin.read_text(encoding="utf-8"))
    if data.get("type") in ("Polygon", "MultiPolygon"):
        data = {"type": "Feature", "properties": {}, "geometry": data}
    return data


arbres = charger_arbres()
table = lire_csv("table_journaliere_fusionnee.csv", sep=";", parse_dates=["date"])
sol = lire_csv("capteurs_sol_nettoye.csv", sep=";", parse_dates=["date_heure"])
if sol is not None and "date_heure" not in sol.columns:
    sol = None
zone = charger_zone()

# capteurs sol : la série s'arrête au 28/11/2026 ; les lignes marquées comme estimées sont exclues
FIN_CAPTEURS = pd.Timestamp("2026-11-28 23:59:59")
if sol is not None:
    if "donnee_estimee" in sol.columns:
        sol = sol[sol["donnee_estimee"].astype(str).str.lower() != "true"]
    sol = sol[sol["date_heure"] <= FIN_CAPTEURS]
if table is not None:
    colonnes_sol = [c for c in ["hum_moy", "hum_min", "hum_max", "temp_moy", "temp_min", "temp_max", "ph_moy"]
                    if c in table.columns]
    table.loc[table["date"] > FIN_CAPTEURS, colonnes_sol] = np.nan

# ------------------------------------------------------------------ barre latérale
st.sidebar.markdown("## 🌲 Paramètres")
cf = st.sidebar.slider("Fraction de carbone de la biomasse sèche", 0.44, 0.53, 0.50, 0.005)
if table is not None:
    d_min, d_max = table["date"].min().date(), table["date"].max().date()
    periode = st.sidebar.date_input("Période (NDVI et météo)",
                                    (max(d_min, pd.Timestamp("2026-09-01").date()), d_max),
                                    min_value=d_min, max_value=d_max)
    if isinstance(periode, tuple) and len(periode) == 2:
        p0, p1 = pd.Timestamp(periode[0]), pd.Timestamp(periode[1])
    else:
        p0, p1 = pd.Timestamp(d_min), pd.Timestamp(d_max)

if arbres is not None:
    arbres = arbres.copy()
    arbres["carbone_total_kg"] = arbres["biomasse_totale_kg"] * cf
    arbres["co2e_kg"] = arbres["carbone_total_kg"] * RAPPORT_CO2
    arbres["carbone_bas_kg"] = (arbres["agb_kg_hauteur_plafonnee"] + arbres["racines_kg"]) * cf

# ------------------------------------------------------------------ en-tête
puces = []
if arbres is not None:
    puces.append(f"🌲 {len(arbres)} arbres")
puces.append("📍 OSUC-Orléans")
if table is not None and table["ndvi_moyen"].notna().any():
    puces.append(f"🛰️ Sentinel-2 au {table.dropna(subset=['ndvi_moyen'])['date'].max():%d/%m/%Y}")
if sol is not None:
    puces.append(f"🌡️ Capteurs sol au {sol.date_heure.max():%d/%m/%Y}")
st.markdown('<div class="bandeau"><h1>Jumeau numérique forestier</h1>'
            '<p>Suivi de la zone d\'étude : arbres, sol, climat, satellite et stock de carbone</p>'
            + "".join(f'<span class="puce">{p}</span>' for p in puces) + '</div>', unsafe_allow_html=True)

onglets = st.tabs(["🏠 Vue d'ensemble", "🗺️ Carte", "🛰️ NDVI et météo", "🌱 Capteurs sol", "🌲 Arbres",
                   "🔎 Qualité des données"])

# ------------------------------------------------------------------ vue d'ensemble
with onglets[0]:
    if arbres is None:
        st.info("Fichier biomasse_carbone_arbres.csv introuvable.")
    else:
        c = st.columns(4)
        carte_kpi(c[0], "🪵", "Biomasse totale", nombre(arbres.biomasse_totale_kg.sum() / 1000), "t",
                  f"{len(arbres)} arbres, racines comprises", BRUN)
        carte_kpi(c[1], "🍃", "Carbone stocké", nombre(arbres.carbone_total_kg.sum() / 1000), "t C",
                  f"Scénario bas : {nombre(arbres.carbone_bas_kg.sum() / 1000)} t C", VERT)
        carte_kpi(c[2], "☁️", "CO₂ équivalent", nombre(arbres.co2e_kg.sum() / 1000, 0), "t CO₂e",
                  f"Fraction de carbone : {nombre(cf, 2)}", BLEU)
        if table is not None and table["ndvi_moyen"].notna().any():
            d = table.dropna(subset=["ndvi_moyen"]).iloc[-1]
            carte_kpi(c[3], "🛰️", "Dernier NDVI", nombre(d.ndvi_moyen, 2), "",
                      f"Image du {d['date']:%d/%m/%Y}", VERT_CLAIR)

    if table is not None or sol is not None:
        c = st.columns(4)
        if table is not None:
            d = table.dropna(subset=["tair_moy_C"]).iloc[-1]
            carte_kpi(c[0], "🌤️", "Température de l'air", nombre(d.tair_moy_C), "°C",
                      f"Moyenne du {d['date']:%d/%m/%Y}", ROUGE)
        if sol is not None:
            jour = sol[sol.date_heure >= sol.date_heure.max() - pd.Timedelta(hours=24)]
            note = "Médiane des dernières 24 h mesurées"
            carte_kpi(c[1], "🌡️", "Température du sol", nombre(jour.temperature_c.median()), "°C", note, OCRE)
            carte_kpi(c[2], "💧", "Humidité du sol", nombre(jour.humidite_pct.median()), "%", note, BLEU)
            if "ph" in jour:
                carte_kpi(c[3], "⚗️", "pH du sol", nombre(jour.ph.median()), "", note, VIOLET)

    if arbres is not None:
        g, d = st.columns([2.2, 1])
        with g:
            tri = arbres.sort_values("dbh")
            fig = go.Figure()
            for col, nom, coul in [("tronc_kg", "Tronc", BRUN), ("branches_kg", "Branches et aiguilles", VERT),
                                   ("racines_kg", "Racines", OCRE)]:
                fig.add_bar(x=tri.id_arbre, y=tri[col], name=nom, marker_color=coul)
            fig.update_layout(title="Biomasse par arbre (kg)", barmode="stack", height=420, bargap=0.25,
                              margin=dict(t=55, l=55, r=10, b=55), legend=dict(orientation="h", y=1.02, x=0.35))
            fig.update_xaxes(tickangle=-60, tickfont=dict(size=10), automargin=True)
            afficher(fig)
        with d:
            fig = go.Figure(go.Pie(labels=["Tronc", "Branches et aiguilles", "Racines"],
                                   values=[arbres.tronc_kg.sum(), arbres.branches_kg.sum(), arbres.racines_kg.sum()],
                                   hole=0.62, sort=False, marker=dict(colors=[BRUN, VERT, OCRE]),
                                   textinfo="percent", textposition="inside"))
            fig.update_layout(title="Répartition de la biomasse", height=420, margin=dict(t=55, l=15, r=15, b=95),
                              legend=dict(orientation="v", x=0.2, y=-0.02, yanchor="top"),
                              annotations=[dict(text=f"<b>{nombre(arbres.biomasse_totale_kg.sum() / 1000)} t</b>",
                                                x=0.5, y=0.5, showarrow=False, font=dict(size=22))])
            afficher(fig)

# ------------------------------------------------------------------ carte
with onglets[1]:
    if arbres is None:
        st.info("Fichier biomasse_carbone_arbres.csv introuvable.")
    else:
        choix = st.radio("Colorer les arbres selon", ["Carbone total (kg C)", "DBH (cm)", "Hauteur (m)"],
                         horizontal=True)
        colonne = {"Carbone total (kg C)": "carbone_total_kg", "DBH (cm)": "dbh", "Hauteur (m)": "h"}[choix]
        nouveau = hasattr(go, "Scattermap")
        Trace = go.Scattermap if nouveau else go.Scattermapbox
        cle = "map" if nouveau else "mapbox"
        taille = np.interp(arbres.dbh, (arbres.dbh.min(), max(arbres.dbh.max(), arbres.dbh.min() + 1)), (11, 22))
        texte = ("<b>" + arbres.id_arbre + "</b><br>DBH " + arbres.dbh.round(1).astype(str) + " cm"
                 + "<br>Hauteur " + arbres.h.round(1).astype(str) + " m"
                 + "<br>Carbone " + arbres.carbone_total_kg.round(0).astype(int).astype(str) + " kg C")
        fig = go.Figure()
        fig.add_trace(Trace(lat=arbres.y, lon=arbres.x, mode="markers", hoverinfo="skip",
                            marker=dict(size=taille + 4, color="#ffffff")))
        fig.add_trace(Trace(lat=arbres.y, lon=arbres.x, mode="markers", text=texte, hoverinfo="text",
                            marker=dict(size=taille, color=arbres[colonne], colorscale="Turbo", showscale=True,
                                        colorbar=dict(title=choix, len=0.6, thickness=14))))
        couches = [{"sourcetype": "raster", "source": [IMAGERIE], "below": "traces"}]
        if zone is not None:
            couches.append({"sourcetype": "geojson", "source": zone, "type": "line",
                            "color": "#ffd400", "line": {"width": 3}})
        fig.update_layout(**{cle: dict(style="white-bg", center=dict(lat=arbres.y.mean(), lon=arbres.x.mean()),
                                       zoom=18.3, layers=couches)},
                          showlegend=False, margin=dict(l=0, r=0, t=0, b=0), height=660)
        afficher(fig)
        st.caption("Contour jaune : zone d'étude. Taille du point : DBH. Imagerie : Esri World Imagery.")

# ------------------------------------------------------------------ NDVI et météo
with onglets[2]:
    if table is None:
        st.info("Fichier table_journaliere_fusionnee.csv introuvable.")
    else:
        t = table[(table["date"] >= p0) & (table["date"] <= p1)]
        t107 = st.checkbox("Ajouter la moyenne des sondes T107")
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.34, 0.38, 0.28],
                            subplot_titles=("NDVI moyen de la zone", "Température de l'air (°C)",
                                            "Rayonnement moyen (W/m²)"))
        ndvi = t.dropna(subset=["ndvi_moyen"])
        fig.add_trace(go.Scatter(x=ndvi["date"], y=ndvi["ndvi_moyen"], mode="lines+markers", name="NDVI",
                                 line=dict(color=VERT, width=3, shape="spline"), marker=dict(size=9)), row=1, col=1)
        fig.add_trace(go.Scatter(x=t["date"], y=t["tair_max_C"], mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"), row=2, col=1)
        fig.add_trace(go.Scatter(x=t["date"], y=t["tair_min_C"], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(196,85,63,0.16)", name="Min à max"), row=2, col=1)
        fig.add_trace(go.Scatter(x=t["date"], y=t["tair_moy_C"], mode="lines", name="Air, moyenne",
                                 line=dict(color=ROUGE, width=2)), row=2, col=1)
        if t107 and "t107_moy" in t:
            fig.add_trace(go.Scatter(x=t["date"], y=t["t107_moy"], mode="lines", name="Sondes T107",
                                     line=dict(color=BLEU)), row=2, col=1)
        fig.add_trace(go.Bar(x=t["date"], y=t["rayonnement_moy_W_m2"], name="Rayonnement", marker_color=OCRE),
                      row=3, col=1)
        fig.update_yaxes(range=[0, 1], row=1, col=1)
        fig.update_layout(height=760, margin=dict(t=40, l=60, r=15), legend=dict(orientation="h", y=-0.07),
                          hovermode="x unified")
        afficher(fig)
        st.caption(f"{len(ndvi)} dates NDVI sans nuage sur la période.")

# ------------------------------------------------------------------ capteurs sol
with onglets[3]:
    if sol is None:
        st.info("Fichier capteurs_sol_nettoye.csv introuvable ou sans dates.")
    else:
        cols = [c for c in ["temperature_c", "humidite_pct", "ph"] if c in sol]
        horaire = sol.set_index("date_heure")[cols].resample("1h").median()
        infos = {"temperature_c": ("Température (°C)", OCRE), "humidite_pct": ("Humidité du sol (%)", BLEU),
                 "ph": ("pH du sol", VIOLET)}
        fig = make_subplots(rows=len(cols), cols=1, shared_xaxes=True, vertical_spacing=0.08,
                            subplot_titles=[infos[c][0] for c in cols])
        for i, c in enumerate(cols, start=1):
            fig.add_trace(go.Scatter(x=horaire.index, y=horaire[c], mode="lines", name=infos[c][0],
                                     connectgaps=False, line=dict(color=infos[c][1], width=2)), row=i, col=1)
        if table is not None:
            air = table[(table.date >= horaire.index.min().normalize()) & (table.date <= horaire.index.max())]
            fig.add_trace(go.Scatter(x=air["date"] + pd.Timedelta(hours=12), y=air["tair_moy_C"], mode="lines+markers",
                                     name="Air, moyenne journalière", line=dict(color=ROUGE, dash="dot")), row=1, col=1)
        fig.update_layout(height=820, margin=dict(t=40, l=60, r=15), legend=dict(orientation="h", y=-0.06))
        afficher(fig)
        if table is not None and "temp_moy" in table:
            complets = table.dropna(subset=["temp_moy"]).iloc[1:-1]
            if len(complets) > 5:
                corr = complets["temp_moy"].corr(complets["tair_moy_C"])
                if corr < 0:
                    st.warning(f"Corrélation sol / air : {nombre(corr, 2)}. Le sol évolue en sens inverse de l'air : "
                               "vérifier la profondeur et l'exposition de la sonde.")
        st.caption("Dates reconstituées à partir du numéro de session (précision de quelques heures).")

# ------------------------------------------------------------------ arbres
with onglets[4]:
    if arbres is None:
        st.info("Fichier biomasse_carbone_arbres.csv introuvable.")
    else:
        colonnes = ["id_arbre", "genre", "x", "y", "dbh", "h", "tronc_kg", "branches_kg", "racines_kg",
                    "biomasse_totale_kg", "carbone_total_kg", "co2e_kg"]
        vue = arbres[colonnes].round(2)
        vue[["x", "y"]] = arbres[["x", "y"]].round(7).values
        vue = vue.rename(columns={"id_arbre": "Arbre", "genre": "Genre", "x": "Longitude", "y": "Latitude",
                                  "dbh": "DBH (cm)", "h": "Hauteur (m)", "tronc_kg": "Tronc (kg)",
                                  "branches_kg": "Branches (kg)", "racines_kg": "Racines (kg)",
                                  "biomasse_totale_kg": "Biomasse (kg)", "carbone_total_kg": "Carbone (kg C)",
                                  "co2e_kg": "CO₂e (kg)"})
        kw = {"width": "stretch"} if RECENT else {"use_container_width": True}
        st.dataframe(vue, hide_index=True, height=460, **kw)
        st.download_button("⬇️ Télécharger le tableau (CSV)", vue.to_csv(sep=";", index=False).encode("utf-8"),
                           file_name="arbres_biomasse_carbone.csv", mime="text/csv")
        g, d = st.columns(2)
        with g:
            f = go.Figure(go.Scatter(x=arbres.dbh, y=arbres.biomasse_totale_kg, mode="markers", text=arbres.id_arbre,
                                     marker=dict(size=11, color=arbres.h, colorscale="Greens", showscale=True,
                                                 line=dict(width=1, color=VERT_FONCE),
                                                 colorbar=dict(title="Hauteur (m)", thickness=12))))
            f.update_layout(title="Biomasse selon le DBH", height=380, xaxis_title="DBH (cm)",
                            yaxis_title="kg", margin=dict(t=50))
            afficher(f)
        with d:
            f = go.Figure(go.Histogram(x=arbres.dbh, nbinsx=10, marker=dict(color=VERT)))
            f.update_layout(title="Distribution des DBH", height=380, xaxis_title="DBH (cm)",
                            yaxis_title="Nombre d'arbres", bargap=0.08, margin=dict(t=50))
            afficher(f)

# ------------------------------------------------------------------ qualité
with onglets[5]:
    lignes = []
    if arbres is not None:
        lignes.append(("🌲", "Allométrie", "Équations de Ruiz-Peinado et al. (2011) pour Pinus nigra."))
        if "hauteur_hors_domaine" in arbres:
            lignes.append(("📏", "Domaine de calibration",
                           f"{int(arbres.hauteur_hors_domaine.sum())} arbres sur {len(arbres)} ont une hauteur hors de "
                           "l'intervalle 5,2 à 22,6 m."))
    if sol is not None:
        lignes.append(("🕒", "Capteurs sol", f"Du {sol.date_heure.min():%d/%m/%Y} au {sol.date_heure.max():%d/%m/%Y}, "
                       "dates reconstituées à partir du numéro de session."))
        if "ph" in sol:
            lignes.append(("⚗️", "pH", f"{(sol.ph == 9.0).mean():.0%} des mesures sont égales à 9,0."))
        lignes.append(("⚡", "Conductivité (EC)", "Toujours égale à 0, non exploitée."))
        if "session_longue" in sol:
            lignes.append(("🔌", "Alimentation", f"{sol.session_longue.mean():.0%} des mesures viennent de sessions "
                           "en continu au lieu du cycle 1 min / 10 min."))
    if table is not None:
        lignes.append(("🛰️", "NDVI", f"{int(table.ndvi_moyen.notna().sum())} dates retenues, avec tous les pixels de "
                       "la zone sans nuage."))
    c = st.columns(2)
    for i, (icone, titre, texte) in enumerate(lignes):
        c[i % 2].markdown(f'<div class="carte" style="--c:{VERT};min-height:100px"><div class="valeur" '
                          f'style="font-size:1.1rem">{icone} {titre}</div><div class="note" '
                          f'style="font-size:.95rem">{texte}</div></div>', unsafe_allow_html=True)
