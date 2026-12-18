"""
Tableau de bord du jumeau numérique forestier (zone d'étude, Orléans).

Lancement :  streamlit run app.py
Les fichiers de données doivent être dans le même dossier que ce script
(ou dans le dossier indiqué par la variable d'environnement DATA_DIR) :
  - biomasse_carbone_arbres.csv       (notebook biomasse et carbone)
  - arbres_zone_etude_28.csv          (positions : mesurées ou simulées)
  - table_journaliere_fusionnee.csv   (notebook de fusion météo / sol / NDVI)
  - capteurs_sol_nettoye.csv          (notebook des capteurs sol)
  - zone_etude_4326_simple.geojson    (contour de la zone, EPSG:4326)
Un fichier absent désactive seulement la partie correspondante.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

st.set_page_config(page_title="Jumeau numérique forestier", layout="wide")

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).parent))
IMAGERIE = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
RAPPORT_CO2 = 44 / 12


VERSION = tuple(int(x) for x in st.__version__.split(".")[:2])
RECENT = VERSION >= (1, 50)   # width="stretch" remplace use_container_width dans les versions récentes


def afficher(fig):
    """Affiche un graphique sur toute la largeur."""
    if RECENT:
        st.plotly_chart(fig, width="stretch")
    else:
        st.plotly_chart(fig, use_container_width=True)


def afficher_tableau(df):
    if RECENT:
        st.dataframe(df, width="stretch", hide_index=True)
    else:
        st.dataframe(df, use_container_width=True, hide_index=True)


# ------------------------------------------------------------------ données
@st.cache_data
def lire_csv(nom, **kwargs):
    chemin = DATA_DIR / nom
    if not chemin.exists():
        return None
    return pd.read_csv(chemin, **kwargs)


@st.cache_data
def charger_arbres():
    arbres = lire_csv("biomasse_carbone_arbres.csv", sep=";")
    if arbres is None:
        return None
    positions = lire_csv("arbres_zone_etude_28.csv", sep=";")
    if positions is not None and "position" in positions.columns:
        arbres = arbres.merge(positions[["id_arbre", "position"]], on="id_arbre", how="left")
    else:
        arbres["position"] = "inconnue"
    arbres["position"] = arbres["position"].fillna("inconnue")
    return arbres


@st.cache_data
def charger_table():
    return lire_csv("table_journaliere_fusionnee.csv", sep=";", parse_dates=["date"])


@st.cache_data
def charger_sol():
    sol = lire_csv("capteurs_sol_nettoye.csv", sep=";", parse_dates=["date_heure"])
    if sol is None or "date_heure" not in sol.columns:
        return None
    return sol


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
table = charger_table()
sol = charger_sol()
zone = charger_zone()

# ------------------------------------------------------------------ barre latérale
st.sidebar.title("Paramètres")
cf = st.sidebar.slider("Fraction de carbone de la biomasse sèche", 0.44, 0.53, 0.50, 0.005,
                       help="Conifères tempérés : environ 0,50. Valeur plus basse possible : 0,47.")
if table is not None:
    d_min, d_max = table["date"].min().date(), table["date"].max().date()
    debut_defaut = max(d_min, pd.Timestamp("2026-09-01").date())
    periode = st.sidebar.date_input("Période (NDVI et météo)", (debut_defaut, d_max),
                                    min_value=d_min, max_value=d_max)
    if isinstance(periode, tuple) and len(periode) == 2:
        p0, p1 = pd.Timestamp(periode[0]), pd.Timestamp(periode[1])
    else:
        p0, p1 = pd.Timestamp(d_min), pd.Timestamp(d_max)
st.sidebar.caption(f"Dossier des données : {DATA_DIR}")

# ------------------------------------------------------------------ calculs
if arbres is not None:
    arbres = arbres.copy()
    arbres["carbone_total_kg"] = arbres["biomasse_totale_kg"] * cf
    arbres["co2e_kg"] = arbres["carbone_total_kg"] * RAPPORT_CO2
    arbres["carbone_bas_kg"] = (arbres["agb_kg_hauteur_plafonnee"] + arbres["racines_kg"]) * cf
    n_simules = int((arbres["position"] != "mesuré (GPS)").sum())

# ------------------------------------------------------------------ en-tête
st.title("Jumeau numérique forestier : zone d'étude")
if arbres is not None and n_simules > 0:
    st.warning(
        f"Données de test : {n_simules} arbres sur {len(arbres)} ont une position simulée, et tous les DBH et "
        "toutes les hauteurs sont simulés. Les chiffres de biomasse et de carbone servent à vérifier la chaîne "
        "de traitement, pas à décrire la parcelle."
    )

onglets = st.tabs(["Vue d'ensemble", "Carte", "NDVI et météo", "Capteurs sol", "Arbres", "Qualité des données"])


# ------------------------------------------------------------------ vue d'ensemble
with onglets[0]:
    if arbres is None:
        st.info("Fichier biomasse_carbone_arbres.csv introuvable.")
    else:
        c = st.columns(5)
        c[0].metric("Arbres", len(arbres))
        c[1].metric("Biomasse totale", f"{arbres.biomasse_totale_kg.sum() / 1000:.1f} t")
        c[2].metric("Carbone total", f"{arbres.carbone_total_kg.sum() / 1000:.1f} t C",
                    f"scénario bas : {arbres.carbone_bas_kg.sum() / 1000:.1f} t C", delta_color="off")
        c[3].metric("CO2 équivalent", f"{arbres.co2e_kg.sum() / 1000:.0f} t CO2e")
        if table is not None and table["ndvi_moyen"].notna().any():
            dernier = table.dropna(subset=["ndvi_moyen"]).iloc[-1]
            c[4].metric("Dernier NDVI valide", f"{dernier.ndvi_moyen:.2f}", dernier["date"].strftime("%d/%m/%Y"),
                        delta_color="off")

        st.subheader("Biomasse par arbre (kg de matière sèche)")
        tri = arbres.sort_values("dbh")
        fig = go.Figure()
        fig.add_bar(x=tri.id_arbre, y=tri.tronc_kg, name="Tronc")
        fig.add_bar(x=tri.id_arbre, y=tri.branches_kg, name="Branches et aiguilles")
        fig.add_bar(x=tri.id_arbre, y=tri.racines_kg, name="Racines")
        fig.update_layout(barmode="stack", height=380, margin=dict(t=10),
                          xaxis_title="Arbres triés par DBH croissant", yaxis_title="kg")
        afficher(fig)
        st.caption("Équations de Ruiz-Peinado et al. (2011) pour Pinus nigra, calibrées pour des hauteurs de 5,2 à 22,6 m. "
                   "Le scénario bas plafonne la hauteur à 22,6 m pour le tronc.")


# ------------------------------------------------------------------ carte
with onglets[1]:
    if arbres is None:
        st.info("Fichier biomasse_carbone_arbres.csv introuvable.")
    else:
        choix = st.selectbox("Colorer les arbres selon", ["Position (mesurée ou simulée)", "Carbone total (kg C)",
                                                           "DBH (cm)", "Hauteur (m)"])
        colonne = {"Carbone total (kg C)": "carbone_total_kg", "DBH (cm)": "dbh", "Hauteur (m)": "h"}.get(choix)

        nouveau = hasattr(go, "Scattermap")
        Trace = go.Scattermap if nouveau else go.Scattermapbox
        cle = "map" if nouveau else "mapbox"

        fig = go.Figure()
        reels = arbres[arbres.position == "mesuré (GPS)"]
        if len(reels):
            fig.add_trace(Trace(lat=reels.y, lon=reels.x, mode="markers", hoverinfo="skip",
                                marker=dict(size=26, color="white", opacity=0.95),
                                name="Position mesurée (GPS)"))
        taille = np.interp(arbres.dbh, (arbres.dbh.min(), max(arbres.dbh.max(), arbres.dbh.min() + 1)), (10, 20))
        marqueur = dict(size=taille, opacity=0.95)
        if colonne is None:
            marqueur["color"] = np.where(arbres.position == "mesuré (GPS)", "#d62728", "#1f77b4")
        else:
            marqueur.update(color=arbres[colonne], colorscale="YlGn", showscale=True,
                            colorbar=dict(title=choix, len=0.6))
        texte = (arbres.id_arbre + "<br>DBH " + arbres.dbh.round(1).astype(str) + " cm"
                 + "<br>Hauteur " + arbres.h.round(1).astype(str) + " m"
                 + "<br>Carbone " + arbres.carbone_total_kg.round(0).astype(int).astype(str) + " kg C"
                 + "<br>" + arbres.position)
        fig.add_trace(Trace(lat=arbres.y, lon=arbres.x, mode="markers", marker=marqueur, text=texte,
                            hoverinfo="text", name="Arbres"))
        couches = [{"sourcetype": "raster", "source": [IMAGERIE], "below": "traces"}]
        if zone is not None:
            couches.append({"sourcetype": "geojson", "source": zone, "type": "line",
                            "color": "#ffd400", "line": {"width": 3}})
        fig.update_layout(**{cle: dict(style="white-bg", center=dict(lat=arbres.y.mean(), lon=arbres.x.mean()),
                                       zoom=18, layers=couches)},
                          margin=dict(l=0, r=0, t=0, b=0), height=640,
                          legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)"))
        afficher(fig)
        st.caption("Contour jaune : zone d'étude. Halo blanc : positions mesurées au GPS. Taille du point : DBH. "
                   "Imagerie : Esri World Imagery.")


# ------------------------------------------------------------------ NDVI et météo
with onglets[2]:
    if table is None:
        st.info("Fichier table_journaliere_fusionnee.csv introuvable.")
    else:
        t = table[(table["date"] >= p0) & (table["date"] <= p1)]
        afficher_t107 = st.checkbox("Ajouter la moyenne des sondes T107", value=False)
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, row_heights=[0.3, 0.4, 0.3],
                            subplot_titles=("NDVI moyen de la zone (dates sans nuage)", "Température de l'air (°C)",
                                            "Rayonnement moyen (W/m²)"))
        ndvi = t.dropna(subset=["ndvi_moyen"])
        fig.add_trace(go.Scatter(x=ndvi["date"], y=ndvi["ndvi_moyen"], mode="lines+markers", name="NDVI"), row=1, col=1)
        fig.add_trace(go.Scatter(x=t["date"], y=t["tair_max_C"], mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"), row=2, col=1)
        fig.add_trace(go.Scatter(x=t["date"], y=t["tair_min_C"], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor="rgba(214,39,40,0.15)", name="Min à max"), row=2, col=1)
        fig.add_trace(go.Scatter(x=t["date"], y=t["tair_moy_C"], mode="lines", name="Air, moyenne",
                                 line=dict(color="#d62728")), row=2, col=1)
        if afficher_t107 and "t107_moy" in t:
            fig.add_trace(go.Scatter(x=t["date"], y=t["t107_moy"], mode="lines", name="Sondes T107, moyenne"),
                          row=2, col=1)
        fig.add_trace(go.Scatter(x=t["date"], y=t["rayonnement_moy_W_m2"], mode="lines", name="Rayonnement",
                                 line=dict(color="#ff7f0e")), row=3, col=1)
        fig.update_layout(height=720, margin=dict(t=40), legend=dict(orientation="h", y=-0.08))
        fig.update_yaxes(range=[0, 1], row=1, col=1)
        afficher(fig)
        st.caption(f"{len(ndvi)} dates NDVI valides sur la période (tous les pixels de la zone sans nuage ni ombre). "
                   "Avec si peu de dates, la lecture reste visuelle : aucun test statistique fiable.")


# ------------------------------------------------------------------ capteurs sol
with onglets[3]:
    if sol is None:
        st.info("Fichier capteurs_sol_nettoye.csv introuvable, ou sans dates (renseigner DEBUT_MESURES dans le notebook).")
    else:
        horaire = (sol.set_index("date_heure")[["humidite_pct", "temperature_c"]]
                   .resample("1h").median())
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                            subplot_titles=("Température (°C)", "Humidité du sol (%)"))
        fig.add_trace(go.Scatter(x=horaire.index, y=horaire.temperature_c, mode="lines", name="Sol (capteur)",
                                 connectgaps=False), row=1, col=1)
        if table is not None:
            air = table[(table.date >= horaire.index.min().normalize()) & (table.date <= horaire.index.max())]
            fig.add_trace(go.Scatter(x=air["date"] + pd.Timedelta(hours=12), y=air["tair_moy_C"], mode="lines+markers",
                                     name="Air, moyenne journalière", line=dict(color="#d62728", dash="dot")),
                          row=1, col=1)
        fig.add_trace(go.Scatter(x=horaire.index, y=horaire.humidite_pct, mode="lines", name="Humidité",
                                 connectgaps=False, line=dict(color="#2ca02c")), row=2, col=1)
        fig.update_layout(height=620, margin=dict(t=40), legend=dict(orientation="h", y=-0.08))
        afficher(fig)

        if table is not None and "temp_moy" in table:
            complets = table.dropna(subset=["temp_moy"]).iloc[1:-1]
            if len(complets) > 5:
                corr = complets["temp_moy"].corr(complets["tair_moy_C"])
                st.metric("Corrélation température du sol / température de l'air (jours complets)", f"{corr:.2f}")
                if corr < 0:
                    st.warning("Le sol évolue en sens inverse de l'air sur cette période. Vérifier la profondeur "
                               "et l'exposition de la sonde, ainsi que l'échauffement pendant les allumages continus.")
        st.caption("Les dates sont reconstituées à partir du numéro de session (pas d'horloge dans l'Arduino) : "
                   "précision de l'ordre de quelques heures. Les trous correspondent à des sessions absentes du fichier.")


# ------------------------------------------------------------------ arbres
with onglets[4]:
    if arbres is None:
        st.info("Fichier biomasse_carbone_arbres.csv introuvable.")
    else:
        colonnes = ["id_arbre", "genre", "position", "x", "y", "dbh", "h", "tronc_kg", "branches_kg", "racines_kg",
                    "biomasse_totale_kg", "carbone_total_kg", "co2e_kg"]
        vue = arbres[colonnes].rename(columns={"dbh": "DBH (cm)", "h": "Hauteur (m)"}).round(2)
        afficher_tableau(vue)
        st.download_button("Télécharger le tableau (CSV)", vue.to_csv(sep=";", index=False).encode("utf-8"),
                           file_name="arbres_biomasse_carbone.csv", mime="text/csv")
        g = st.columns(2)
        f1 = go.Figure(go.Scatter(x=arbres.dbh, y=arbres.biomasse_totale_kg, mode="markers", text=arbres.id_arbre))
        f1.update_layout(height=350, xaxis_title="DBH (cm)", yaxis_title="Biomasse totale (kg)", margin=dict(t=10))
        with g[0]:
            afficher(f1)
        f2 = go.Figure(go.Histogram(x=arbres.dbh, nbinsx=10))
        f2.update_layout(height=350, xaxis_title="DBH (cm)", yaxis_title="Nombre d'arbres", margin=dict(t=10))
        with g[1]:
            afficher(f2)


# ------------------------------------------------------------------ qualité
with onglets[5]:
    st.subheader("Points de vigilance")
    lignes = []
    if arbres is not None:
        lignes.append(f"Arbres à position mesurée (GPS) : {len(arbres) - n_simules} sur {len(arbres)}.")
        lignes.append("DBH et hauteurs : valeurs simulées, à remplacer par des mesures de terrain.")
        if "hauteur_hors_domaine" in arbres:
            lignes.append(f"Hauteur hors du domaine de calibration des équations (5,2 à 22,6 m) : "
                          f"{int(arbres.hauteur_hors_domaine.sum())} arbres sur {len(arbres)}.")
        lignes.append("Espèce supposée : Pinus nigra, à confirmer.")
    if sol is not None:
        lignes.append(f"Capteurs sol : du {sol.date_heure.min():%d/%m/%Y %H:%M} au {sol.date_heure.max():%d/%m/%Y %H:%M} "
                      "(dates reconstituées, sans horloge dans l'Arduino).")
        if "ph_plafonne" in sol:
            lignes.append(f"pH : {sol.ph_plafonne.mean():.0%} des lignes sont bloquées à 9,0, donc le pH est écarté.")
        lignes.append("Conductivité (EC) : toujours égale à 0, donc inutilisable.")
        if "session_longue" in sol:
            lignes.append(f"{sol.session_longue.mean():.0%} des mesures viennent de sessions où l'appareil est resté "
                          "allumé en continu au lieu du cycle 1 minute / 10 minutes.")
    if table is not None:
        lignes.append(f"NDVI : {int(table.ndvi_moyen.notna().sum())} dates valides ; seules les dates avec tous les "
                      "pixels de la zone sans nuage sont gardées.")
        if sol is not None and "temp_moy" in table:
            communes = int((table.ndvi_moyen.notna() & table.temp_moy.notna()).sum())
            lignes.append(f"Dates où NDVI et capteurs sol coïncident : {communes}.")
    lignes.append(f"Fraction de carbone utilisée : {cf:.3f} (modifiable dans la barre latérale).")
    for ligne in lignes:
        st.markdown(f"- {ligne}")
