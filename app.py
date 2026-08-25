import os
import sqlite3
from datetime import date

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image


# =====================================================
# KONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Schul-Fundbüro",
    page_icon="🔎",
    layout="wide"
)

DB_DATEI = "fundbuero.db"
UPLOAD_ORDNER = "uploads"

MODELL_DATEI = "kleidung_model.h5"
KLASSEN_DATEI = "klassen.txt"

# Diese Werte müssen mit deinem Training übereinstimmen
BILD_BREITE = 224
BILD_HOEHE = 224

os.makedirs(UPLOAD_ORDNER, exist_ok=True)


# =====================================================
# DATENBANK
# =====================================================

def verbindung_herstellen():
    return sqlite3.connect(DB_DATEI)


def datenbank_initialisieren():
    verbindung = verbindung_herstellen()
    cursor = verbindung.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS fundstuecke (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            titel TEXT NOT NULL,
            kategorie TEXT NOT NULL,
            farbe TEXT,
            beschreibung TEXT,
            fundort TEXT,
            funddatum TEXT NOT NULL,
            bildpfad TEXT,
            status TEXT NOT NULL DEFAULT 'Verfügbar'
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS verluste (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            titel TEXT NOT NULL,
            kategorie TEXT NOT NULL,
            farbe TEXT,
            beschreibung TEXT,
            vermuteter_ort TEXT,
            verlustdatum TEXT NOT NULL,
            kontakt TEXT,
            status TEXT NOT NULL DEFAULT 'Offen'
        )
    """)

    verbindung.commit()
    verbindung.close()


def fundstueck_speichern(
    titel,
    kategorie,
    farbe,
    beschreibung,
    fundort,
    funddatum,
    bildpfad
):
    verbindung = verbindung_herstellen()
    cursor = verbindung.cursor()

    cursor.execute("""
        INSERT INTO fundstuecke (
            titel,
            kategorie,
            farbe,
            beschreibung,
            fundort,
            funddatum,
            bildpfad
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        titel,
        kategorie,
        farbe,
        beschreibung,
        fundort,
        funddatum,
        bildpfad
    ))

    verbindung.commit()
    verbindung.close()


def verlust_speichern(
    titel,
    kategorie,
    farbe,
    beschreibung,
    vermuteter_ort,
    verlustdatum,
    kontakt
):
    verbindung = verbindung_herstellen()
    cursor = verbindung.cursor()

    cursor.execute("""
        INSERT INTO verluste (
            titel,
            kategorie,
            farbe,
            beschreibung,
            vermuteter_ort,
            verlustdatum,
            kontakt
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        titel,
        kategorie,
        farbe,
        beschreibung,
        vermuteter_ort,
        verlustdatum,
        kontakt
    ))

    verbindung.commit()
    verbindung.close()


def fundstuecke_laden():
    verbindung = verbindung_herstellen()

    daten = pd.read_sql_query("""
        SELECT *
        FROM fundstuecke
        ORDER BY id DESC
    """, verbindung)

    verbindung.close()
    return daten


def verluste_laden():
    verbindung = verbindung_herstellen()

    daten = pd.read_sql_query("""
        SELECT *
        FROM verluste
        ORDER BY id DESC
    """, verbindung)

    verbindung.close()
    return daten


def status_aendern(fundstueck_id, neuer_status):
    verbindung = verbindung_herstellen()
    cursor = verbindung.cursor()

    cursor.execute("""
        UPDATE fundstuecke
        SET status = ?
        WHERE id = ?
    """, (
        neuer_status,
        fundstueck_id
    ))

    verbindung.commit()
    verbindung.close()


datenbank_initialisieren()


# =====================================================
# KI-MODELL
# =====================================================

@st.cache_resource
def modell_laden():
    if not os.path.exists(MODELL_DATEI):
        return None

    try:
        return tf.keras.models.load_model(
            MODELL_DATEI,
            compile=False
        )
    except Exception as fehler:
        st.error(f"Fehler beim Laden des Modells: {fehler}")
        return None


@st.cache_data
def klassen_laden():
    if not os.path.exists(KLASSEN_DATEI):
        return []

    with open(KLASSEN_DATEI, "r", encoding="utf-8") as datei:
        return [
            zeile.strip()
            for zeile in datei.readlines()
            if zeile.strip()
        ]


def bild_vorbereiten(bild_datei):
    bild = Image.open(bild_datei).convert("RGB")

    bild = bild.resize(
        (BILD_BREITE, BILD_HOEHE)
    )

    bild_array = np.array(bild).astype("float32")

    # Diese Normalisierung muss zum Training passen
    bild_array = bild_array / 255.0

    # Batch-Dimension hinzufügen
    bild_array = np.expand_dims(
        bild_array,
        axis=0
    )

    return bild, bild_array


def kleidung_erkennen(bild_datei):
    modell = modell_laden()
    klassen = klassen_laden()

    if modell is None:
        return None, None, "Die Modelldatei wurde nicht gefunden."

    if not klassen:
        return None, None, "Die Datei klassen.txt wurde nicht gefunden."

    bild, bild_array = bild_vorbereiten(bild_datei)

    vorhersage = modell.predict(
        bild_array,
        verbose=0
    )

    # Mehrere Klassen, zum Beispiel T-Shirt, Hose, Jacke
    if vorhersage.shape[-1] > 1:
        wahrscheinlichkeiten = vorhersage[0]

        # Softmax anwenden, falls das Modell keine
        # Wahrscheinlichkeiten ausgibt
        if not np.isclose(
            np.sum(wahrscheinlichkeiten),
            1.0,
            atol=0.01
        ):
            wahrscheinlichkeiten = tf.nn.softmax(
                wahrscheinlichkeiten
            ).numpy()

        sortierte_indizes = np.argsort(
            wahrscheinlichkeiten
        )[::-1]

        beste_klasse = int(sortierte_indizes[0])

        if beste_klasse >= len(klassen):
            return (
                None,
                None,
                "Die Anzahl der Klassen passt nicht zum Modell."
            )

        ergebnisse = []

        for index in sortierte_indizes[:3]:
            index = int(index)

            if index < len(klassen):
                ergebnisse.append({
                    "Kleidungsstück": klassen[index],
                    "Wahrscheinlichkeit": float(
                        wahrscheinlichkeiten[index]
                    )
                })

        return (
            klassen[beste_klasse],
            float(wahrscheinlichkeiten[beste_klasse]),
            ergebnisse
        )

    # Binäres Modell mit nur einer Ausgabe
    wert = float(vorhersage[0][0])

    if len(klassen) != 2:
        return (
            None,
            None,
            "Ein binäres Modell benötigt genau zwei Klassen."
        )

    if wert >= 0.5:
        index = 1
        sicherheit = wert
    else:
        index = 0
        sicherheit = 1 - wert

    ergebnisse = [{
        "Kleidungsstück": klassen[index],
        "Wahrscheinlichkeit": sicherheit
    }]

    return (
        klassen[index],
        sicherheit,
        ergebnisse
    )


# =====================================================
# DESIGN
# =====================================================

st.markdown("""
<style>
.haupttitel {
    color: #173b67;
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 0;
}

.untertitel {
    color: #666666;
    font-size: 18px;
    margin-top: 0;
}

.fundkarte {
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dddddd;
    background-color: #f8fafc;
    margin-bottom: 15px;
}
</style>
""", unsafe_allow_html=True)

st.markdown(
    '<p class="haupttitel">🔎 Schul-Fundbüro</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="untertitel">'
    'Verlorene Dinge wiederfinden – gefundene Dinge zurückgeben'
    '</p>',
    unsafe_allow_html=True
)


# =====================================================
# NAVIGATION
# =====================================================

st.sidebar.title("Navigation")

seite = st.sidebar.radio(
    "Bereich auswählen",
    [
        "Fundstücke durchsuchen",
        "Fundstück abgeben",
        "Verlust melden",
        "Kleidungsstück erkennen",
        "Verwaltung"
    ]
)


KATEGORIEN = [
    "Kleidung",
    "Schlüssel",
    "Tasche",
    "Technik",
    "Schmuck",
    "Schulmaterial",
    "Sport",
    "Sonstiges"
]


# =====================================================
# FUNDSTÜCKE DURCHSUCHEN
# =====================================================

if seite == "Fundstücke durchsuchen":
    st.header("Gefundene Gegenstände")

    fundstuecke = fundstuecke_laden()

    if fundstuecke.empty:
        st.info("Momentan sind keine Fundstücke vorhanden.")
    else:
        spalte1, spalte2, spalte3 = st.columns(3)

        with spalte1:
            suche = st.text_input(
                "🔍 Suche",
                placeholder="z. B. Jacke oder Trinkflasche"
            )

        with spalte2:
            kategorien = ["Alle"] + sorted(
                fundstuecke["kategorie"].unique().tolist()
            )

            kategorie = st.selectbox(
                "Kategorie",
                kategorien
            )

        with spalte3:
            status = st.selectbox(
                "Status",
                ["Alle", "Verfügbar", "Abgeholt"]
            )

        gefiltert = fundstuecke.copy()

        if suche:
            suche = suche.lower()

            gefiltert = gefiltert[
                gefiltert.apply(
                    lambda zeile: suche in " ".join(
                        str(wert).lower()
                        for wert in zeile.values
                    ),
                    axis=1
                )
            ]

        if kategorie != "Alle":
            gefiltert = gefiltert[
                gefiltert["kategorie"] == kategorie
            ]

        if status != "Alle":
            gefiltert = gefiltert[
                gefiltert["status"] == status
            ]

        st.write(f"{len(gefiltert)} Fundstück(e) gefunden")

        spalten = st.columns(3)

        for nummer, (_, fundstueck) in enumerate(
            gefiltert.iterrows()
        ):
            with spalten[nummer % 3]:
                st.markdown(
                    '<div class="fundkarte">',
                    unsafe_allow_html=True
                )

                bildpfad = fundstueck["bildpfad"]

                if bildpfad and os.path.exists(bildpfad):
                    st.image(
                        bildpfad,
                        use_container_width=True
                    )
                else:
                    st.markdown(
                        "<div style='font-size:70px;"
                        "text-align:center;'>📦</div>",
                        unsafe_allow_html=True
                    )

                st.subheader(fundstueck["titel"])

                st.write(
                    f"**Kategorie:** {fundstueck['kategorie']}"
                )
                st.write(
                    f"**Fundort:** {fundstueck['fundort']}"
                )
                st.write(
                    f"**Gefunden am:** {fundstueck['funddatum']}"
                )

                if fundstueck["farbe"]:
                    st.write(
                        f"**Farbe:** {fundstueck['farbe']}"
                    )

                if fundstueck["beschreibung"]:
                    with st.expander("Beschreibung"):
                        st.write(fundstueck["beschreibung"])

                if fundstueck["status"] == "Verfügbar":
                    st.success("🟢 Verfügbar")
                else:
                    st.info("⚪ Abgeholt")

                st.markdown(
                    "</div>",
                    unsafe_allow_html=True
                )


# =====================================================
# FUNDSTÜCK ABGEBEN
# =====================================================

elif seite == "Fundstück abgeben":
    st.header("Fundstück abgeben")

    with st.form(
        "fundstueck_formular",
        clear_on_submit=True
    ):
        titel = st.text_input(
            "Was wurde gefunden?",
            placeholder="z. B. Schwarze Trinkflasche"
        )

        kategorie = st.selectbox(
            "Kategorie",
            KATEGORIEN
        )

        farbe = st.text_input("Farbe")

        fundort = st.text_input(
            "Fundort",
            placeholder="z. B. Sporthalle oder Raum 204"
        )

        funddatum = st.date_input(
            "Funddatum",
            value=date.today()
        )

        beschreibung = st.text_area(
            "Besondere Merkmale",
            placeholder="z. B. Aufkleber oder Initialen"
        )

        bild = st.file_uploader(
            "Foto hochladen",
            type=["jpg", "jpeg", "png"]
        )

        absenden = st.form_submit_button(
            "Fundstück speichern"
        )

        if absenden:
            if not titel or not fundort:
                st.error(
                    "Bitte Titel und Fundort ausfüllen."
                )
            else:
                bildpfad = ""

                if bild is not None:
                    sicherer_dateiname = (
                        bild.name.replace(" ", "_")
                    )

                    bildpfad = os.path.join(
                        UPLOAD_ORDNER,
                        sicherer_dateiname
                    )

                    with open(bildpfad, "wb") as datei:
                        datei.write(bild.getbuffer())

                fundstueck_speichern(
                    titel,
                    kategorie,
                    farbe,
                    beschreibung,
                    fundort,
                    str(funddatum),
                    bildpfad
                )

                st.success(
                    "Das Fundstück wurde gespeichert."
                )


# =====================================================
# VERLUST MELDEN
# =====================================================

elif seite == "Verlust melden":
    st.header("Verlorenen Gegenstand melden")

    with st.form(
        "verlust_formular",
        clear_on_submit=True
    ):
        titel = st.text_input(
            "Was wurde verloren?",
            placeholder="z. B. Blaue Sporttasche"
        )

        kategorie = st.selectbox(
            "Kategorie",
            KATEGORIEN
        )

        farbe = st.text_input("Farbe")

        vermuteter_ort = st.text_input(
            "Vermuteter Verlustort"
        )

        verlustdatum = st.date_input(
            "Verlustdatum",
            value=date.today()
        )

        beschreibung = st.text_area(
            "Besondere Merkmale"
        )

        kontakt = st.text_input(
            "Kontaktmöglichkeit",
            placeholder="z. B. Klasse 8b"
        )

        absenden = st.form_submit_button(
            "Verlust melden"
        )

        if absenden:
            if not titel:
                st.error(
                    "Bitte gib den verlorenen Gegenstand an."
                )
            else:
                verlust_speichern(
                    titel,
                    kategorie,
                    farbe,
                    beschreibung,
                    vermuteter_ort,
                    str(verlustdatum),
                    kontakt
                )

                st.success(
                    "Die Verlustmeldung wurde gespeichert."
                )


# =====================================================
# KI-KLEIDUNGSERKENNUNG
# =====================================================

elif seite == "Kleidungsstück erkennen":
    st.header("🤖 Kleidungsstück erkennen")

    st.write(
        "Lade ein Bild hoch. Das KI-Modell versucht, "
        "das Kleidungsstück zu erkennen."
    )

    if not os.path.exists(MODELL_DATEI):
        st.error(
            f"Die Datei `{MODELL_DATEI}` wurde nicht gefunden."
        )
        st.stop()

    if not os.path.exists(KLASSEN_DATEI):
        st.error(
            f"Die Datei `{KLASSEN_DATEI}` wurde nicht gefunden."
        )
        st.stop()

    bild_datei = st.file_uploader(
        "Bild hochladen",
        type=["jpg", "jpeg", "png"]
    )

    if bild_datei is not None:
        bild = Image.open(bild_datei).convert("RGB")

        st.image(
            bild,
            caption="Hochgeladenes Bild",
            use_container_width=True
        )

        if st.button("Kleidungsstück analysieren"):
            with st.spinner("Bild wird analysiert ..."):
                ergebnis, sicherheit, weitere_ergebnisse = (
                    kleidung_erkennen(bild_datei)
                )

            if ergebnis is None:
                st.error(str(weitere_ergebnisse))
            else:
                st.success(
                    f"Erkannt: {ergebnis}"
                )

                st.metric(
                    "Sicherheit",
                    f"{sicherheit * 100:.1f} %"
                )

                st.subheader("Weitere mögliche Ergebnisse")

                tabelle = pd.DataFrame(
                    weitere_ergebnisse
                )

                tabelle["Wahrscheinlichkeit"] = (
                    tabelle["Wahrscheinlichkeit"]
                    .map(lambda wert: f"{wert * 100:.1f} %")
                )

                st.table(tabelle)


# =====================================================
# VERWALTUNG
# =====================================================

elif seite == "Verwaltung":
    st.header("Verwaltung")

    st.warning(
        "Der Verwaltungsbereich ist in dieser Version noch "
        "nicht durch ein Passwort geschützt."
    )

    fundstuecke = fundstuecke_laden()
    verluste = verluste_laden()

    spalte1, spalte2, spalte3 = st.columns(3)

    with spalte1:
        st.metric(
            "Alle Fundstücke",
            len(fundstuecke)
        )

    with spalte2:
        anzahl_verfuegbar = len(
            fundstuecke[
                fundstuecke["status"] == "Verfügbar"
            ]
        )

        st.metric(
            "Verfügbar",
            anzahl_verfuegbar
        )

    with spalte3:
        st.metric(
            "Verlustmeldungen",
            len(verluste)
        )

    st.subheader("Fundstücke verwalten")

    if fundstuecke.empty:
        st.info("Keine Fundstücke vorhanden.")
    else:
        for _, fundstueck in fundstuecke.iterrows():
            with st.expander(
                f"{fundstueck['titel']} – "
                f"{fundstueck['status']}"
            ):
                st.write(
                    f"Fundort: {fundstueck['fundort']}"
                )

                st.write(
                    f"Funddatum: {fundstueck['funddatum']}"
                )

                neuer_status = st.selectbox(
                    "Status",
                    ["Verfügbar", "Abgeholt"],
                    index=(
                        0
                        if fundstueck["status"] == "Verfügbar"
                        else 1
                    ),
                    key=f"status_{fundstueck['id']}"
                )

                if st.button(
                    "Status speichern",
                    key=f"speichern_{fundstueck['id']}"
                ):
                    status_aendern(
                        fundstueck["id"],
                        neuer_status
                    )

                    st.success(
                        "Status wurde aktualisiert."
                    )

                    st.rerun()

    st.subheader("Verlustmeldungen")

    if verluste.empty:
        st.info("Keine Verlustmeldungen vorhanden.")
    else:
        st.dataframe(
            verluste,
            use_container_width=True,
            hide_index=True
        )
