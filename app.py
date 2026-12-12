import json

import joblib
import numpy as np
import streamlit as st

import train
from src.model import FEATURES, METRICS_PATH, MODEL_PATH, MODEL_VERSION, assign

st.set_page_config(page_title="Wine Style Finder", page_icon="🍷", layout="centered")

st.markdown("""
<style>
.card{border-radius:14px;padding:1.5rem 1.8rem;margin:1.2rem 0 .6rem 0;color:#fff;
      background:linear-gradient(135deg,#7f1d3a,#c2415f)}
.card .big{font-size:2rem;font-weight:700;line-height:1.2}
.card .sub{opacity:.93}
.note{color:#667;font-size:.88rem}
</style>
""", unsafe_allow_html=True)

FIELDS = {
    "fixed acidity": ("Fixed acidity", "g/L. Tartaric acid and other non-evaporating acids.", 0.1),
    "volatile acidity": ("Volatile acidity", "g/L. Acetic acid; high levels give a vinegar taste.", 0.01),
    "citric acid": ("Citric acid", "g/L. Adds freshness.", 0.01),
    "residual sugar": ("Residual sugar", "g/L. Sugar left after fermentation.", 0.1),
    "chlorides": ("Chlorides", "g/L. Salt content.", 0.001),
    "free sulfur dioxide": ("Free sulfur dioxide", "mg/L. Protects against spoilage.", 1.0),
    "total sulfur dioxide": ("Total sulfur dioxide", "mg/L. Free plus bound.", 1.0),
    "density": ("Density", "g/cm³. Depends mostly on alcohol and sugar.", 0.0001),
    "pH": ("pH", "Acidity scale; lower is more acidic.", 0.01),
    "sulphates": ("Sulphates", "g/L. Potassium sulphate.", 0.01),
    "alcohol": ("Alcohol", "% by volume.", 0.1),
}
FORMAT = {"chlorides": "%.3f", "density": "%.4f", "free sulfur dioxide": "%.0f",
          "total sulfur dioxide": "%.0f"}


def is_current():
    """True only if the saved model and metrics were produced by this version of the code."""
    try:
        return (MODEL_PATH.exists()
                and json.loads(METRICS_PATH.read_text()).get("version") == MODEL_VERSION)
    except (OSError, ValueError):
        return False


@st.cache_resource
def get_model():
    if not is_current():
        with st.spinner("Getting things ready for the first time (about a minute)..."):
            train.main()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_info():
    return json.loads(METRICS_PATH.read_text())


model, info = get_model(), get_info()
stats, groups = info["feature_stats"], info["groups"]

st.title("🍷 Wine Style Finder")
st.write("Enter a wine's lab measurements and find out which style group it belongs to.")

values = {}
with st.form("form"):
    cols = st.columns(3)
    for i, f in enumerate(FEATURES):
        label, hint, step = FIELDS[f]
        values[f] = cols[i % 3].number_input(
            label, min_value=0.0, max_value=float(stats[f]["max"]) * 1.5,
            value=float(stats[f]["median"]), step=step, format=FORMAT.get(f, "%.2f"),
            help=f"{hint} Most wines are between {stats[f]['p01']:g} and {stats[f]['p99']:g}.")
    go = st.form_submit_button("Find style", type="primary")

if go:
    out = [FIELDS[f][0].lower() for f in FEATURES if not stats[f]["min"] <= values[f] <= stats[f]["max"]]
    if out:
        st.warning("These values are outside the range of the wines the model has seen ("
                   + ", ".join(out) + "), so the result is less reliable.")
    g, dist = assign(model, values)
    grp = groups[g]
    order = np.argsort(dist)
    typical = 100 - int(np.searchsorted(grp["distance_quantiles"], dist[g]))
    typical = max(0, min(100, typical))
    st.markdown(
        f'<div class="card"><div class="sub">This wine belongs to</div>'
        f'<div class="big">{grp["name"]}</div>'
        f'<div class="sub">{grp["size"]:,} of {info["rows"]:,} wines ({grp["share"] * 100:.0f}%) '
        f'are in this group</div></div>', unsafe_allow_html=True)

    st.write(f"More typical of the group than {typical}% of its wines." if typical > 0
             else "Unusual for this group: it sits at the edge of the wines in it.")
    runner = int(order[1])
    if dist[order[0]] / dist[runner] > 0.85:
        st.write(f"Close call: it also resembles **{groups[runner]['name']}**.")

    if grp["traits"]:
        st.markdown("**What sets this group apart**")
        for t in grp["traits"]:
            st.write(f"- {'Higher' if t['direction'] == 'high' else 'Lower'} "
                     f"{FIELDS[t['feature']][0].lower()} than most wines")
    c1, c2 = st.columns(2)
    c1.metric("Red / white wines in the group",
              f"{(1 - grp['white_share']) * 100:.0f}% / {grp['white_share'] * 100:.0f}%")
    c2.metric("Average tasting score of the group", f"{grp['mean_quality']:.1f} / 10")
    st.markdown('<p class="note">Groups are found automatically from the chemistry of 5,320 '
                'Portuguese Vinho Verde wines; they describe similarity, not quality.</p>',
                unsafe_allow_html=True)
