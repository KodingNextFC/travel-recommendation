"""
Travel Recommendation System — Streamlit App
Content-based filtering over destination features (category, companions,
best months, trip duration) using cosine similarity / nearest neighbors.
"""

import pickle

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Travel Recommender", page_icon="🧭", layout="wide")


# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(path="model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


model = load_model()

NN_MODEL = model["nn_model"]
FEATURE_MATRIX = model["feature_matrix"]
DESTINATIONS = model["destinations_df"]
CATEGORIES = model["categories"]
COMPANIONS_OPTIONS = model["companions_options"]
MONTHS = model["months"]
DURATION_MEAN = model["duration_mean"]
DURATION_STD = model["duration_std"]
DURATION_MIN = int(model["duration_min"])
DURATION_MAX = int(model["duration_max"])


# ---------------------------------------------------------------------------
# Feature encoding — MUST mirror train_model.py exactly, or the query vector
# won't live in the same space as the destination vectors it's compared to.
# ---------------------------------------------------------------------------
def build_feature_vector(category, companions, months, duration_days):
    cat_vec = [1.0 if c == category else 0.0 for c in CATEGORIES]
    comp_vec = [1.0 if c == companions else 0.0 for c in COMPANIONS_OPTIONS]
    month_set = set(months)
    month_vec = [1.0 if m in month_set else 0.0 for m in MONTHS]
    dur_scaled = (duration_days - DURATION_MEAN) / DURATION_STD if DURATION_STD else 0.0
    return np.array(cat_vec + comp_vec + month_vec + [dur_scaled], dtype=np.float32)


def recommend_from_vector(query_vector, top_n=10, exclude_ids=None):
    exclude_ids = exclude_ids or set()
    # Ask for extra neighbors up front in case some get filtered out by exclude_ids
    k = min(top_n + len(exclude_ids) + 5, len(DESTINATIONS))
    distances, indices = NN_MODEL.kneighbors([query_vector], n_neighbors=k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        row = DESTINATIONS.iloc[idx]
        if row["id"] in exclude_ids:
            continue
        similarity = 1 - dist  # cosine distance -> cosine similarity
        results.append((row, similarity))
        if len(results) >= top_n:
            break
    return results


def render_results(results):
    if not results:
        st.warning("No recommendations found — try loosening your filters.")
        return
    for row, similarity in results:
        with st.container(border=True):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"### {row['destination']}")
                st.markdown(
                    f"**{row['category'].title()}** · {row['climate']} · "
                    f"{row['crowd_level']} · best for **{row['companions']}**"
                )
                st.caption(f"Activities: {row['activities']}")
                st.caption(f"Best months: {row['best_months']}")
                st.caption(f"Typical trip length: {row['travel_duration_days']} days")
            with col2:
                st.metric("Match", f"{similarity * 100:.0f}%")


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("🧭 Travel Recommendation System")
st.caption(
    "Content-based recommendations powered by cosine similarity over "
    "destination category, companions, seasonality, and trip length."
)

tab1, tab2 = st.tabs(["✨ Tell us your preferences", "🕘 Use your travel history"])

# --- Tab 1: preference-based ---
with tab1:
    st.subheader("What kind of trip are you looking for?")

    c1, c2 = st.columns(2)
    with c1:
        pref_category = st.selectbox(
            "Trip type", options=CATEGORIES, format_func=lambda x: x.title()
        )
        pref_companions = st.selectbox(
            "Who are you traveling with?", options=COMPANIONS_OPTIONS,
            format_func=lambda x: x.title()
        )
    with c2:
        pref_months = st.multiselect(
            "When can you travel? (pick any that apply)", options=MONTHS,
            default=["June", "July"],
        )
        pref_duration = st.slider(
            "Preferred trip length (days)", min_value=DURATION_MIN,
            max_value=DURATION_MAX, value=int((DURATION_MIN + DURATION_MAX) / 2),
        )

    top_n_pref = st.slider("Number of recommendations", 3, 20, 8, key="topn_pref")

    if st.button("Get Recommendations", type="primary", key="btn_pref"):
        if not pref_months:
            st.error("Pick at least one month you're able to travel.")
        else:
            query_vec = build_feature_vector(
                pref_category, pref_companions, pref_months, pref_duration
            )
            results = recommend_from_vector(query_vec, top_n=top_n_pref)
            st.subheader(f"Top {len(results)} destinations for you")
            render_results(results)

# --- Tab 2: history-based ---
with tab2:
    st.subheader("Where have you already traveled?")
    st.caption(
        "Pick a few destinations you've enjoyed before — we'll build a taste "
        "profile from them and recommend similar (but new) places."
    )

    dest_options = DESTINATIONS["destination"].tolist()
    past_trips = st.multiselect("Your past destinations", options=dest_options)

    top_n_hist = st.slider("Number of recommendations", 3, 20, 8, key="topn_hist")

    if st.button("Get Recommendations", type="primary", key="btn_hist"):
        if not past_trips:
            st.error("Select at least one destination you've already visited.")
        else:
            visited_rows = DESTINATIONS[DESTINATIONS["destination"].isin(past_trips)]
            visited_indices = visited_rows.index.tolist()
            visited_ids = set(visited_rows["id"].tolist())

            # Average feature vector across everything the user has visited
            profile_vector = FEATURE_MATRIX[visited_indices].mean(axis=0)

            results = recommend_from_vector(
                profile_vector, top_n=top_n_hist, exclude_ids=visited_ids
            )
            st.subheader(f"Because you've traveled to {', '.join(past_trips[:3])}"
                         f"{'...' if len(past_trips) > 3 else ''}")
            render_results(results)

st.divider()
st.caption(
    "Built with a content-based filtering approach: each destination is described by "
    "its category, ideal companions, best travel months, and typical trip length. "
    "Recommendations are the destinations whose profile is most similar (cosine "
    "similarity) to your stated preferences or your travel history's average profile."
)
