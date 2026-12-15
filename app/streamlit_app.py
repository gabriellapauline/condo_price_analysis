"""Streamlit UI: explore the market, then test a specific unit."""

from __future__ import annotations

import math
import os
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from condo import demo, geo, market, transactions, ura
from condo.analysis import Listing, analyse
from condo.finance import Outcome, Purchase, Residency, profit_for_sale_prices, projected_price
from condo.listing import parse_listing
from condo.recommend import Label, recommend
from condo.transactions import SEGMENTS, Source

st.set_page_config(page_title="Condo price analysis", layout="wide")

SERIES = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3
SEQUENTIAL = "Blues"
GOOD, BAD = "#008a17", "#ec4647"
SEGMENT_COLORS = dict(zip(SEGMENTS, SERIES)) | {"Unknown": "#8a8a8a"}
CONDO_TYPES = ("Condominium", "Apartment", "Executive Condominium")  # default property-type filter


def money(x: float) -> str:
    return f"-${-x:,.0f}" if x < 0 else f"${x:,.0f}"


def style(fig: go.Figure, height: int = 360, hovermode: str = "closest") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=70, b=10),
        hovermode=hovermode,
        legend=dict(orientation="h", y=1.0, yanchor="bottom", x=1, xanchor="right", title_text=""),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)")
    return fig


@st.cache_data
def load_store(mtime: float) -> pd.DataFrame:
    return transactions.load()


def store_mtime() -> float:
    path = transactions.store_path()
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(ttl=24 * 3600, show_spinner="Searching the map…")
def geocode(query: str) -> list[geo.Place]:
    """Cached so Streamlit reruns do not hit the geocoder (Nominatim allows ~1 request/second)."""
    return geo.geocode(query)


# ---------------------------------------------------------------- data tab


def flash(kind: str, message: str) -> None:
    """Queue a message to show on the next run. st.rerun() would otherwise discard it."""
    st.session_state["flash"] = (kind, message)


def show_flash() -> None:
    kind, message = st.session_state.pop("flash", (None, None))
    if kind:
        getattr(st, kind)(message)


def data_tab(df: pd.DataFrame) -> None:
    show_flash()
    st.subheader("Load transactions")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**URA API** (real, last 5 years)")
        st.caption("Free key from eservice.ura.gov.sg/maps/api/reg.html")
        key = os.environ.get("URA_ACCESS_KEY")
        if key:
            st.caption("Key configured from environment")  # used server-side, never sent to the browser
        else:
            key = st.text_input("URA access key", type="password")
        if st.button("Fetch from URA", disabled=not key):
            try:
                with st.spinner("Fetching from URA (4 batches)…"):
                    fetched = ura.fetch_all(key)
                    transactions.save(fetched, Source.URA)
                flash("success", f"Loaded {len(fetched):,} transactions from URA.")
            except Exception as exc:  # surface any network/API failure to the user
                flash("error", f"URA fetch failed: {exc}")
            st.rerun()
    with c2:
        st.markdown("**URA CSV export**")
        st.caption("Download from URA's private residential transactions search, then upload here.")
        upload = st.file_uploader("CSV file", type="csv")
        if upload is not None and st.button("Import CSV"):
            try:
                imported = transactions.import_once(upload.getvalue(), ura.read_csv)
                if imported is None:
                    flash("info", f"{upload.name} was already imported, so nothing changed.")
                else:
                    flash("success", f"Imported {imported:,} rows from {upload.name}.")
            except Exception as exc:  # unreadable or unexpected file
                flash("error", f"Could not import {upload.name}: {exc}")
            st.rerun()
    with c3:
        st.markdown("**Demo data** (synthetic)")
        st.caption("Invented projects with simulated prices, for trying the app.")
        if st.button("Load demo data"):
            transactions.save(demo.generate(), Source.DEMO)
            flash("success", "Demo data loaded.")
            st.rerun()
        if (df.source == Source.DEMO).any() and st.button("Remove demo data"):
            transactions.remove_source(Source.DEMO)
            flash("success", "Demo data removed.")
            st.rerun()

    if len(df):
        st.divider()
        counts = df.groupby("source").agg(rows=("price", "size"), first=("contract_date", "min"), last=("contract_date", "max"))
        st.dataframe(counts, width="stretch")


# ---------------------------------------------------------------- market tab


def market_tab(df: pd.DataFrame) -> None:
    df = df.assign(market_segment=df.market_segment.fillna("Unknown"))  # keep rows with no segment filterable
    f1, f2, f3, f4 = st.columns(4)
    types = sorted(df.property_type.dropna().unique())
    chosen_types = f1.multiselect("Property type", types, default=[t for t in types if t in CONDO_TYPES] or types)
    segments = f2.multiselect("Market segment", list(SEGMENT_COLORS), default=list(SEGMENT_COLORS))
    sales = sorted(df.type_of_sale.dropna().unique())
    chosen_sales = f3.multiselect("Type of sale", sales, default=sales)
    lo, hi = df.contract_date.min().date(), df.contract_date.max().date()
    if lo < hi:
        period = f4.slider("Contract date", lo, hi, (lo, hi), format="MMM YYYY")
    else:  # a slider needs min < max; all sales fall in one month
        period = (lo, hi)
        f4.caption(f"All sales are in {lo:%b %Y}.")

    view = df[
        df.property_type.isin(chosen_types)
        & df.market_segment.isin(segments)
        & df.type_of_sale.isin(chosen_sales)
        & df.contract_date.between(pd.Timestamp(period[0]), pd.Timestamp(period[1]))
    ]
    if view.empty:
        st.info("No transactions match these filters.")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Transactions", f"{len(view):,}")
    m2.metric("Median psf", money(view.psf.median()))
    m3.metric("Median price", money(view.price.median()))
    m4.metric("Projects", f"{view.project.nunique():,}")

    q = view.assign(quarter=view.contract_date.dt.to_period("Q").dt.start_time)
    trend = q.groupby(["quarter", "market_segment"]).psf.median().reset_index()
    fig = px.line(trend, x="quarter", y="psf", color="market_segment", color_discrete_map=SEGMENT_COLORS,
                  category_orders={"market_segment": list(SEGMENT_COLORS)},
                  labels={"psf": "Median $ psf", "quarter": "", "market_segment": "Segment"},
                  title="Median price per square foot by quarter")
    fig.update_traces(line_width=2, hovertemplate="%{y:$,.0f}")
    c1, c2 = st.columns(2)
    c1.plotly_chart(style(fig, hovermode="x unified"), width="stretch")

    volume = q.groupby("quarter").size().reset_index(name="sales")
    fig = px.bar(volume, x="quarter", y="sales", title="Transactions per quarter", labels={"quarter": "", "sales": "Sales"})
    fig.update_traces(marker_color=SERIES[0], hovertemplate="%{y:,} sales")
    c2.plotly_chart(style(fig), width="stretch")

    by_district = view.groupby("district").psf.median().sort_values().reset_index()
    by_district["district"] = "D" + by_district.district.astype(str)
    fig = px.bar(by_district, x="psf", y="district", orientation="h", title="Median psf by postal district",
                 labels={"psf": "Median $ psf", "district": "District"})
    fig.update_traces(marker_color=SERIES[0], hovertemplate="%{y}: %{x:$,.0f} psf")
    fig.update_yaxes(type="category")
    c1, c2 = st.columns(2)
    c1.plotly_chart(style(fig, height=max(360, 18 * len(by_district))), width="stretch")

    summary = transactions.projects_with_location(view)
    projects = summary.dropna(subset=["lat", "lon"])
    if len(projects):
        fig = px.scatter_map(projects, lat="lat", lon="lon", color="median_psf", size="transactions",
                             color_continuous_scale=SEQUENTIAL, hover_name="project", zoom=10.3,
                             hover_data={"median_psf": ":$,.0f", "transactions": True, "lat": False, "lon": False},
                             center=dict(lat=projects.lat.mean(), lon=projects.lon.mean()),
                             labels={"median_psf": "Median psf"},
                             title="Projects (colour = median psf, size = sales)", map_style="carto-positron")
        c2.plotly_chart(style(fig, height=max(360, 18 * len(by_district))), width="stretch")

    st.markdown("**Projects**")
    table = summary.drop(columns=["lat", "lon"]).sort_values("transactions", ascending=False)
    st.dataframe(table, width="stretch", hide_index=True,
                 column_config={"median_psf": st.column_config.NumberColumn("Median psf", format="$%.0f"),
                                "last_sale": st.column_config.DateColumn("Last sale", format="MMM YYYY")})


# ---------------------------------------------------------------- analyse tab


def fill_from_listing(projects: list[str]) -> None:
    """Button callback: runs before the widgets render, so it can set their values."""
    details = parse_listing(st.session_state.get("listing_text", ""), projects)
    st.session_state["listing_details"] = details
    if details.project:
        st.session_state["project"] = details.project
    if details.price:
        st.session_state["price"] = max(100_000, int(details.price))
        st.session_state["downpayment"] = int(round(details.price * 0.25, -3))
    if details.area_sqft:
        st.session_state["area"] = max(200, int(details.area_sqft))
    if details.monthly_rent:
        st.session_state["rent"] = int(details.monthly_rent)


def listing_section(projects: list[str]) -> None:
    with st.expander("Paste a listing (PropertyGuru, 99.co, …)", expanded="listing_details" not in st.session_state):
        st.caption("On the listing page press Cmd+A (Ctrl+A), Cmd+C, then paste here. Include the page URL if you like.")
        st.text_area("Listing page text", key="listing_text", height=140, label_visibility="collapsed")
        st.button("Fill in from listing", on_click=fill_from_listing, args=(projects,), type="primary")
    details = st.session_state.get("listing_details")
    if details is None:
        return
    facts = [
        f"{details.bedrooms} bed" if details.bedrooms else None,
        f"{details.bathrooms} bath" if details.bathrooms else None,
        details.tenure,
        f"built {details.built_year}" if details.built_year else None,
        f"District {details.district}" if details.district else None,
        f"tenanted at {money(details.monthly_rent)}/mo" if details.monthly_rent else None,
    ]
    filled = ", ".join(f for f in facts if f)
    st.success(f"Filled in from the listing{': ' + filled if filled else ''}. Check the values below.")
    labels = {"price": "asking price", "area_sqft": "size", "project": "a project with sales data"}
    if details.missing:
        st.warning("Couldn't find " + ", ".join(labels[m] for m in details.missing) + ". Enter it below.")


def analyse_tab(df: pd.DataFrame) -> None:
    projects = sorted(df.project.dropna().unique())
    listing_section(projects)
    a, b, c = st.columns(3)
    with a:
        st.markdown("**The unit**")
        # Defaults go through session state, not value=, because a pasted listing also sets these keys.
        for key, default in (("project", None), ("price", 1_500_000), ("area", 1_000), ("rent", 0)):
            st.session_state.setdefault(key, default)
        project = st.selectbox("Project", projects, placeholder="Search projects with sales data", key="project")
        price = st.number_input("Asking price ($)", min_value=100_000, step=10_000, key="price")
        area_sqft = st.number_input("Size (sqft)", min_value=200, step=10, key="area")
        rent = st.number_input("Expected monthly rent ($, 0 if you live in it)", min_value=0, step=100, key="rent")
        maintenance = st.number_input("Monthly maintenance fee ($)", min_value=0, value=350, step=10, key="maintenance")
        property_tax = st.number_input("Annual property tax ($)", min_value=0, value=2_000, step=100, key="property_tax")
    with b:
        st.markdown("**Financing**")
        # Stable key and no dynamic bounds: a changing max_value or default would reset the widget.
        # An oversized downpayment is rejected by Purchase and shown as an error below.
        st.session_state.setdefault("downpayment", 375_000)
        downpayment = st.number_input("Downpayment ($)", min_value=0, step=10_000, key="downpayment")
        rate = st.number_input("Mortgage interest rate (%/yr)", min_value=0.0, max_value=15.0, value=2.8, step=0.05, key="rate")
        tenure = st.slider("Loan tenure (years)", 5, 35, 30, key="tenure")
        residency = st.selectbox("Buyer", list(Residency), format_func=lambda r: r.value)
        nth = st.selectbox(
            "This will be your…", [1, 2, 3], format_func=lambda n: ["1st property", "2nd property", "3rd+ property"][n - 1],
            help="Sets ABSD and the loan cap. We assume it is also your count of outstanding housing loans, "
                 "including this one. If you own more properties than you have loans on, the loan cap here is too strict.",
        )
        borrower_age = st.number_input("Borrower age", min_value=21, max_value=75, value=35, step=1,
                                       help="Age + loan tenure above 65 lowers the maximum loan-to-value.")
    with c:
        st.markdown("**Holding plan**")
        holding = st.slider("Holding period (years)", 1.0, 20.0, 5.0, step=0.5, key="holding",
                            help="Seller's Stamp Duty applies if you sell within 4 years (16/12/8/4%).")
        selling_cost = st.number_input("Selling costs (% of sale price)", min_value=0.0, max_value=5.0, value=2.0, step=0.1, key="selling_cost")
        growth = market.growth_estimate(df, project)
        if growth:
            st.caption(f"History ({growth.level}, {growth.quarters} quarters): {growth.mean:.1%}/yr average, {growth.std:.1%} volatility.")
        # Blank means "use the historical estimate". Leaving it blank also means a project change
        # cannot clobber a number the user typed, and out-of-range history cannot crash the widget.
        growth_input = st.number_input(
            "Expected price growth (%/yr)", min_value=-20.0, max_value=30.0, value=None, step=0.1, key="growth",
            placeholder=f"{growth.mean * 100:.1f} (history)" if growth else f"{market.DEFAULT_GROWTH * 100:.1f} (default)",
            help="Leave blank to use the historical average for the selected project.",
        )

    try:
        p = Purchase(
            price=price, downpayment=downpayment, annual_interest_rate=rate / 100, holding_years=holding,
            loan_tenure_years=tenure, residency=residency, nth_property=nth, borrower_age=int(borrower_age),
            monthly_rent=rent, monthly_maintenance=maintenance, annual_property_tax=property_tax,
            selling_cost_rate=selling_cost / 100,
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    if p.ltv_exceeded:
        cap = p.ltv_limit
        st.warning(
            f"Loan is {p.loan / p.price:.0%} of price, above the {cap.ltv:.0%} cap for a {cap.reason}. "
            f"You would need at least {money(p.min_downpayment)} down, of which {money(p.min_cash_downpayment)} must be cash."
        )
    else:
        st.caption(
            f"Loan cap {p.ltv_limit.ltv:.0%} ({p.ltv_limit.reason}). "
            f"Minimum cash downpayment {money(p.min_cash_downpayment)}; CPF/cash split beyond that is not modelled."
        )

    listing = Listing(project, price, area_sqft)
    result = analyse(df, listing, p, growth_override=None if growth_input is None else growth_input / 100)
    outcome, be, sim, comps, verdict = result.outcome, result.breakeven, result.sim, result.comps, result.verdict
    listing_psf = listing.psf

    st.divider()
    icon = {Label.FAVOURABLE: "✅", Label.MARGINAL: "⚠️", Label.UNFAVOURABLE: "⛔"}[verdict.label]
    st.subheader(f"{icon} {verdict.label}")
    for s in verdict.signals:
        mark = "▲" if s.score > 0 else "▼" if s.score < 0 else "●"
        st.markdown(f"{mark} **{s.name}.** {s.detail}")

    m = st.columns(5)
    m[0].metric("Net profit (base case)", money(outcome.net_profit))
    m[1].metric("Return on cash invested", f"{outcome.roi:.1%}",
                help=f"Net profit over {money(outcome.cash_invested)}: upfront cash plus instalments and upkeep, less rent.")
    m[2].metric("Annualised (IRR)", "n/a" if math.isnan(outcome.annualized_return) else f"{outcome.annualized_return:.1%}")
    m[3].metric("Chance of profit", f"{sim.probability_of_profit:.0%}")
    m[4].metric("Breakeven growth", f"{be:.1%}/yr")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(style(waterfall(outcome)), width="stretch")
    with right:
        st.plotly_chart(style(histogram(sim)), width="stretch")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(style(sensitivity(p), height=380), width="stretch")
    with right:
        if project and len(comps):
            st.plotly_chart(style(comps_chart(comps, listing_psf, project)), width="stretch")
        elif project:
            st.info("No sales of similar size in this project in the last 24 months.")
        else:
            st.info("Pick a project to compare the asking price with actual sales.")

    with st.expander("Cost breakdown"):
        items = outcome.line_items()
        table = [*items, ("Net profit", outcome.net_profit)]
        st.dataframe(pd.DataFrame({"Item": [k for k, _ in table], "Amount": [money(v) for _, v in table]}),
                     hide_index=True, width="stretch")
        st.caption(f"Monthly instalment {money(outcome.monthly_installment)}. Of the instalments paid while holding, "
                   f"{money(outcome.interest_paid)} is interest and {money(outcome.principal_repaid)} is principal.")

    location_section(df, project)


def waterfall(o: Outcome) -> go.Figure:
    items = [(k, v) for k, v in o.line_items() if abs(v) > 0.5]
    fig = go.Figure(go.Waterfall(
        x=[k for k, _ in items] + ["Net profit"], y=[v for _, v in items] + [0],
        measure=["relative"] * len(items) + ["total"],
        increasing_marker_color=GOOD, decreasing_marker_color=BAD, totals_marker_color=SERIES[0],
        connector_line_color="rgba(128,128,128,0.4)", hovertemplate="%{x}: %{y:$,.0f}<extra></extra>",
    ))
    fig.update_layout(title="Where the money goes (base case)", showlegend=False)
    return fig


def histogram(sim: market.Simulation) -> go.Figure:
    profits = sim.profits
    fig = go.Figure()
    for name, mask, color in (("Loss", profits <= 0, BAD), ("Profit", profits > 0, GOOD)):
        fig.add_histogram(x=profits[mask], name=name, marker_color=color, xbins=dict(size=(profits.max() - profits.min()) / 60 or 1),
                          hovertemplate="%{x:$,.0f}: %{y} runs<extra></extra>")
    fig.add_vline(x=sim.percentile(50), line_dash="dot", annotation_text=f"median {money(sim.percentile(50))}")
    fig.update_layout(title=f"Simulated net profit ({len(sim.profits):,} price paths)", barmode="overlay", bargap=0.02,
                      xaxis_title="Net profit ($)", yaxis_title="Runs")
    return fig


def sensitivity(p: Purchase) -> go.Figure:
    years = np.arange(1, 16)
    growth = np.round(np.arange(-0.02, 0.0601, 0.01), 3)
    rows = {}
    for y in years:
        held = replace(p, holding_years=float(y))
        rows[y] = profit_for_sale_prices(held, projected_price(p.price, growth, held.months))
    z = np.array([[rows[y][i] for y in years] for i in range(len(growth))])
    lim = max(abs(np.min(z)), abs(np.max(z)))
    fig = go.Figure(go.Heatmap(
        z=z, x=years, y=[round(g * 100) for g in growth], colorscale=[[0, BAD], [0.5, "#f0f0f0"], [1, SERIES[0]]],
        zmin=-lim, zmax=lim, colorbar=dict(title="Profit"),
        hovertemplate="Hold %{x} yrs, growth %{y}%/yr: %{z:$,.0f}<extra></extra>",
    ))
    fig.update_layout(title="Net profit by holding period and price growth", xaxis_title="Years held", yaxis_title="Price growth per year")
    fig.update_yaxes(ticksuffix="%", dtick=1)
    return fig


def comps_chart(comps: pd.DataFrame, listing_psf: float, project: str) -> go.Figure:
    fig = px.scatter(comps, x="contract_date", y="psf", hover_data={"area_sqft": ":,.0f", "floor_range": True, "price": ":$,.0f"},
                     labels={"psf": "$ psf", "contract_date": ""}, title=f"Recent similar-size sales in {project}")
    fig.update_traces(marker=dict(size=9, color=SERIES[0], line=dict(width=2, color="white")))
    fig.add_hline(y=listing_psf, line_color=SERIES[1], line_width=2, annotation_text=f"Asking ${listing_psf:,.0f} psf")
    fig.add_hline(y=comps.psf.median(), line_dash="dot", annotation_text=f"Median ${comps.psf.median():,.0f}",
                  annotation_position="bottom right")
    return fig


def location_section(df: pd.DataFrame, project: str | None) -> None:
    st.divider()
    st.subheader("Location")
    known = df[(df.project == project) & df.lat.notna()].tail(1) if project else df.iloc[0:0]
    typed = st.text_input("Look up address, postal code or project", key="location_query",
                          help="Leave blank to use the selected project's own coordinates.")
    query = typed or ("" if len(known) else (project or ""))
    lat = lon = None
    if query:
        try:
            places = geocode(query)
        except Exception as exc:  # network boundary
            st.error(f"Geocoding failed: {exc}")
            return
        if not places:
            st.warning("No match.")
            return
        place = st.selectbox("Match", places, format_func=lambda pl: pl.address)
        lat, lon = place.lat, place.lon
    elif len(known):
        lat, lon = float(known.lat.iloc[0]), float(known.lon.iloc[0])
    if lat is None:
        st.caption("Pick a project with coordinates or type an address to see nearby MRT stations, schools and amenities.")
        return
    try:
        with st.spinner("Looking up nearby amenities…"):
            amenities = geo.nearby_amenities(round(lat, 5), round(lon, 5))  # cached on disk
    except Exception as exc:  # network boundary
        st.error(f"Amenity lookup failed: {exc}")
        return
    summary = geo.amenity_summary(amenities)
    left, right = st.columns([2, 3])
    left.dataframe(summary, hide_index=True, width="stretch", column_config={
        "nearest_m": st.column_config.NumberColumn("Nearest (m)", format="%d"),
        "within_1km": st.column_config.NumberColumn("Within 1 km"),
    })
    pts = pd.concat([amenities, pd.DataFrame([{"category": "This unit", "name": "This unit", "lat": lat, "lon": lon, "distance_m": 0}])])
    pts["kind"] = np.where(pts.category == "This unit", "This unit", "Amenity")
    fig = px.scatter_map(pts, lat="lat", lon="lon", hover_name="name", color="kind", zoom=14, center=dict(lat=lat, lon=lon),
                         color_discrete_map={"Amenity": SERIES[0], "This unit": SERIES[1]},
                         hover_data={"category": True, "distance_m": True, "kind": False, "lat": False, "lon": False},
                         map_style="carto-positron")
    fig.update_traces(marker_size=10)
    right.plotly_chart(style(fig, height=420), width="stretch")
    st.caption("Amenities from OpenStreetMap contributors. Schools within 1 km matter for Primary 1 registration priority.")


# ---------------------------------------------------------------- page

st.title("Condo price analysis")
df = load_store(store_mtime())
if (df.source == Source.DEMO).any():
    st.warning("Demo data loaded: these projects and prices are synthetic. Load URA data in the Data tab for real analysis.")

tabs = st.tabs(["Analyse a unit", "Market", "Data"])
if df.empty:
    with tabs[0]:
        st.info("No transactions yet. Load URA data or the demo dataset in the Data tab.")
    with tabs[1]:
        st.info("No transactions yet.")
else:
    with tabs[0]:
        analyse_tab(df)
    with tabs[1]:
        market_tab(df)
with tabs[2]:
    data_tab(df)
