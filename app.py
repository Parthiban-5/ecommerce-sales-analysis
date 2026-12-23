"""E-Commerce Sales Analysis: a Streamlit + Plotly dashboard."""
import warnings
from html import escape
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "cleaned_superstore.csv"
BLUE, TEAL, AMBER, RED = "#2456E6", "#0F9D8A", "#E8A13A", "#D9485F"
COLORS = [BLUE, TEAL, AMBER, "#7A5AF8", RED]
REQUIRED = ["order_date", "order_id", "sales", "profit", "discount", "category",
            "sub_category", "region", "segment", "ship_mode"]

st.set_page_config(page_title="E-Commerce Sales Analysis", page_icon="📊", layout="wide")


# ---------- Data ----------
def parse_dates(s):
    """Try month-first and day-first, keep whichever parses more rows."""
    warnings.filterwarnings("ignore", message="Parsing dates in")
    a = pd.to_datetime(s, errors="coerce")
    b = pd.to_datetime(s, errors="coerce", dayfirst=True)
    return b if b.notna().sum() > a.notna().sum() else a


@st.cache_data
def load_data(path, modified):  # `modified` refreshes the cache when the file changes
    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    # Accept "Order Date", "order_date", "Sub-Category" and similar spellings.
    df.columns = df.columns.str.strip().str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True)
    if "customer_id" not in df and "customer_name" in df:
        df["customer_id"] = df["customer_name"]
    missing = [c for c in REQUIRED + ["customer_id"] if c not in df]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    df["order_date"] = parse_dates(df["order_date"])
    for col in ["sales", "profit", "discount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    total = len(df)
    df = df.dropna(subset=["order_date", "order_id", "sales", "profit", "discount"]).copy()
    if df.empty:
        raise ValueError("No rows have a valid order date, order ID, sales, profit and discount.")
    if df["discount"].max() > 1:  # stored as percentages
        df["discount"] /= 100
    for col in ["category", "sub_category", "region", "segment", "ship_mode"]:
        df[col] = df[col].fillna("Unknown").astype(str)

    # Shipping days: derive from dates, else use an existing column.
    if "ship_date" in df:
        days = (parse_dates(df["ship_date"]) - df["order_date"]).dt.days
    else:
        days = pd.to_numeric(df.get("shipping_days", pd.Series(index=df.index, dtype=float)), errors="coerce")
    df["ship_days"] = days.where(days >= 0)
    return df, total - len(df)


# ---------- Helpers ----------
def money(v):
    sign, v = "-" if v < 0 else "", abs(v)
    if v >= 1e6:
        return f"{sign}${v / 1e6:,.2f}M"
    if v >= 1e4:
        return f"{sign}${v / 1e3:,.1f}K"
    return f"{sign}${v:,.0f}"


def margin(profit, sales):
    return profit / sales * 100 if sales else 0.0


def summarise(df, by):
    g = df.groupby(by, as_index=False, observed=True).agg(
        Sales=("sales", "sum"), Profit=("profit", "sum"), Orders=("order_id", "nunique"))
    g["Margin %"] = (g["Profit"] / g["Sales"].where(g["Sales"] != 0) * 100).round(2)
    return g


def show(fig, title, money_axis="y"):
    fig.update_layout(title=title, template="plotly_white", height=390, colorway=COLORS,
                      font=dict(family="Manrope, sans-serif", color="#14213D"),
                      margin=dict(l=20, r=20, t=75, b=20), legend=dict(title="", orientation="h", y=1.08))
    if money_axis == "y":
        fig.update_yaxes(tickprefix="$")
    elif money_axis == "x":
        fig.update_xaxes(tickprefix="$")
    st.plotly_chart(fig, theme=None)


def bars(df, by, title, horizontal=False):
    """Grouped sales and profit bars with margin and orders on hover."""
    g = summarise(df, by).sort_values("Sales", ascending=horizontal)
    hover = {"Orders": True, "Margin %": True, "value": ":$,.2f"}
    x, y = (["Sales", "Profit"], by) if horizontal else (by, ["Sales", "Profit"])
    fig = px.bar(g, x=x, y=y, barmode="group", orientation="h" if horizontal else "v",
                 hover_data=hover, color_discrete_sequence=[BLUE, TEAL])
    fig.update_layout(xaxis_title="", yaxis_title="")
    if horizontal:
        fig.update_traces(hovertemplate="%{y}<br>%{x:$,.2f}")
    show(fig, title, "x" if horizontal else "y")


def trend(df, freq, title):
    g = df.set_index("order_date")[["sales", "profit"]].resample(freq).sum().reset_index()
    g.columns = ["Date", "Sales", "Profit"]
    fig = px.line(g, x="Date", y=["Sales", "Profit"], markers=True, color_discrete_sequence=[BLUE, TEAL])
    fig.update_traces(hovertemplate="%{x|%b %Y}<br>%{y:$,.2f}")
    fig.update_layout(xaxis_title="", yaxis_title="", hovermode="x unified")
    show(fig, title)


def donut(df, by, title):
    fig = px.pie(summarise(df, by), names=by, values="Sales", hole=.62)
    fig.update_traces(hovertemplate="%{label}<br>Sales %{value:$,.2f}<br>%{percent}")
    show(fig, title, None)


def table(df, by):
    st.dataframe(summarise(df, by).sort_values("Sales", ascending=False), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="$%.2f") for c in ["Sales", "Profit"]})


# ---------- Pages ----------
def overview(df):
    sales, profit = df["sales"].sum(), df["profit"].sum()
    cards = [("Total sales", money(sales)), ("Total profit", money(profit)),
             ("Total orders", f"{df['order_id'].nunique():,}"),
             ("Total customers", f"{df['customer_id'].nunique():,}"),
             ("Profit margin", f"{margin(profit, sales):.1f}%")]
    html = "".join(f'<div class="kpi"><span>{k}</span><b>{v}</b></div>' for k, v in cards)
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)
    trend(df, "MS", "Monthly sales and profit")
    a, b = st.columns(2)
    with a:
        bars(df, "category", "Performance by category")
    with b:
        donut(df, "region", "Share of sales by region")


def sales_page(df):
    trend(df, "MS", "Monthly trend")
    yearly = df.assign(Year=df["order_date"].dt.year.astype(str))
    a, b = st.columns(2)
    with a:
        bars(yearly, "Year", "Yearly sales and profit")
    with b:
        monthly = yearly.assign(Month=yearly["order_date"].dt.month)
        g = monthly.groupby(["Year", "Month"], as_index=False)["sales"].sum()
        fig = px.line(g, x="Month", y="sales", color="Year", markers=True, labels={"sales": "Sales"})
        fig.update_xaxes(dtick=1)
        show(fig, "Seasonality: sales by month")
    st.caption("Years cut off by the date filter or dataset are partial.")


def product_page(df):
    bars(df, "category", "Sales and profit by category")
    bars(df, "sub_category", "Sales and profit by sub-category", horizontal=True)
    table(df, ["category", "sub_category"])


def regional_page(df):
    bars(df, "region", "Sales and profit by region")
    g = summarise(df, ["region", "category"])
    fig = px.density_heatmap(g, x="category", y="region", z="Profit", histfunc="sum",
                             text_auto=",.0f", color_continuous_scale=[RED, "#F4F6FA", TEAL],
                             color_continuous_midpoint=0)
    show(fig, "Profit by region and category ($)", None)
    table(df, "region")


def customer_page(df):
    a, b = st.columns(2)
    with a:
        donut(df, "segment", "Sales share by segment")
    with b:
        bars(df, "segment", "Sales and profit by segment")
    table(df, "segment")


def discount_page(df):
    bands = pd.cut(df["discount"], [-.001, 0, .1, .2, .3, .5, 1],
                   labels=["0%", "1–10%", "11–20%", "21–30%", "31–50%", "51–100%"])
    g = summarise(df.assign(Band=bands), "Band")
    fig = px.bar(g, x="Band", y="Profit", hover_data=["Sales", "Orders", "Margin %"])
    fig.update_traces(marker_color=[TEAL if p >= 0 else RED for p in g["Profit"]])
    show(fig, "Total profit by discount band")
    fig = px.scatter(df, x="discount", y="profit", color="category", opacity=.55,
                     hover_data=["sub_category", "sales"], labels={"discount": "Discount", "profit": "Profit"})
    fig.update_xaxes(tickformat=".0%")
    show(fig, "Discount and profit for each order line")


def shipping_page(df):
    g = df.groupby("ship_mode", as_index=False).agg(
        Orders=("order_id", "nunique"), Days=("ship_days", "mean"), Sales=("sales", "sum"))
    a, b = st.columns(2)
    with a:
        show(px.bar(g.sort_values("Orders"), x="Orders", y="ship_mode", hover_data=["Sales"],
                    labels={"ship_mode": ""}), "Orders by shipping mode", None)
    with b:
        if g["Days"].notna().any():
            fig = px.bar(g.sort_values("Days"), x="ship_mode", y="Days",
                         labels={"ship_mode": "", "Days": "Average days"}, hover_data={"Days": ":.2f"})
            fig.update_traces(marker_color=AMBER)
            show(fig, "Average shipping days", None)
        else:
            st.info("Add a ship date or shipping days column to see delivery times.")


def insights_page(df):
    """Every sentence is computed from the filtered rows."""
    notes = []
    sales, profit = df["sales"].sum(), df["profit"].sum()
    notes.append(f"Sales of {money(sales)} produced {money(profit)} profit, a {margin(profit, sales):.1f}% margin.")
    for col, name in [("category", "category"), ("sub_category", "sub-category"),
                      ("region", "region"), ("segment", "customer segment")]:
        g = summarise(df, col)
        if len(g) < 2:
            continue
        top, low = g.loc[g["Sales"].idxmax()], g.loc[g["Profit"].idxmin()]
        notes.append(f"{top[col]} is the top {name} by sales ({money(top['Sales'])}). "
                     f"{low[col]} has the lowest profit ({money(low['Profit'])}).")
    months = df.groupby(df["order_date"].dt.to_period("M"))["sales"].sum()
    notes.append(f"The strongest month was {months.idxmax().strftime('%B %Y')} with {money(months.max())} in sales.")
    disc, full = df[df["discount"] > 0], df[df["discount"] == 0]
    if len(disc) and len(full):
        notes.append(f"Discounted lines earned a {margin(disc['profit'].sum(), disc['sales'].sum()):.1f}% margin, "
                     f"against {margin(full['profit'].sum(), full['sales'].sum()):.1f}% without a discount.")
    notes.append(f"{(df['profit'] < 0).mean():.1%} of order lines lost money, "
                 f"totalling {money(df.loc[df['profit'] < 0, 'profit'].sum())}.")
    days = df.groupby("ship_mode")["ship_days"].mean().dropna()
    if len(days):
        notes.append(f"{days.idxmin()} ships fastest, averaging {days.min():.1f} days.")
    for note in notes:
        # "&#36;" stops Streamlit reading dollar pairs as maths.
        st.markdown(f'<div class="insight">{escape(note).replace("$", "&#36;")}</div>', unsafe_allow_html=True)


PAGES = {"Overview": overview, "Sales analysis": sales_page, "Product analysis": product_page,
         "Regional analysis": regional_page, "Customer analysis": customer_page,
         "Discount analysis": discount_page, "Shipping analysis": shipping_page,
         "Business insights": insights_page}
FILTERS = {"region": "Region", "category": "Category", "segment": "Customer segment"}


def reset_filters():
    for key in ["dates", *FILTERS]:
        st.session_state.pop(key, None)


def main():
    css = BASE / "assets" / "style.css"
    if css.exists():
        st.markdown(f"<style>{css.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    if not DATA_PATH.exists():
        st.error(f"Dataset not found. Save your CSV as `{DATA_PATH}` and reload.")
        st.stop()
    try:
        df, dropped = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime)
    except Exception as err:
        st.error(f"The dataset could not be loaded. {err}")
        st.stop()

    with st.sidebar:
        st.header("E-Commerce Sales Analysis")
        page = st.radio("Navigation", list(PAGES), label_visibility="collapsed")
        st.divider()
        first, last = df["order_date"].min().date(), df["order_date"].max().date()
        dates = st.date_input("Order date range", (first, last), first, last, key="dates")
        picks = {c: st.multiselect(label, sorted(df[c].unique()), key=c, placeholder="All")
                 for c, label in FILTERS.items()}
        st.button("Reset filters", on_click=reset_filters)

    st.title(page)
    if len(dates) != 2:
        st.info("Choose an end date to finish the date range.")
        st.stop()
    view = df[df["order_date"].dt.date.between(*dates)]
    for col, chosen in picks.items():
        if chosen:  # an empty selection means "all"
            view = view[view[col].isin(chosen)]
    if view.empty:
        st.warning("No orders match these filters. Widen the date range or select Reset filters.")
        st.stop()
    st.caption(f"{len(view):,} order lines, {dates[0]:%d %b %Y} to {dates[1]:%d %b %Y}")
    if dropped:
        st.caption(f"{dropped:,} invalid rows were excluded when loading.")
    PAGES[page](view)


main()
