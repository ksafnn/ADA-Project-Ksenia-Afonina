# Shared variables, labels and functions used by the notebooks.
# AI assistance: OpenAI Codex for code writing, editing and debugging; see the paper appendix.
import pandas as pd
from IPython.display import display
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Healthcare system: resources, financing and access to care
health_system = [
    "spending_pc",
    "prevention_share",
    "doctors_1000",
    "gps_1000",
    "nurses_1000",
    "beds_1000",
    "oop_share",
    "gov_share",
    "unmet_needs_share",
]

# Economic, social and environmental context
context = ["gdp_pc", "pop65_share", "unemployment_rate", "tertiary_share", "gini_index", "pm25_ugm3"]

# Health outcomes
outcomes = ["treatable_mort_100k", "preventable_mort_100k", "covid_mort_100k", "preventable_excl_covid_100k", "life_exp_years"]

# Labels for tables
labels = {
    "spending_pc": "Health expenditure per person (USD PPP, 2020 prices)",
    "prevention_share": "Prevention (% of health expenditure)",
    "doctors_1000": "Practising physicians per 1,000",
    "gps_1000": "Generalist practitioners per 1,000",
    "nurses_1000": "Practising nurses per 1,000",
    "beds_1000": "Hospital beds per 1,000",
    "oop_share": "Out-of-pocket payments (% of health expenditure)",
    "gov_share": "Government spending (% of health expenditure)",
    "unmet_needs_share": "Unmet need for medical care (%)",
    "gdp_pc": "GDP per person (PPP, 2021 international dollars)",
    "pop65_share": "Population aged 65 and over (%)",
    "unemployment_rate": "Unemployment rate (%)",
    "tertiary_share": "Tertiary education, aged 25-64 (%)",
    "gini_index": "Gini index of disposable income",
    "pm25_ugm3": "PM2.5 exposure (µg/m³)",
    "treatable_mort_100k": "Treatable mortality per 100,000",
    "preventable_mort_100k": "Preventable mortality per 100,000",
    "covid_mort_100k": "COVID-19 mortality per 100,000",
    "preventable_excl_covid_100k": "Preventable mortality excl. COVID-19 per 100,000",
    "life_exp_years": "Life expectancy at birth (years)",
}

# Short labels for figures
short_labels = {
    "spending_pc": "Health expenditure",
    "prevention_share": "Prevention",
    "doctors_1000": "Physicians",
    "gps_1000": "Generalists",
    "nurses_1000": "Nurses",
    "beds_1000": "Hospital beds",
    "oop_share": "Out-of-pocket",
    "gov_share": "Government",
    "unmet_needs_share": "Unmet needs",
    "gdp_pc": "GDP",
    "pop65_share": "Aged 65+",
    "unemployment_rate": "Unemployment",
    "tertiary_share": "Tertiary education",
    "gini_index": "Gini",
    "pm25_ugm3": "PM2.5",
    "treatable_mort_100k": "Treatable mortality",
    "preventable_mort_100k": "Preventable mortality",
    "covid_mort_100k": "COVID-19 mortality",
    "preventable_excl_covid_100k": "Preventable excl. COVID-19",
    "life_exp_years": "Life expectancy",
}

# Colours: three series colours, a diverging midpoint, ink and grid greys
palette = {
    "blue": "#2a78d6",
    "orange": "#eb6834",
    "aqua": "#1baf7a",
    "red": "#e34948",
    "midpoint": "#f0efec",
    "ink": "#0b0b0b",
    "ink_secondary": "#52514e",
    "ink_muted": "#898781",
    "grid": "#e1e0d9",
}

# Colour and marker of each cluster, in a fixed order
cluster_colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
cluster_markers = ["o", "s", "^", "D", "v", "P"]


# Label scatter points with country codes; optional point offsets avoid overlaps.
def label_countries(ax, x, y, offsets):
    offsets = {code: offset for code, offset in offsets.items() if code in x.index}
    for code in x.index.drop(list(offsets)):
        ax.annotate(code, (x[code], y[code]), xytext=(4, 3), textcoords="offset points", fontsize=7, color=palette["ink_secondary"])
    for code, offset in offsets.items():
        ax.annotate(code,
            (x[code], y[code]),
            xytext=offset,
            textcoords="offset points",
            fontsize=7,
            color=palette["ink_secondary"],
            arrowprops={"arrowstyle": "-", "color": palette["ink_muted"], "linewidth": 0.5, "shrinkA": 0, "shrinkB": 4})


# Matplotlib settings for every figure
plot_style = {
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titlecolor": "#0b0b0b",
    "axes.labelcolor": "#52514e",
    "axes.edgecolor": "#c3c2b7",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": "#e1e0d9",
    "grid.linewidth": 0.6,
    "xtick.color": "#c3c2b7",
    "ytick.color": "#c3c2b7",
    "xtick.labelcolor": "#52514e",
    "ytick.labelcolor": "#52514e",
    "legend.frameon": False,
    "lines.linewidth": 2,
}


# Ordinary notebook tables with selectable text; LaTeX exports are saved separately.
def show_table(data, decimals=2):
    with pd.option_context(
        "display.max_rows", None,
        "display.max_columns", None,
        "display.max_colwidth", None,
        "display.precision", decimals,
    ):
        display(data.round(decimals))


# PCA on the standardised healthcare system variables: the fitted PCA and the scores on every component
def run_pca(data):
    standardised = StandardScaler().fit_transform(data[health_system])
    pca = PCA().fit(standardised)
    scores = pd.DataFrame(pca.transform(standardised), columns=[f"PC{k}" for k in range(1, len(health_system) + 1)], index=data.index)
    return pca, scores


# Correlation of each healthcare system variable with each component
def correlation_loadings(data, scores):
    return pd.concat([data[health_system], scores], axis=1).corr().loc[health_system, scores.columns]


# Components with an eigenvalue above 1 (Kaiser criterion)
def kaiser_components(pca):
    eigenvalues = pca.explained_variance_ratio_ * len(health_system)
    return [f"PC{k}" for k in range(1, int((eigenvalues > 1).sum()) + 1)]


# K-means with 2 to 6 clusters: within-cluster sum of squares and mean silhouette
def silhouette_table(country_scores):
    table = pd.DataFrame(index=pd.Index(range(2, 7), name="Clusters"), columns=["Within-cluster sum of squares", "Silhouette"], dtype=float)
    for k in table.index:
        kmeans = KMeans(n_clusters=k, n_init=50, random_state=42).fit(country_scores)
        table.loc[k, "Within-cluster sum of squares"] = kmeans.inertia_
        table.loc[k, "Silhouette"] = silhouette_score(country_scores, kmeans.labels_)
    return table


# K-means clusters, numbered from the lowest to the highest mean PC1
def kmeans_clusters(country_scores, k):
    kmeans_labels = pd.Series(KMeans(n_clusters=k, n_init=50, random_state=42).fit(country_scores).labels_, index=country_scores.index)
    return kmeans_labels.map(country_scores.groupby(kmeans_labels)["PC1"].mean().rank().astype(int))


# Linear regression with a separate effect for each observed year, fitted within training folds
def year_effects_model():
    preprocessing = ColumnTransformer([
        ("variables", StandardScaler(), health_system + context),
        ("years", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="error"), ["year"]),
    ])
    return make_pipeline(preprocessing, LinearRegression())


# The same error measures for the main predictions and the sample checks
def prediction_scores(result):
    squared_errors = (result["Observed"] - result["Predicted"]) ** 2
    country_mse = squared_errors.groupby(result["country_code"]).mean()
    return (
        root_mean_squared_error(result["Observed"], result["Predicted"]),
        r2_score(result["Observed"], result["Predicted"]),
        country_mse.mean() ** 0.5,
    )


# Read one saved metric consistently in the paper and presentation builders.
def saved_score(performance, outcome, validation, model, metric):
    rows = performance[
        (performance["Outcome"] == outcome)
        & (performance["Validation"] == validation)
        & (performance["Model"] == model)
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one saved score: {outcome}, {validation}, {model}")
    return float(rows.iloc[0][metric])
