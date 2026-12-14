import glob
import os
import numpy as np
import pandas as pd
import geopandas as gpd
from libpysal.weights import Queen
from esda.moran import Moran, Moran_Local
from spreg import OLS, ML_Lag, ML_Error

os.makedirs("data/processed", exist_ok=True)
os.makedirs("outputs/tables", exist_ok=True)

TARGET_CRS = "EPSG:27700"
log_lines = []


def log(msg):
    print(msg)
    log_lines.append(msg)


# 1. Load LSOA 2021 polygons & reproject to EPSG:27700
lsoa_path = "data/raw/lsoa_2021/LSOA_2021_EW_BSC_V4_250122_RUC_LSOA_final.shp"
lsoa = gpd.read_file(lsoa_path)
lsoa_code_col = next(
    c for c in lsoa.columns
    if "LSOA21CD" in c.upper() or ("LSOA" in c.upper() and c.upper().endswith("CD"))
)
lsoa = lsoa.rename(columns={lsoa_code_col: "LSOA21CD"}).to_crs(TARGET_CRS)

invalid_n = int((~lsoa.geometry.is_valid).sum())
if invalid_n > 0:
    lsoa["geometry"] = lsoa.geometry.buffer(0)
log(f"LSOA polygons loaded (EW): {len(lsoa):,} | Invalid geometries fixed: {invalid_n}")

# Filter strictly to the 33 Greater London local authorities (City of London + 32 boroughs)
london_boroughs = (
    "Barking and Dagenham", "Barnet", "Bexley", "Brent", "Bromley", "Camden",
    "City of London", "Croydon", "Ealing", "Enfield", "Greenwich", "Hackney",
    "Hammersmith and Fulham", "Haringey", "Harrow", "Havering", "Hillingdon",
    "Hounslow", "Islington", "Kensington and Chelsea", "Kingston upon Thames",
    "Lambeth", "Lewisham", "Merton", "Newham", "Redbridge",
    "Richmond upon Thames", "Southwark", "Sutton", "Tower Hamlets",
    "Waltham Forest", "Wandsworth", "Westminster",
)
name_col = next(
    c for c in lsoa.columns
    if "LSOA21NM" in c.upper() or (c.upper().endswith("NM") and "LSOA" in c.upper())
)
lsoa = lsoa[lsoa[name_col].astype(str).str.startswith(london_boroughs)].copy()
lsoa["area_km2"] = lsoa.geometry.area / 1e6
log(f"Greater London LSOAs retained (33 boroughs): {len(lsoa):,}")

# 2. Load 12-month street-level crime CSVs (2025-11 to 2026-10)
all_crime_files = sorted(glob.glob("data/raw/crime/**/*-street.csv", recursive=True))
crime_files = [f for f in all_crime_files if not os.path.basename(f).startswith("2025-10")]
log(f"Crime CSV files used (2025-11 to 2026-10): {len(crime_files)} (excluded 2025-10 for exact 12-month window)")

crime_cols = ["Crime ID", "Month", "Longitude", "Latitude", "LSOA code", "Crime type"]
crime_df = pd.concat((pd.read_csv(f, usecols=crime_cols) for f in crime_files), ignore_index=True)
n_crime_raw = len(crime_df)

# Deduplicate ONLY non-null Crime IDs (ASB records legitimately have blank Crime ID)
has_id = crime_df["Crime ID"].notna() & (crime_df["Crime ID"].astype(str).str.strip() != "")
crime_with_id = crime_df[has_id].drop_duplicates(subset=["Crime ID", "Month"])
crime_no_id = crime_df[~has_id]
crime_df = pd.concat([crime_with_id, crime_no_id], ignore_index=True)
n_crime_dedup = len(crime_df)

# Drop missing coordinates
crime_df = crime_df.dropna(subset=["Longitude", "Latitude"]).copy()
n_crime_coords = len(crime_df)
log(f"Crime rows -> raw: {n_crime_raw:,} | after ID dedup: {n_crime_dedup:,} | valid coords: {n_crime_coords:,}")

# Spatial join crime points -> Greater London LSOAs in EPSG:27700
crime_gdf = gpd.GeoDataFrame(
    crime_df,
    geometry=gpd.points_from_xy(crime_df["Longitude"], crime_df["Latitude"]),
    crs="EPSG:4326",
).to_crs(TARGET_CRS)

crime_join = gpd.sjoin(crime_gdf[["geometry"]], lsoa[["LSOA21CD", "geometry"]], how="inner", predicate="within")
crime_counts = crime_join.groupby("LSOA21CD").size().rename("crime_count")
lsoa = lsoa.merge(crime_counts, on="LSOA21CD", how="left")
lsoa["crime_count"] = lsoa["crime_count"].fillna(0).astype(int)
log(f"Crime points matched within Greater London LSOAs: {int(lsoa['crime_count'].sum()):,}")

# 3. Merge Census 2021 TS001 usual resident population
pop_df = pd.read_csv("data/raw/census2021-ts001-lsoa.csv")
code_col = next(
    c for c in pop_df.columns
    if "geography code" in c.lower() or ("lsoa" in c.lower() and "code" in c.lower())
)
total_col = next(
    c for c in pop_df.columns
    if "total" in c.lower() and "household" not in c.lower() and "communal" not in c.lower()
)
log(f"Population columns matched -> code: '{code_col}' | total: '{total_col}'")

pop_clean = pop_df[[code_col, total_col]].rename(columns={code_col: "LSOA21CD", total_col: "population"})
pop_clean["population"] = pd.to_numeric(pop_clean["population"], errors="coerce")

lsoa = lsoa.merge(pop_clean, on="LSOA21CD", how="inner")
lsoa = lsoa[lsoa["population"] > 0].copy()
lsoa["crime_rate_1k"] = (lsoa["crime_count"] / lsoa["population"]) * 1000.0
log(f"LSOAs after population merge (pop > 0): {len(lsoa):,}")

# 4. Load NaPTAN Stops.csv directly in EPSG:27700 (Easting/Northing have 0 missing values)
stops_df = pd.read_csv(
    "data/raw/Stops.csv",
    usecols=["ATCOCode", "Easting", "Northing", "StopType", "Status"],
    dtype={"ATCOCode": str},
    low_memory=False,
)
n_stops_raw = len(stops_df)
stops_df = stops_df[stops_df["Status"].str.lower() == "active"].dropna(subset=["Easting", "Northing"])
stops_df = stops_df.drop_duplicates(subset=["ATCOCode"])
transit_types = {"BCT", "BCS", "BCE", "BCQ", "RLY", "RSE", "PLT", "TMU", "MET"}
stops_df = stops_df[stops_df["StopType"].isin(transit_types)].copy()

stops_gdf = gpd.GeoDataFrame(
    stops_df[["ATCOCode"]],
    geometry=gpd.points_from_xy(stops_df["Easting"], stops_df["Northing"]),
    crs=TARGET_CRS,
)
stop_join = gpd.sjoin(stops_gdf, lsoa[["LSOA21CD", "geometry"]], how="inner", predicate="within")
stop_counts = stop_join.groupby("LSOA21CD").size().rename("stop_count")
lsoa = lsoa.merge(stop_counts, on="LSOA21CD", how="left")
lsoa["stop_count"] = lsoa["stop_count"].fillna(0).astype(int)
lsoa["stop_density_km2"] = lsoa["stop_count"] / lsoa["area_km2"]
log(f"Stops -> raw: {n_stops_raw:,} | active transit matched in London: {int(lsoa['stop_count'].sum()):,}")

# 5. Spatial weights (Queen contiguity, row-standardized)
w = Queen.from_dataframe(lsoa, use_index=False)
if len(w.islands) > 0:
    log(f"Queen islands detected: {len(w.islands)} -> removing islands for contiguity models")
    keep_mask = ~lsoa.index.isin(w.islands)
    lsoa = lsoa.loc[keep_mask].reset_index(drop=True)
    w = Queen.from_dataframe(lsoa, use_index=False)
w.transform = "r"

# 6. Global & Local Moran's I on crime_rate_1k
np.random.seed(42)
y = lsoa["crime_rate_1k"].to_numpy(dtype=float)
mi = Moran(y, w, permutations=999)
log(f"Global Moran's I (crime_rate_1k): I = {mi.I:.4f}, E[I] = {mi.EI:.4f}, z_sim = {mi.z_sim:.2f}, p_sim = {mi.p_sim:.4f}")

lisa = Moran_Local(y, w, permutations=999)
lsoa["lisa_I"] = lisa.Is
lsoa["lisa_q"] = lisa.q
lsoa["lisa_p"] = lisa.p_sim
labels = {1: "HH (Hotspot)", 2: "LH (Spatial Outlier)", 3: "LL (Coldspot)", 4: "HL (Spatial Outlier)"}
lsoa["lisa_cluster"] = np.where(lisa.p_sim < 0.05, pd.Series(lisa.q).map(labels), "Not Significant")
log("LISA cluster counts (p < 0.05):\n" + lsoa["lisa_cluster"].value_counts().to_string())

# 7. OLS vs Spatial Lag vs Spatial Error
X = lsoa[["stop_density_km2"]].to_numpy(dtype=float)
ols = OLS(y.reshape(-1, 1), X, w=w, spat_diag=True, name_y="crime_rate_1k", name_x=["stop_density_km2"])
lag = ML_Lag(y.reshape(-1, 1), X, w=w, name_y="crime_rate_1k", name_x=["stop_density_km2"])
err = ML_Error(y.reshape(-1, 1), X, w=w, name_y="crime_rate_1k", name_x=["stop_density_km2"])

res_ols_mi = Moran(ols.u.ravel(), w, permutations=999)
res_lag_mi = Moran(lag.e_pred.ravel(), w, permutations=999)
res_err_mi = Moran(err.e_filtered.ravel(), w, permutations=999)

log(f"OLS   -> beta={ols.betas[1,0]:.4f}, R2={ols.r2:.4f}, AIC={ols.aic:.2f}, resid Moran's I={res_ols_mi.I:.4f} (p={res_ols_mi.p_sim:.4f})")
log(f"LAG   -> beta={lag.betas[1,0]:.4f}, rho={lag.rho:.4f}, pseudo-R2={lag.pr2:.4f}, AIC={lag.aic:.2f}, resid Moran's I={res_lag_mi.I:.4f} (p={res_lag_mi.p_sim:.4f})")
log(f"ERROR -> beta={err.betas[1,0]:.4f}, lambda={err.lam:.4f}, pseudo-R2={err.pr2:.4f}, AIC={err.aic:.2f}, resid Moran's I={res_err_mi.I:.4f} (p={res_err_mi.p_sim:.4f})")

# Save residuals & GeoPackage for QGIS mapping
lsoa["resid_ols"] = ols.u.ravel()
lsoa["resid_err"] = err.e_filtered.ravel()
lsoa["resid_lag"] = lag.e_pred.ravel()
lsoa.to_file("data/processed/london_analysis.gpkg", driver="GPKG")

with open("outputs/tables/summary_stats.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(log_lines))
print("\nSaved data/processed/london_analysis.gpkg and outputs/tables/summary_stats.txt")