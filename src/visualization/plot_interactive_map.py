# ==============================================================================
# Interactive Stockholm Price Map
# ==============================================================================

import pandas as pd
import json
import plotly.express as px
import os


# Geojson
try:
    with open('data/raw/neighbourhoods.geojson', 'r', encoding='utf-8') as f:
        geojson_data = json.load(f)
except FileNotFoundError:
    print("error")
    exit()

# Dowload Bayes results
train_df = pd.read_csv("data/processed/train_stockholm.csv")
lookup_df = train_df[['group_idx_pytorch', 'neighbourhood_cleansed']].drop_duplicates()

# count medians
price_df = train_df.groupby('neighbourhood_cleansed')['price_clean'].median().reset_index()
price_df.columns = ['Neighborhood', 'Median_Price_SEK']

# Choropleth-map, Gemini coded this for me
fig = px.choropleth_mapbox(
    price_df,
    geojson=geojson_data,
    locations='Neighborhood',
    featureidkey="properties.neighbourhood",
    color='Neighborhood',
    hover_name='Neighborhood',
    hover_data={'Neighborhood': False, 'Median_Price_SEK': True},
    mapbox_style="carto-positron",
    zoom=9.5,
    center={"lat": 59.3293, "lon": 18.0686},
    opacity=0.7,
    title="Stockholm Neighborhoods: Interactive Selection Map"
)

fig.update_layout(margin={"r":0,"t":40,"l":0,"b":0})

os.makedirs("output/figures", exist_ok=True)
output_path = "output/figures/stockholm_interactive_map.html"
fig.write_html(output_path)
print(f"[SUCCESS] Interactive map saved to {output_path}. Open it in your web browser!")