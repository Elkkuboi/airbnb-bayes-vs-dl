import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import json
import os

print("Ladataan dataa...")
df = pd.read_csv("output/tables/animation_data.csv")
df = df.sort_values(by=['epoch', 'id'])

# --- 1. LÖYDETÄÄN KARTAN RAJAT GEOJSONISTA ---
print("Rakennetaan Tukholman karttaa 3D-lattialle...")
try:
    with open('data/raw/neighbourhoods.geojson', 'r', encoding='utf-8') as f:
        geojson_data = json.load(f)
except FileNotFoundError:
    print("VIRHE: GeoJSON-tiedostoa ei löytynyt!")
    exit()

map_lines_x = []
map_lines_y = []
map_lines_z = [] # Kaikki kartan viivat piirretään lattialle (Z=0)

# Puretaan koordinaatit GeoJSONista
for feature in geojson_data['features']:
    geom = feature['geometry']
    if geom['type'] == 'Polygon':
        coords = geom['coordinates'][0]
        for lon, lat in coords:
            map_lines_x.append(lon)
            map_lines_y.append(lat)
            map_lines_z.append(0)
        # Lisätään None, jotta viiva katkeaa alueiden välillä
        map_lines_x.append(None)
        map_lines_y.append(None)
        map_lines_z.append(None)
    elif geom['type'] == 'MultiPolygon':
        for poly in geom['coordinates']:
            coords = poly[0]
            for lon, lat in coords:
                map_lines_x.append(lon)
                map_lines_y.append(lat)
                map_lines_z.append(0)
            map_lines_x.append(None)
            map_lines_y.append(None)
            map_lines_z.append(None)

# --- 2. LUODAAN ANIMAATIO ---
z_max = df['true_price_sek'].quantile(0.95) * 1.5 
color_max_error = 1500

print("Renderöidään 3D-animaatiota...")
fig = px.scatter_3d(
    df,
    x='longitude',
    y='latitude',
    z='predicted_sek',
    animation_frame='epoch',
    color='absolute_error',
    color_continuous_scale='RdYlBu_r', 
    range_color=[0, color_max_error],       
    range_z=[0, z_max],
    title="Neural Network Learning Stockholm Housing Prices"
)

# --- 3. LISÄTÄÄN KARTTA LATTIALLE ---
fig.add_trace(
    go.Scatter3d(
        x=map_lines_x,
        y=map_lines_y,
        z=map_lines_z,
        mode='lines',
        line=dict(color='lightgray', width=2),
        hoverinfo='skip',
        showlegend=False
    )
)

# Koska olemme lisäämässä staattisen kartan animaatioon, varmistetaan että se näkyy jokaisessa ruudussa
for frame in fig.frames:
    frame.data = frame.data + (go.Scatter3d(x=map_lines_x, y=map_lines_y, z=map_lines_z, mode='lines', line=dict(color='lightgray', width=2), hoverinfo='skip', showlegend=False),)


# --- 4. ULKOASU JA TAIKANAPPI (AKSELIEN PIILOTUS) ---
fig.update_traces(
    marker=dict(size=4, symbol='diamond', opacity=1.0, line=dict(width=0)),
    projection=dict(z=dict(show=True, opacity=0.5, scale=1)), 
    selector=dict(type='scatter3d', mode='markers') 
)

# Otetaan talteen Plotlyn automaattisesti luomat Play/Pause -napit
original_updatemenus = list(fig.layout.updatemenus) if fig.layout.updatemenus else []

# Määritellään omat painikkeet akselien piilottamiseen
custom_updatemenus = [
    dict(
        type="buttons",
        direction="right",
        x=0.0,
        y=1.1, # Asetetaan napit hieman ylemmäs, jotta ne eivät mene Play-napin päälle
        showactive=True,
        buttons=list([
            dict(
                label="Hide Axes (Clean View)",
                method="relayout",
                args=[{"scene.xaxis.visible": False, "scene.yaxis.visible": False, "scene.zaxis.visible": False}]
            ),
            dict(
                label="Show Axes",
                method="relayout",
                args=[{"scene.xaxis.visible": True, "scene.yaxis.visible": True, "scene.zaxis.visible": True}]
            )
        ]),
    )
]

fig.update_layout(
    template="plotly_white",
    # YHDISTETÄÄN alkuperäiset (Play) ja omat napit!
    updatemenus=original_updatemenus + custom_updatemenus, 
    scene=dict(
        xaxis_title='Longitude', yaxis_title='Latitude', zaxis_title='Predicted Price (SEK)',
        xaxis=dict(backgroundcolor="white", gridcolor="lightgray", showbackground=True),
        yaxis=dict(backgroundcolor="white", gridcolor="lightgray", showbackground=True),
        zaxis=dict(backgroundcolor="rgb(245,245,245)", gridcolor="white", showbackground=True),
        camera=dict(eye=dict(x=1.2, y=1.2, z=1.0))
    ),
    margin=dict(l=0, r=0, b=0, t=50)
)

out_path = "output/figures/price_animation_map.html"
fig.write_html(out_path)
print(f"Valmis! Avaa selaimessa: {out_path}")

fig.show()