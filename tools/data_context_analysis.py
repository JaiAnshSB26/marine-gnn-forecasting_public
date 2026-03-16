import pandas as pd
import numpy as np

# Load raw data
prox = pd.read_csv('data/raw/simulated_vessel_proximity_events.csv')
pos = pd.read_csv('data/raw/vessel_positions.csv')

print('=== Proximity Events ===')
print(f'Total events: {len(prox)}')
print(f'Unique event IDs: {prox.proximity_event_id.nunique()}')
pairs = prox.groupby(['vessel_id1','vessel_id2']).size()
print(f'Unique vessel pairs: {len(pairs)}')
print(f'Location range: lon [{prox.lon.min():.3f}, {prox.lon.max():.3f}], lat [{prox.lat.min():.3f}, {prox.lat.max():.3f}]')

print(f'\n=== Vessel Speeds ===')
print(f'Speed stats: min={pos.speed.min():.1f}, max={pos.speed.max():.1f}, mean={pos.speed.mean():.1f}, median={pos.speed.median():.1f}')
slow = pos[pos.speed < 2]
print(f'Observations with speed < 2 knots (potentially docked): {len(slow)} ({len(slow)/len(pos)*100:.1f}%)')
print(f'Unique vessels with speed < 2: {slow.vessel_id.nunique()} out of {pos.vessel_id.nunique()}')

# Cluster proximity events by location
prox['lon_r'] = (prox.lon * 10).round() / 10
prox['lat_r'] = (prox.lat * 10).round() / 10
clusters = prox.groupby(['lon_r','lat_r']).size().sort_values(ascending=False)
print(f'\n=== Proximity Event Clustering (potential ports/traffic hubs) ===')
print('Top 10 location clusters:')
for (lon, lat), count in clusters.head(10).items():
    print(f'  ({lon:.1f}, {lat:.1f}): {count} events')

# Check if proximity-event vessels ever go slow
prox_vessels = set(prox.vessel_id1.unique()) | set(prox.vessel_id2.unique())
slow_prox = pos[(pos.vessel_id.isin(prox_vessels)) & (pos.speed < 2)]
print(f'\nVessels in proximity events with speed<2 obs: {slow_prox.vessel_id.nunique()} vessels, {len(slow_prox)} obs')

# Check: for collision graphs, what is distance distribution at time of proximity event?
import torch

graphs = torch.load('data/processed/collision_graphs/test_graphs.pt', weights_only=False)
min_dists = []
for g in graphs:
    if 'distances' in g:
        d = np.array(g['distances']).flatten()
        min_dists.append(d.min())
    if 'future_distances' in g:
        fd = np.array(g['future_distances']).flatten()
        min_dists.append(fd.min())

min_dists = np.array(min_dists)
print(f'\n=== Minimum distances in test graphs ===')
print(f'Min: {min_dists.min():.0f}m, Max: {min_dists.max():.0f}m, Mean: {min_dists.mean():.0f}m, Median: {np.median(min_dists):.0f}m')
print(f'< 500m (very close / port?): {(min_dists < 500).sum()} ({(min_dists < 500).mean()*100:.1f}%)')
print(f'< 1000m: {(min_dists < 1000).sum()} ({(min_dists < 1000).mean()*100:.1f}%)')
print(f'< 2000m (collision): {(min_dists < 2000).sum()} ({(min_dists < 2000).mean()*100:.1f}%)')
print(f'< 5000m (warning): {(min_dists < 5000).sum()} ({(min_dists < 5000).mean()*100:.1f}%)')
