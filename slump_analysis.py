import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, entropy
from statsbombpy import sb
from mplsoccer import Pitch

def get_player_events(competition_id, season_id, team_name, player_name):
    """Fetch all on-ball events (passes, shots, carries) for a player in a given competition."""
    matches = sb.matches(competition_id=competition_id, season_id=season_id)
    team_matches = matches[
        (matches['home_team'] == team_name) | (matches['away_team'] == team_name)
    ]['match_id'].tolist()
    
    events_list = []
    for m_id in team_matches:
        df = sb.events(match_id=m_id)
        player_df = df[df['player'] == player_name]
        events_list.append(player_df)
        
    all_events = pd.concat(events_list, ignore_index=True)
    # Filter events with valid spatial coordinates
    valid_events = all_events[all_events['location'].notna()].copy()
    valid_events['x'] = valid_events['location'].apply(lambda loc: loc[0])
    valid_events['y'] = valid_events['location'].apply(lambda loc: loc[1])
    return valid_events

def compute_spatial_kl_divergence(df_peak, df_slump, grid_size=(24, 16)):
    """
    Compute Kullback-Leibler (KL) Divergence D_KL(P || Q) between 
    peak-form spatial distribution P(x,y) and slump-period Q(x,y).
    """
    # Discretize the 120x80 StatsBomb pitch into a 2D probability grid
    x_bins = np.linspace(0, 120, grid_size[0] + 1)
    y_bins = np.linspace(0, 80, grid_size[1] + 1)
    
    H_peak, _, _ = np.histogram2d(df_peak['x'], df_peak['y'], bins=[x_bins, y_bins])
    H_slump, _, _ = np.histogram2d(df_slump['x'], df_slump['y'], bins=[x_bins, y_bins])
    
    # Add small Laplace smoothing epsilon to avoid division by zero
    eps = 1e-6
    P = (H_peak + eps) / np.sum(H_peak + eps)
    Q = (H_slump + eps) / np.sum(H_slump + eps)
    
    kl_div = entropy(P.flatten(), Q.flatten())
    return kl_div

def analyze_and_plot():
    player = "Antoine Griezmann"
    print(f"Fetching StatsBomb open data for {player}...")
    
    # 1. Peak Form: FIFA World Cup 2018 (comp_id=43, season_id=3)
    df_peak = get_player_events(43, 3, "France", player)
    
    # 2. Tactical Misalignment / Slump: La Liga 2020/21 at Barcelona (comp_id=11, season_id=90)
    df_slump = get_player_events(11, 90, "Barcelona", player)
    
    # Mathematical Metrics
    kl_score = compute_spatial_kl_divergence(df_peak, df_slump)
    
    peak_shots = df_peak[df_peak['type'] == 'Shot']
    slump_shots = df_slump[df_slump['type'] == 'Shot']
    
    peak_xg_per_shot = peak_shots['shot_statsbomb_xg'].mean()
    slump_xg_per_shot = slump_shots['shot_statsbomb_xg'].mean()
    
    print("\n--- MATHEMATICAL DIAGNOSTIC SUMMARY ---")
    print(f"Spatial KL-Divergence D_KL(Peak || Slump): {kl_score:.4f} nats")
    print(f"Peak Mean Position (x, y): ({df_peak['x'].mean():.1f}, {df_peak['y'].mean():.1f})")
    print(f"Slump Mean Position (x, y): ({df_slump['x'].mean():.1f}, {df_slump['y'].mean():.1f})")
    print(f"Peak Shot Quality (Mean xG/Shot): {peak_xg_per_shot:.3f}")
    print(f"Slump Shot Quality (Mean xG/Shot): {slump_xg_per_shot:.3f}")
    
    # 3. Visualization: Side-by-Side 2D Kernel Density Estimation (KDE)
    pitch = Pitch(pitch_type='statsbomb', line_zorder=2, pitch_color='#1b1e2b', line_color='#c7d5cc')
    fig, axs = pitch.grid(nrows=1, ncols=2, figheight=6.5, endnote_height=0.03, axis=False)
    fig.set_facecolor('#1b1e2b')
    
    # Plot Peak Form KDE
    pitch.kdeplot(
        df_peak['x'], df_peak['y'], ax=axs['pitch'][0],
        fill=True, levels=100, thresh=0.05, cmap='magma', alpha=0.85
    )
    axs['pitch'][0].scatter(df_peak['x'].mean(), df_peak['y'].mean(), color='#00ffcc', s=150, edgecolor='black', zorder=5)
    axs['pitch'][0].set_title("Peak Tactical Role: France (WC 2018)\nCentral Shadow Striker Freedom", color='white', fontsize=12, fontweight='bold')
    
    # Plot Slump Form KDE
    pitch.kdeplot(
        df_slump['x'], df_slump['y'], ax=axs['pitch'][1],
        fill=True, levels=100, thresh=0.05, cmap='magma', alpha=0.85
    )
    axs['pitch'][1].scatter(df_slump['x'].mean(), df_slump['y'].mean(), color='#00ffcc', s=150, edgecolor='black', zorder=5)
    axs['pitch'][1].set_title("Tactical Misalignment: Barcelona (2020/21)\nPushed Wide & Deeper Away from Box", color='white', fontsize=12, fontweight='bold')
    
    fig.suptitle(
        f"Decoupling Tactical Misalignment: {player} Spatial Drift\n"
        f"KL-Divergence: {kl_score:.3f} nats | Mean xG/Shot: {peak_xg_per_shot:.2f} (Peak) vs {slump_xg_per_shot:.2f} (Slump)",
        color='white', fontsize=14, fontweight='bold', y=0.98
    )
    
    plt.savefig("griezmann_spatial_shift.png", dpi=300, bbox_inches='tight')
    print("\nSaved visualization to 'griezmann_spatial_shift.png'")

if __name__ == "__main__":
    analyze_and_plot()
