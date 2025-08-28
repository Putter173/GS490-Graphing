import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
import seaborn as sns

# --- Load your CSV file ---
# Replace 'survey_results.csv' with your actual filename
df = pd.read_csv("survey_results.csv")

# Identify the ranking columns (all value columns except ID, Nationality, and Track)
ranking_cols = [col for col in df.columns if col not in ["ParticipantID", "Nationality", "Track"]]

# --- Cluster plot using PCA showing values and participants ---
# First, let's analyze value popularity (lower rank = higher priority)
value_popularity = df[ranking_cols].mean().sort_values()  # Lower mean = more valued
print("Most valued (lowest average rank):")
print(value_popularity.head(10))
print("\nLeast valued (highest average rank):")
print(value_popularity.tail(10))

# Create a biplot showing both participants and values
X = df[ranking_cols].values
pca = PCA(n_components=2)
coords = pca.fit_transform(X)

# Get the component loadings (how each value contributes to the PCs)
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)

plt.figure(figsize=(12,10))

# Plot participants colored by nationality and shaped by track
colors = {'Thai': 'blue'}  # Add more colors if you have more nationalities
markers = {'Project': 'o', 'Internship': 's', 'Research': '^'}

for nat in df["Nationality"].unique():
    for track in df["Track"].unique():
        subset = df[(df["Nationality"] == nat) & (df["Track"] == track)]
        if len(subset) > 0:
            idx = subset.index
            plt.scatter(coords[idx,0], coords[idx,1], 
                       c=colors.get(nat, 'gray'), 
                       marker=markers.get(track, 'o'),
                       label=f'{nat}-{track}', 
                       alpha=0.7, s=60)

# Plot value loadings as arrows (showing which direction each value points)
scale = 3  # Scale factor for arrows
for i, value in enumerate(ranking_cols):
    plt.arrow(0, 0, loadings[i,0]*scale, loadings[i,1]*scale, 
              head_width=0.1, head_length=0.1, fc='red', ec='red', alpha=0.7)
    # Add value labels
    plt.text(loadings[i,0]*scale*1.1, loadings[i,1]*scale*1.1, value, 
             fontsize=8, ha='center', va='center', 
             bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow', alpha=0.7))

plt.title("PCA Biplot: Participants and Values\n(Arrows show value directions, points show participants)")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Additional plot: Value popularity ranking
plt.figure(figsize=(12,8))
colors_popularity = ['green' if rank <= 10 else 'orange' if rank <= 15 else 'red' 
                    for rank in range(1, len(value_popularity)+1)]
bars = plt.bar(range(len(value_popularity)), value_popularity.values, color=colors_popularity, alpha=0.7)
plt.xticks(range(len(value_popularity)), value_popularity.index, rotation=45, ha='right')
plt.ylabel('Average Ranking (Lower = More Important)')
plt.title('Value Popularity Ranking\n(Green: Most valued, Orange: Moderately valued, Red: Least valued)')
plt.grid(True, alpha=0.3)

# Add value labels on bars
for i, (value, avg_rank) in enumerate(value_popularity.items()):
    plt.text(i, avg_rank + 0.2, f'{avg_rank:.1f}', ha='center', va='bottom', fontsize=8)

plt.tight_layout()
plt.show()

# --- Heatmap of average rankings by group (Nationality x Track) ---
group_means = df.groupby(["Nationality", "Track"])[ranking_cols].mean().T

plt.figure(figsize=(10,8))
sns.heatmap(group_means, cmap="viridis", annot=False, cbar_kws={'label': 'Average Rank'})
plt.title("Average Rankings per Value across Groups")
plt.ylabel("Values")
plt.xlabel("Group (Nationality, Track)")
plt.show()

# --- Heatmap including all participants (Track) ---
group_means_all = df.groupby(["Track"])[ranking_cols].mean().T

plt.figure(figsize=(10,8))
sns.heatmap(group_means_all, cmap="viridis", annot=False, cbar_kws={'label': 'Average Rank'})
plt.title("Average Rankings per Value across Academic Tracks (All Participants)")
plt.ylabel("Values")
plt.xlabel("Group (Track)")
plt.show()

# Create heatmap including all participants (grouped by Nationality)
group_means_nationality_all = df.groupby(["Nationality"])[ranking_cols].mean().T

plt.figure(figsize=(10,8))
sns.heatmap(group_means_nationality_all, cmap="viridis", annot=False, cbar_kws={'label': 'Average Rank'})
plt.title("Average Rankings per Value across Nationalities (All Participants)")
plt.ylabel("Values")
plt.xlabel("Group (Nationality)")
plt.show()

# Show overall value popularity with all participants
print("\n=== OVERALL VALUE ANALYSIS (ALL PARTICIPANTS) ===")
value_popularity_all = df[ranking_cols].mean().sort_values()

print("\nMost valued (all participants):")
print(value_popularity_all.head(5).round(2))
print("\nLeast valued (all participants):")
print(value_popularity_all.tail(5).round(2))

# --- Additional Heatmaps with Group Size Filtering (≥3 participants) ---

# Filter Track groups with at least 3 participants
track_counts = df.groupby(["Track"]).size()
valid_tracks = track_counts[track_counts >= 3].index
df_valid_tracks = df[df["Track"].isin(valid_tracks)]

print(f"\n=== GROUP SIZE FILTERING (ALL PARTICIPANTS) ===")
print(f"\nTrack group sizes:")
for track in df["Track"].unique():
    count = len(df[df["Track"] == track])
    status = "✓ Included" if count >= 3 else "✗ Excluded (< 3 participants)"
    print(f"  {track}: {count} participants {status}")

if len(df_valid_tracks) > 0:
    group_means_tracks_filtered = df_valid_tracks.groupby(["Track"])[ranking_cols].mean().T
    
    plt.figure(figsize=(10,8))
    sns.heatmap(group_means_tracks_filtered, cmap="viridis", annot=False, cbar_kws={'label': 'Average Rank'})
    plt.title("Average Rankings per Value across Academic Tracks\n(All Participants, Groups with ≥3 participants only)")
    plt.ylabel("Values")
    plt.xlabel("Group (Track)")
    plt.show()
else:
    print("No track groups have ≥3 participants")

# --- Cluster-based Undersampled Heatmap by Track (Equal Sample Sizes) ---
print(f"\n=== CLUSTER-BASED UNDERSAMPLING FOR TRACKS ===")

# Use the same valid tracks from above
if len(valid_tracks) == 0:
    print("No track groups have ≥3 participants for undersampling")
else:
    # Find the minimum group size among valid tracks
    track_counts_valid = track_counts[track_counts >= 3]
    min_track_size = track_counts_valid.min()
    print(f"Minimum track group size for undersampling: {min_track_size}")
    
    print(f"\nTrack group sizes before undersampling:")
    for track in valid_tracks:
        count = track_counts[track]
        print(f"  {track}: {count} participants")
    
    # Undersample each track to the minimum size using cluster-based sampling
    undersampled_track_data = []
    
    for track in valid_tracks:
        subset = df[df["Track"] == track]
        
        if len(subset) == min_track_size:
            # No undersampling needed
            undersampled_subset = subset
            print(f"  {track}: {len(subset)} → {len(undersampled_subset)} participants (no sampling needed)")
        else:
            # Use cluster-based undersampling to maintain diversity
            from sklearn.cluster import KMeans
            
            # Extract ranking data for clustering
            X_subset = subset[ranking_cols].values
            
            # Use k-means clustering to identify diverse ranking patterns
            n_clusters = min(min_track_size, len(subset))  # Number of clusters = target sample size
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(X_subset)
            
            # Select one representative from each cluster
            selected_indices = []
            for cluster_id in range(n_clusters):
                cluster_mask = cluster_labels == cluster_id
                cluster_indices = subset.index[cluster_mask]
                
                if len(cluster_indices) > 0:
                    # Find the participant closest to cluster center
                    cluster_center = kmeans.cluster_centers_[cluster_id]
                    cluster_data = X_subset[cluster_mask]
                    
                    # Calculate distances to cluster center
                    distances = np.linalg.norm(cluster_data - cluster_center, axis=1)
                    closest_idx = np.argmin(distances)
                    
                    # Get the actual dataframe index
                    selected_idx = cluster_indices[closest_idx]
                    selected_indices.append(selected_idx)
            
            # Create undersampled subset
            undersampled_subset = subset.loc[selected_indices]
            print(f"  {track}: {len(subset)} → {len(undersampled_subset)} participants (cluster-based sampling)")
        
        undersampled_track_data.append(undersampled_subset)
    
    # Combine all undersampled track data
    df_tracks_undersampled = pd.concat(undersampled_track_data, ignore_index=True)
    
    print(f"\nTotal participants after track undersampling: {len(df_tracks_undersampled)}")
    print(f"Participants per track: {min_track_size}")
    
    # Create heatmap with undersampled track data
    group_means_tracks_undersampled = df_tracks_undersampled.groupby(["Track"])[ranking_cols].mean().T
    
    plt.figure(figsize=(10,8))
    sns.heatmap(group_means_tracks_undersampled, cmap="viridis", annot=False, cbar_kws={'label': 'Average Rank'})
    plt.title(f"Average Rankings per Value across Academic Tracks\n(Cluster-based Undersampling to {min_track_size} participants per group)")
    plt.ylabel("Values")
    plt.xlabel("Group (Track)")
    plt.show()
    
    # Show comparison of track undersampled vs original averages
    print(f"\n=== TRACK UNDERSAMPLING COMPARISON ===")
    original_track_avg = df[ranking_cols].mean().sort_values()
    undersampled_track_avg = df_tracks_undersampled[ranking_cols].mean().sort_values()
    
    print("\nTop 5 Most Valued (Track Undersampled):")
    print(undersampled_track_avg.head(5).round(2))
    print("\nTop 5 Most Valued (Original):")
    print(original_track_avg.head(5).round(2))
    
    # Show ranking differences due to track undersampling
    print(f"\n=== RANKING CHANGES DUE TO TRACK UNDERSAMPLING ===")
    track_rank_diff = undersampled_track_avg.rank() - original_track_avg.rank()
    track_significant_changes = track_rank_diff[abs(track_rank_diff) >= 2].sort_values()
    
    if len(track_significant_changes) > 0:
        print("Values with significant ranking changes (≥2 positions):")
        for value, change in track_significant_changes.items():
            direction = "↑" if change > 0 else "↓"
            print(f"  {value}: {direction} {abs(change):.0f} positions")
    else:
        print("No significant ranking changes (≥2 positions) due to track undersampling")

# Filter Nationality groups with at least 3 participants
nationality_counts = df.groupby(["Nationality"]).size()
valid_nationalities = nationality_counts[nationality_counts >= 3].index
df_valid_nationalities = df[df["Nationality"].isin(valid_nationalities)]

print(f"\nNationality group sizes:")
for nationality in df["Nationality"].unique():
    count = len(df[df["Nationality"] == nationality])
    status = "✓ Included" if count >= 3 else "✗ Excluded (< 3 participants)"
    print(f"  {nationality}: {count} participants {status}")

if len(df_valid_nationalities) > 0:
    group_means_nationalities_filtered = df_valid_nationalities.groupby(["Nationality"])[ranking_cols].mean().T
    
    plt.figure(figsize=(10,8))
    sns.heatmap(group_means_nationalities_filtered, cmap="viridis", annot=False, cbar_kws={'label': 'Average Rank'})
    plt.title("Average Rankings per Value across Nationalities\n(All Participants, Groups with ≥3 participants only)")
    plt.ylabel("Values")
    plt.xlabel("Group (Nationality)")
    plt.show()
else:
    print("No nationality groups have ≥3 participants")

# --- Cluster-based Undersampled Heatmap by Nationality (Equal Sample Sizes) ---
print(f"\n=== CLUSTER-BASED UNDERSAMPLING ANALYSIS (ALL PARTICIPANTS) ===")

# First, filter nationalities with at least 3 participants
nationality_counts = df.groupby(["Nationality"]).size()
valid_nationalities = nationality_counts[nationality_counts >= 3]

if len(valid_nationalities) == 0:
    print("No nationality groups have ≥3 participants")
else:
    # Find the minimum group size among valid nationalities
    min_group_size = valid_nationalities.min()
    print(f"Minimum group size for undersampling: {min_group_size}")
    
    print(f"\nNationality group sizes before undersampling:")
    for nationality in valid_nationalities.index:
        count = nationality_counts[nationality]
        print(f"  {nationality}: {count} participants")
    
    # Undersample each nationality to the minimum size using cluster-based sampling
    undersampled_data = []
    
    for nationality in valid_nationalities.index:
        subset = df[df["Nationality"] == nationality]
        
        if len(subset) == min_group_size:
            # No undersampling needed
            undersampled_subset = subset
            print(f"  {nationality}: {len(subset)} → {len(undersampled_subset)} participants (no sampling needed)")
        else:
            # Use cluster-based undersampling to maintain diversity
            from sklearn.cluster import KMeans
            
            # Extract ranking data for clustering
            X_subset = subset[ranking_cols].values
            
            # Use k-means clustering to identify diverse ranking patterns
            n_clusters = min(min_group_size, len(subset))  # Number of clusters = target sample size
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(X_subset)
            
            # Select one representative from each cluster
            selected_indices = []
            for cluster_id in range(n_clusters):
                cluster_mask = cluster_labels == cluster_id
                cluster_indices = subset.index[cluster_mask]
                
                if len(cluster_indices) > 0:
                    # Find the participant closest to cluster center
                    cluster_center = kmeans.cluster_centers_[cluster_id]
                    cluster_data = X_subset[cluster_mask]
                    
                    # Calculate distances to cluster center
                    distances = np.linalg.norm(cluster_data - cluster_center, axis=1)
                    closest_idx = np.argmin(distances)
                    
                    # Get the actual dataframe index
                    selected_idx = cluster_indices[closest_idx]
                    selected_indices.append(selected_idx)
            
            # Create undersampled subset
            undersampled_subset = subset.loc[selected_indices]
            print(f"  {nationality}: {len(subset)} → {len(undersampled_subset)} participants (cluster-based sampling)")
        
        undersampled_data.append(undersampled_subset)
    
    # Combine all undersampled data
    df_undersampled = pd.concat(undersampled_data, ignore_index=True)
    
    print(f"\nTotal participants after undersampling: {len(df_undersampled)}")
    print(f"Participants per nationality: {min_group_size}")
    
    # Create heatmap with undersampled data
    group_means_undersampled = df_undersampled.groupby(["Nationality"])[ranking_cols].mean().T
    
    plt.figure(figsize=(10,8))
    sns.heatmap(group_means_undersampled, cmap="viridis", annot=False, cbar_kws={'label': 'Average Rank'})
    plt.title(f"Average Rankings per Value across Nationalities\n(Cluster-based Undersampling to {min_group_size} participants per group, All Participants)")
    plt.ylabel("Values")
    plt.xlabel("Group (Nationality)")
    plt.show()
    
    # Calculate overall average from undersampled data (equal weight per nationality)
    overall_undersampled_avg = df_undersampled[ranking_cols].mean().sort_values()
    
    # Show comparison of undersampled vs original averages
    print(f"\n=== CLUSTER-BASED UNDERSAMPLED vs ORIGINAL COMPARISON ===")
    original_avg = df[ranking_cols].mean().sort_values()
    
    print("\nTop 5 Most Valued (Cluster-based Undersampled):")
    print(overall_undersampled_avg.head(5).round(2))
    print("\nTop 5 Most Valued (Original):")
    print(original_avg.head(5).round(2))
    
    print("\nTop 5 Least Valued (Cluster-based Undersampled):")
    print(overall_undersampled_avg.tail(5).round(2))
    print("\nTop 5 Least Valued (Original):")
    print(original_avg.tail(5).round(2))
    
    # Show ranking differences
    print(f"\n=== RANKING CHANGES DUE TO CLUSTER-BASED UNDERSAMPLING ===")
    rank_diff = overall_undersampled_avg.rank() - original_avg.rank()
    significant_changes = rank_diff[abs(rank_diff) >= 2].sort_values()
    
    if len(significant_changes) > 0:
        print("Values with significant ranking changes (≥2 positions):")
        for value, change in significant_changes.items():
            direction = "↑" if change > 0 else "↓"
            print(f"  {value}: {direction} {abs(change):.0f} positions")
    else:
        print("No significant ranking changes (≥2 positions) due to cluster-based undersampling")
