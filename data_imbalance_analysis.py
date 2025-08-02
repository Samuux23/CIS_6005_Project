# ============================================================================
# DATA IMBALANCE ANALYSIS - PERSONALITY DISTRIBUTION WITH PERCENTAGES
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for better visualization
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def analyze_data_imbalance(data, target_column='Personality'):
    """
    Analyze data imbalance and create histogram with percentages
    Similar to the provided image with Extrovert vs Introvert distribution
    """
    
    print(f"\n{'='*60}")
    print("DATA IMBALANCE ANALYSIS - PERSONALITY DISTRIBUTION")
    print(f"{'='*60}")
    
    # Calculate value counts and percentages
    counts = data[target_column].value_counts()
    percentages = data[target_column].value_counts(normalize=True) * 100

    # Ensure 'Extrovert' and 'Introvert' are in the correct order if they exist
    # If not, the order will be determined by value_counts default (descending)
    # We can explicitly reindex if needed for consistent plotting
    ordered_labels = ['Extrovert', 'Introvert']
    counts = counts.reindex(ordered_labels, fill_value=0)
    percentages = percentages.reindex(ordered_labels, fill_value=0)

    # Calculate imbalance ratio
    if 'Extrovert' in counts and 'Introvert' in counts and counts['Introvert'] > 0:
        imbalance_ratio = counts['Extrovert'] / counts['Introvert']
    else:
        imbalance_ratio = np.inf # Handle division by zero if Introvert count is 0

    print(f"\n--- Distribution Summary for '{target_column}' ---")
    print(f"Total instances: {len(data)}")
    print(f"Extrovert: {counts.get('Extrovert', 0)} ({percentages.get('Extrovert', 0):.2f}%)")
    print(f"Introvert: {counts.get('Introvert', 0)} ({percentages.get('Introvert', 0):.2f}%)")
    if imbalance_ratio != np.inf:
        print(f"Imbalance Ratio (Extrovert : Introvert): {imbalance_ratio:.2f} : 1")
        print(f"Extroverts are approximately {imbalance_ratio:.2f} times more frequent than Introverts.")
    else:
        print("Imbalance Ratio: Infinite (No Introvert instances found or Introvert count is zero).")
    print("-" * 60)

    # --- 1. Bar Chart (Main Visualization - similar to image) ---
    plt.figure(figsize=(8, 6))
    ax = sns.barplot(x=counts.index, y=counts.values, palette=['skyblue', 'skyblue']) # Use consistent color
    
    plt.title('Distribution of Personality Categories (Data Imbalance)', fontsize=14)
    plt.xlabel('Personality Type', fontsize=12)
    plt.ylabel('Number of Occurrences', fontsize=12)
    plt.ylim(0, counts.max() * 1.15) # Adjust y-limit to make space for labels

    # Add counts and percentages on top of the bars
    for i, p in enumerate(ax.patches):
        height = p.get_height()
        ax.text(p.get_x() + p.get_width() / 2., 
                height + (counts.max() * 0.03), # Position text slightly above bar
                f'{int(height)}\n({percentages.iloc[i]:.1f}%)', 
                ha="center", va='center', fontsize=10, color='black')
    
    plt.tight_layout()
    plt.show()

    # --- 2. Pie Chart (Percentage Breakdown) ---
    plt.figure(figsize=(7, 7))
    plt.pie(percentages, labels=percentages.index, autopct='%1.1f%%', startangle=90, colors=['skyblue', 'lightcoral'])
    plt.title('Percentage Distribution of Personality Categories', fontsize=14)
    plt.axis('equal') # Equal aspect ratio ensures that pie is drawn as a circle.
    plt.tight_layout()
    plt.show()

    # --- 3. Summary Chart (Horizontal Bar with Imbalance Ratio) ---
    plt.figure(figsize=(10, 4))
    summary_df = pd.DataFrame({
        'Category': counts.index,
        'Count': counts.values,
        'Percentage': percentages.values
    })
    ax_summary = sns.barplot(x='Count', y='Category', data=summary_df, palette=['skyblue', 'skyblue'])
    plt.title('Personality Category Counts and Imbalance', fontsize=14)
    plt.xlabel('Number of Occurrences', fontsize=12)
    plt.ylabel('') # No y-label needed as categories are labels

    for index, row in summary_df.iterrows():
        ax_summary.text(row['Count'] + (summary_df['Count'].max() * 0.02), 
                        index, 
                        f"{int(row['Count'])} ({row['Percentage']:.1f}%)", 
                        color='black', ha="left", va='center', fontsize=10)
    
    if imbalance_ratio != np.inf:
        plt.text(0.05, 0.95, f'Imbalance Ratio: {imbalance_ratio:.2f}:1', 
                 transform=ax_summary.transAxes, fontsize=12, 
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", lw=0.5, alpha=0.8))

    plt.tight_layout()
    plt.show()

    print(f"\n{'='*60}")
    print(f"END OF DATA IMBALANCE ANALYSIS")
    print(f"{'='*60}\n")

# Example Usage (assuming 'train' DataFrame and 'Personality' column exist):
# If you have your 'train' DataFrame loaded, you can call:
# analyze_data_imbalance(train, 'Personality')

# To make this code runnable independently for demonstration,
# let's create a dummy DataFrame similar to the image data:
if __name__ == '__main__':
    # Create a dummy DataFrame that mimics the imbalance shown in the image
    data_extrovert = ['Extrovert'] * 13699
    data_introvert = ['Introvert'] * 4825
    
    dummy_data = pd.DataFrame({
        'Personality': data_extrovert + data_introvert
    })
    
    # Shuffle the data to make it more realistic (optional)
    dummy_data = dummy_data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print("Running demonstration with dummy data...")
    analyze_data_imbalance(dummy_data, 'Personality')
    print("Demonstration complete.") 