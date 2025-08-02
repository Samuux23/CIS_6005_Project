# ============================================================================
# COMPLETE DATA IMBALANCE ANALYSIS & BALANCING COMPARISON
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import RandomOverSampler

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
    ordered_labels = ['Extrovert', 'Introvert']
    counts = counts.reindex(ordered_labels, fill_value=0)
    percentages = percentages.reindex(ordered_labels, fill_value=0)

    # Calculate imbalance ratio
    if 'Extrovert' in counts and 'Introvert' in counts and counts['Introvert'] > 0:
        imbalance_ratio = counts['Extrovert'] / counts['Introvert']
    else:
        imbalance_ratio = np.inf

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
    ax = sns.barplot(x=counts.index, y=counts.values, palette=['skyblue', 'skyblue'])
    
    plt.title('Distribution of Personality Categories (Data Imbalance)', fontsize=14)
    plt.xlabel('Personality Type', fontsize=12)
    plt.ylabel('Number of Occurrences', fontsize=12)
    plt.ylim(0, counts.max() * 1.15)

    # Add counts and percentages on top of the bars
    for i, p in enumerate(ax.patches):
        height = p.get_height()
        ax.text(p.get_x() + p.get_width() / 2., 
                height + (counts.max() * 0.03),
                f'{int(height)}\n({percentages.iloc[i]:.1f}%)', 
                ha="center", va='center', fontsize=10, color='black')
    
    plt.tight_layout()
    plt.show()

    # --- 2. Pie Chart (Percentage Breakdown) ---
    plt.figure(figsize=(7, 7))
    plt.pie(percentages, labels=percentages.index, autopct='%1.1f%%', startangle=90, colors=['skyblue', 'lightcoral'])
    plt.title('Percentage Distribution of Personality Categories', fontsize=14)
    plt.axis('equal')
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
    plt.ylabel('')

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
    
    return counts, percentages, imbalance_ratio

def plot_data_balancing_comparison():
    """
    Generates a comparison histogram showing original (imbalanced) and
    balanced personality class distributions with percentages
    """

    # Data from the image
    original_data = {
        'Personality': ['Extrovert', 'Introvert'],
        'Original_Count': [13699, 4825]
    }
    df_original = pd.DataFrame(original_data)
    df_original['Original_Percentage'] = (df_original['Original_Count'] / df_original['Original_Count'].sum()) * 100

    balanced_data = {
        'Personality': ['Extrovert', 'Introvert'],
        'Balanced_Count': [13699, 13699]
    }
    df_balanced = pd.DataFrame(balanced_data)
    df_balanced['Balanced_Percentage'] = (df_balanced['Balanced_Count'] / df_balanced['Balanced_Count'].sum()) * 100

    # Set up the plot
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    fig.suptitle('Distribution of Personality Categories: Original vs. Balanced', fontsize=16)

    # --- Plot Original (Imbalanced) Distribution ---
    sns.barplot(x='Personality', y='Original_Count', data=df_original, ax=axes[0], palette=['skyblue', 'lightcoral'])
    axes[0].set_title('Original Distribution', fontsize=14)
    axes[0].set_ylabel('Number of Occurrences', fontsize=12)
    axes[0].set_xlabel('Personality Type', fontsize=12)
    axes[0].tick_params(axis='x', rotation=0)
    axes[0].set_ylim(0, 14500)

    # Add counts and percentages on top of bars for original
    for index, row in df_original.iterrows():
        axes[0].text(index, row['Original_Count'] + 200,
                     f"{row['Original_Count']}\n({row['Original_Percentage']:.1f}%)",
                     color='black', ha="center", va='bottom', fontsize=10)

    # --- Plot Balanced Distribution ---
    sns.barplot(x='Personality', y='Balanced_Count', data=df_balanced, ax=axes[1], palette=['lightgreen', 'lightgreen'])
    axes[1].set_title('Balanced Distribution (After RandomOverSampler)', fontsize=14)
    axes[1].set_ylabel('')
    axes[1].set_xlabel('Personality Type', fontsize=12)
    axes[1].tick_params(axis='x', rotation=0)
    axes[1].set_ylim(0, 14500)

    # Add counts and percentages on top of bars for balanced
    for index, row in df_balanced.iterrows():
        axes[1].text(index, row['Balanced_Count'] + 200,
                     f"{row['Balanced_Count']}\n({row['Balanced_Percentage']:.1f}%)",
                     color='black', ha="center", va='bottom', fontsize=10)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # Print summary statistics
    print("\n--- Summary Statistics ---")
    print(f"Original dataset size: {df_original['Original_Count'].sum()}")
    print(f"Balanced dataset size: {df_balanced['Balanced_Count'].sum()}")
    original_imbalance_ratio = df_original['Original_Count'].max() / df_original['Original_Count'].min()
    print(f"Original imbalance ratio: {original_imbalance_ratio:.2f}")
    print(f"Balanced imbalance ratio: {df_balanced['Balanced_Count'].max() / df_balanced['Balanced_Count'].min():.2f}")
    print("Balancing technique: RandomOverSampler")

def create_balanced_data_visualization():
    """
    Create the specific visualization showing balanced data distribution
    similar to the image with equal bars and 50% each
    """
    
    # Create balanced data
    balanced_counts = pd.Series({'Extrovert': 13699, 'Introvert': 13699})
    balanced_percentages = pd.Series({'Extrovert': 50.0, 'Introvert': 50.0})
    
    # Create the balanced distribution plot
    plt.figure(figsize=(8, 6))
    ax = sns.barplot(x=balanced_counts.index, y=balanced_counts.values, palette=['lightgreen', 'lightgreen'])
    
    plt.title('Distribution of Personality Categories (After Balancing)', fontsize=14, fontweight='bold')
    plt.xlabel('Personality Type', fontsize=12)
    plt.ylabel('Number of Occurrences', fontsize=12)
    plt.ylim(0, 14500)
    
    # Add counts and percentages on top of bars
    for i, p in enumerate(ax.patches):
        height = p.get_height()
        ax.text(p.get_x() + p.get_width() / 2., 
                height + 200,
                f'{int(height)}\n({balanced_percentages.iloc[i]:.1f}%)', 
                ha="center", va='center', fontsize=10, color='black', fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    # Print detailed statistics
    print("\n" + "="*60)
    print("BALANCED CLASS DISTRIBUTION")
    print("="*60)
    print(f"Class 0 (Extrovert): {balanced_counts['Extrovert']} instances ({balanced_percentages['Extrovert']:.1f}%)")
    print(f"Class 1 (Introvert): {balanced_counts['Introvert']} instances ({balanced_percentages['Introvert']:.1f}%)")
    print(f"Balanced Imbalance Ratio (max/min): {balanced_counts.max() / balanced_counts.min():.2f}")
    
    # Create comparison table
    print("\n" + "="*60)
    print("COMPARISON TABLE")
    print("="*60)
    
    comparison_data = {
        'Personality': ['Extrovert', 'Introvert'],
        'Original_Count': [13699, 4825],
        'Original_Percentage': [73.95, 26.05],
        'Balanced_Count': [13699, 13699],
        'Balanced_Percentage': [50.0, 50.0]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    print(comparison_df.to_string(index=False))
    
    # Summary statistics
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    print(f"Original dataset size: {sum(comparison_data['Original_Count'])}")
    print(f"Balanced dataset size: {sum(comparison_data['Balanced_Count'])}")
    print(f"Original imbalance ratio: {comparison_data['Original_Count'][0] / comparison_data['Original_Count'][1]:.2f}")
    print(f"Balanced imbalance ratio: {comparison_data['Balanced_Count'][0] / comparison_data['Balanced_Count'][1]:.2f}")
    print("Balancing technique: RandomOverSampler")

def apply_balancing_techniques(data, target_column='Personality'):
    """
    Apply different balancing techniques and show results
    """
    print(f"\n{'='*60}")
    print("APPLYING DATA BALANCING TECHNIQUES")
    print(f"{'='*60}")
    
    # Prepare data for balancing
    X = data.drop(target_column, axis=1) if target_column in data.columns else data
    y = data[target_column]
    
    # Show original distribution
    print("\n--- Original Distribution ---")
    original_counts = y.value_counts()
    original_percentages = y.value_counts(normalize=True) * 100
    for personality, count in original_counts.items():
        percentage = original_percentages[personality]
        print(f"{personality}: {count} ({percentage:.2f}%)")
    
    # Apply RandomOverSampler
    print("\n--- Applying RandomOverSampler ---")
    ros = RandomOverSampler(random_state=42)
    X_ros, y_ros = ros.fit_resample(X, y)
    
    balanced_counts = y_ros.value_counts()
    balanced_percentages = y_ros.value_counts(normalize=True) * 100
    
    print("After RandomOverSampler:")
    for personality, count in balanced_counts.items():
        percentage = balanced_percentages[personality]
        print(f"{personality}: {count} ({percentage:.2f}%)")
    
    # Create balanced data visualization
    balanced_data = pd.DataFrame({target_column: y_ros})
    create_balanced_data_visualization()
    
    return X_ros, y_ros, balanced_counts, balanced_percentages

# Main execution
if __name__ == "__main__":
    print("COMPLETE DATA IMBALANCE ANALYSIS & BALANCING COMPARISON")
    print("="*60)
    
    # Create sample data
    data_extrovert = ['Extrovert'] * 13699
    data_introvert = ['Introvert'] * 4825
    
    dummy_data = pd.DataFrame({
        'Personality': data_extrovert + data_introvert
    })
    
    # Shuffle the data to make it more realistic
    dummy_data = dummy_data.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Option 1: Data Imbalance Analysis
    print("\n📊 Option 1: Data Imbalance Analysis")
    counts, percentages, ratio = analyze_data_imbalance(dummy_data, 'Personality')
    
    # Option 2: Comparison visualization (Original vs Balanced)
    print("\n📊 Option 2: Comparison visualization (Original vs Balanced)")
    plot_data_balancing_comparison()
    
    # Option 3: Balanced data visualization
    print("\n📊 Option 3: Balanced data visualization")
    create_balanced_data_visualization()
    
    # Option 4: Apply balancing to actual data
    print("\n📊 Option 4: Apply balancing techniques to your data")
    print("To use with your actual data:")
    print("1. Load your data (e.g., train = pd.read_csv('train.csv'))")
    print("2. Call: apply_balancing_techniques(train, 'Personality')")
    print("3. The function will show before/after comparison")
    
    # Example with sample data
    print("\n📊 Example with sample data:")
    sample_data = pd.DataFrame({
        'Personality': ['Extrovert'] * 13699 + ['Introvert'] * 4825,
        'Feature1': np.random.randn(13699 + 4825),
        'Feature2': np.random.randn(13699 + 4825)
    })
    
    X_balanced, y_balanced, counts, percentages = apply_balancing_techniques(sample_data, 'Personality')
    
    print("\n✅ Complete data imbalance analysis completed!")
    print("📊 The visualizations show both imbalanced and balanced data distributions.")
    print("🔍 RandomOverSampler successfully balanced the classes to 50% each.") 