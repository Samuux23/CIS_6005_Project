# ============================================================================
# PERSONALITY DISTRIBUTION VISUALIZATION - DATA IMBALANCE ANALYSIS
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for better visualization
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def create_personality_distribution_plot(data, target_column='Personality'):
    """
    Create personality distribution visualization showing data imbalance
    Similar to the provided image with Extrovert vs Introvert distribution
    """
    
    print(f"\n{'='*60}")
    print("PERSONALITY DISTRIBUTION ANALYSIS (DATA IMBALANCE)")
    print(f"{'='*60}")
    
    # Get personality counts
    personality_counts = data[target_column].value_counts()
    total_samples = len(data)
    
    print(f"Total samples: {total_samples}")
    print(f"Personality distribution:")
    for personality, count in personality_counts.items():
        percentage = (count / total_samples) * 100
        print(f"  {personality}: {count:,} occurrences ({percentage:.1f}%)")
    
    # Calculate imbalance ratio
    max_count = personality_counts.max()
    min_count = personality_counts.min()
    imbalance_ratio = max_count / min_count
    
    print(f"\nData Imbalance Analysis:")
    print(f"  Most frequent class: {personality_counts.idxmax()} ({max_count:,} samples)")
    print(f"  Least frequent class: {personality_counts.idxmin()} ({min_count:,} samples)")
    print(f"  Imbalance ratio (max/min): {imbalance_ratio:.2f}")
    
    # Create the visualization similar to the image
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Main bar chart (similar to the image)
    bars = ax1.bar(personality_counts.index, personality_counts.values, 
                   color='lightblue', alpha=0.8, edgecolor='black', linewidth=1)
    
    # Add value labels on top of bars
    for bar, count in zip(bars, personality_counts.values):
        percentage = (count / total_samples) * 100
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{count:,}\n({percentage:.1f}%)',
                ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    ax1.set_title('Distribution of Personality Categories\n(Data Imbalance)', 
                  fontsize=14, fontweight='bold', pad=20)
    ax1.set_xlabel('Personality Type', fontsize=12)
    ax1.set_ylabel('Number of Occurrences', fontsize=12)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Set y-axis limits to accommodate labels
    ax1.set_ylim(0, max_count * 1.15)
    
    # Add imbalance indicator
    if imbalance_ratio > 2:
        ax1.text(0.5, 0.95, f'⚠️ SEVERE IMBALANCE\nRatio: {imbalance_ratio:.1f}:1', 
                transform=ax1.transAxes, ha='center', va='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="red", alpha=0.3),
                fontweight='bold', fontsize=10)
    elif imbalance_ratio > 1.5:
        ax1.text(0.5, 0.95, f'⚠️ MODERATE IMBALANCE\nRatio: {imbalance_ratio:.1f}:1', 
                transform=ax1.transAxes, ha='center', va='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="orange", alpha=0.3),
                fontweight='bold', fontsize=10)
    
    # Pie chart for percentage visualization
    colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
    wedges, texts, autotexts = ax2.pie(personality_counts.values, 
                                       labels=personality_counts.index,
                                       autopct='%1.1f%%',
                                       colors=colors[:len(personality_counts)],
                                       startangle=90,
                                       explode=[0.05] * len(personality_counts))
    
    ax2.set_title('Personality Distribution\n(Percentage)', 
                  fontsize=14, fontweight='bold', pad=20)
    
    # Enhance pie chart text
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(10)
    
    for text in texts:
        text.set_fontsize(12)
        text.set_fontweight('bold')
    
    plt.tight_layout()
    plt.show()
    
    # Create detailed statistics table
    print(f"\n{'='*60}")
    print("DETAILED STATISTICS")
    print(f"{'='*60}")
    
    stats_data = []
    for personality, count in personality_counts.items():
        percentage = (count / total_samples) * 100
        stats_data.append({
            'Personality Type': personality,
            'Count': count,
            'Percentage': f"{percentage:.1f}%",
            'Cumulative %': f"{(personality_counts[:personality_counts.index.get_loc(personality)+1].sum() / total_samples * 100):.1f}%"
        })
    
    stats_df = pd.DataFrame(stats_data)
    print(stats_df.to_string(index=False))
    
    # Additional insights
    print(f"\n{'='*60}")
    print("DATA IMBALANCE INSIGHTS")
    print(f"{'='*60}")
    
    print(f"1. Most Common: {personality_counts.idxmax()} ({personality_counts.max():,} samples)")
    print(f"2. Least Common: {personality_counts.idxmin()} ({personality_counts.min():,} samples)")
    print(f"3. Imbalance Ratio: {imbalance_ratio:.2f}:1")
    
    if imbalance_ratio > 3:
        print("4. ⚠️ SEVERE IMBALANCE - Consider advanced techniques:")
        print("   - SMOTE/ADASYN for oversampling")
        print("   - Class weights in models")
        print("   - Ensemble methods")
    elif imbalance_ratio > 2:
        print("4. ⚠️ MODERATE IMBALANCE - Consider:")
        print("   - SMOTE for balanced training")
        print("   - Stratified sampling")
        print("   - F1-score as evaluation metric")
    else:
        print("4. ✅ RELATIVELY BALANCED - Standard techniques should work well")
    
    # Create a summary visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create horizontal bar chart for better readability
    y_pos = np.arange(len(personality_counts))
    bars = ax.barh(y_pos, personality_counts.values, 
                   color=['lightcoral', 'lightblue', 'lightgreen', 'lightyellow'][:len(personality_counts)],
                   alpha=0.8, edgecolor='black', linewidth=1)
    
    # Add value labels
    for i, (bar, count) in enumerate(zip(bars, personality_counts.values)):
        percentage = (count / total_samples) * 100
        ax.text(bar.get_width() + bar.get_width()*0.01, bar.get_y() + bar.get_height()/2,
                f'{count:,} ({percentage:.1f}%)',
                va='center', fontweight='bold', fontsize=10)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(personality_counts.index)
    ax.set_xlabel('Number of Occurrences', fontsize=12)
    ax.set_title('Personality Distribution Summary', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    
    # Add imbalance ratio text
    ax.text(0.02, 0.98, f'Imbalance Ratio: {imbalance_ratio:.2f}:1', 
            transform=ax.transAxes, ha='left', va='top',
            bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
            fontweight='bold', fontsize=10)
    
    plt.tight_layout()
    plt.show()
    
    return personality_counts, imbalance_ratio

# Example usage with sample data (similar to the image)
def create_sample_personality_data():
    """
    Create sample data similar to the image (Extrovert: 13,699, Introvert: 4,825)
    """
    np.random.seed(42)
    
    # Create data similar to the image
    extrovert_count = 13699
    introvert_count = 4825
    
    # Create sample data
    extrovert_data = ['Extrovert'] * extrovert_count
    introvert_data = ['Introvert'] * introvert_count
    
    all_personalities = extrovert_data + introvert_data
    np.random.shuffle(all_personalities)  # Shuffle the data
    
    # Create DataFrame
    sample_data = pd.DataFrame({
        'Personality': all_personalities
    })
    
    return sample_data

# Main execution
if __name__ == "__main__":
    print("PERSONALITY DISTRIBUTION ANALYSIS")
    print("="*50)
    
    # Option 1: Use sample data (similar to the image)
    print("\n📊 Option 1: Sample data analysis (similar to the image)")
    sample_data = create_sample_personality_data()
    counts, ratio = create_personality_distribution_plot(sample_data, 'Personality')
    
    # Option 2: Use with your actual data
    print("\n" + "="*60)
    print("Option 2: Use with your actual personality data")
    print("="*60)
    
    print("To use with your actual data:")
    print("1. Load your data (e.g., train = pd.read_csv('train.csv'))")
    print("2. Call: create_personality_distribution_plot(train, 'Personality')")
    print("3. The function will analyze the distribution and show imbalance")
    
    # Example with actual data (uncomment if you have data loaded)
    # try:
    #     train = pd.read_csv('train.csv')
    #     counts, ratio = create_personality_distribution_plot(train, 'Personality')
    # except:
    #     print("⚠️ No actual data found. Use the sample data above or load your data first.")
    
    print("\n✅ Personality distribution analysis completed!")
    print("📊 The visualization shows the data imbalance between personality categories.")
    print("🔍 Use this information to decide on appropriate techniques for handling class imbalance.") 