# ============================================================================
# OUTLIER REMOVAL FOR PERSONALITY CLASSIFICATION DATA
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for better visualization
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def create_outlier_removal_visualization(data, column_name='Time_spent_Alone'):
    """
    Create outlier removal visualization similar to the provided image
    for any numerical column in your personality dataset
    """
    
    print(f"\n{'='*60}")
    print(f"OUTLIER REMOVAL ANALYSIS FOR: {column_name}")
    print(f"{'='*60}")
    
    # Extract the column data
    column_data = data[column_name].dropna()
    
    print(f"Original data shape: {column_data.shape}")
    print(f"Mean: {column_data.mean():.3f}")
    print(f"Std: {column_data.std():.3f}")
    print(f"Min: {column_data.min():.3f}")
    print(f"Max: {column_data.max():.3f}")
    
    # Calculate IQR for outlier removal
    Q1 = column_data.quantile(0.25)
    Q3 = column_data.quantile(0.75)
    IQR = Q3 - Q1
    
    print(f"\nIQR Statistics:")
    print(f"Q1: {Q1:.3f}")
    print(f"Q3: {Q3:.3f}")
    print(f"IQR: {IQR:.3f}")
    print(f"Lower bound: {Q1 - 1.5 * IQR:.3f}")
    print(f"Upper bound: {Q3 + 1.5 * IQR:.3f}")
    
    # Remove outliers using IQR method
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    cleaned_data = column_data[(column_data >= lower_bound) & (column_data <= upper_bound)]
    
    print(f"\nAfter outlier removal:")
    print(f"Cleaned data shape: {cleaned_data.shape}")
    print(f"Outliers removed: {len(column_data) - len(cleaned_data)}")
    print(f"Mean: {cleaned_data.mean():.3f}")
    print(f"Std: {cleaned_data.std():.3f}")
    print(f"Min: {cleaned_data.min():.3f}")
    print(f"Max: {cleaned_data.max():.3f}")
    
    # Create the box plot comparison similar to the image
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
    
    # Define colors similar to the image
    color_before = 'skyblue'
    color_after = 'lightcoral'
    
    # Box plot styling
    flierprops_before = dict(marker='o', markerfacecolor='black', markersize=4, 
                            linestyle='none', alpha=0.7)
    flierprops_after = dict(marker='o', markerfacecolor='black', markersize=4, 
                           linestyle='none', alpha=0.7)
    
    # Before outlier removal
    sns.boxplot(x=column_data, ax=ax1, color=color_before, 
                width=0.6, flierprops=flierprops_before)
    ax1.set_title(f'Box Plot of {column_name}', fontsize=12, fontweight='bold')
    ax1.set_xlabel(column_name)
    ax1.set_ylabel('Value')
    ax1.grid(True, alpha=0.3)
    
    # After outlier removal
    sns.boxplot(x=cleaned_data, ax=ax2, color=color_after, 
                width=0.6, flierprops=flierprops_after)
    ax2.set_title(f'Box Plot of {column_name}\nAfter Removing Outliers', 
                  fontsize=12, fontweight='bold')
    ax2.set_xlabel(column_name)
    ax2.set_ylabel('Value')
    ax2.grid(True, alpha=0.3)
    
    # Set consistent y-axis limits for better comparison
    y_min = min(column_data.min(), cleaned_data.min()) - 0.2
    y_max = max(column_data.max(), cleaned_data.max()) + 0.2
    
    ax1.set_ylim(y_min, y_max)
    ax2.set_ylim(y_min, y_max)
    
    # Add overall title
    fig.suptitle(f'Removing Outliers - {column_name}', fontsize=16, fontweight='bold', y=1.02)
    
    # Adjust layout
    plt.tight_layout()
    
    # Show the plot
    plt.show()
    
    # Print detailed statistics for comparison
    print(f"\n{'='*60}")
    print("DETAILED COMPARISON STATISTICS")
    print(f"{'='*60}")
    
    print(f"\nBEFORE OUTLIER REMOVAL:")
    print(f"Sample size: {len(column_data)}")
    print(f"Mean: {column_data.mean():.3f}")
    print(f"Median: {column_data.median():.3f}")
    print(f"Std: {column_data.std():.3f}")
    print(f"Q1: {column_data.quantile(0.25):.3f}")
    print(f"Q3: {column_data.quantile(0.75):.3f}")
    print(f"Min: {column_data.min():.3f}")
    print(f"Max: {column_data.max():.3f}")
    
    print(f"\nAFTER OUTLIER REMOVAL:")
    print(f"Sample size: {len(cleaned_data)}")
    print(f"Mean: {cleaned_data.mean():.3f}")
    print(f"Median: {cleaned_data.median():.3f}")
    print(f"Std: {cleaned_data.std():.3f}")
    print(f"Q1: {cleaned_data.quantile(0.25):.3f}")
    print(f"Q3: {cleaned_data.quantile(0.75):.3f}")
    print(f"Min: {cleaned_data.min():.3f}")
    print(f"Max: {cleaned_data.max():.3f}")
    
    print(f"\nOUTLIERS REMOVED: {len(column_data) - len(cleaned_data)}")
    print(f"PERCENTAGE REMOVED: {((len(column_data) - len(cleaned_data)) / len(column_data) * 100):.2f}%")
    
    # Additional visualization: Distribution comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Histogram before
    ax1.hist(column_data, bins=30, alpha=0.7, color=color_before, edgecolor='black')
    ax1.set_title(f'Distribution Before Outlier Removal')
    ax1.set_xlabel(column_name)
    ax1.set_ylabel('Frequency')
    ax1.grid(True, alpha=0.3)
    
    # Histogram after
    ax2.hist(cleaned_data, bins=30, alpha=0.7, color=color_after, edgecolor='black')
    ax2.set_title(f'Distribution After Outlier Removal')
    ax2.set_xlabel(column_name)
    ax2.set_ylabel('Frequency')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return cleaned_data, column_data

def integrate_with_personality_pipeline():
    """
    Function to integrate outlier removal with your personality classification pipeline
    """
    
    # Load your data (replace with your actual data loading)
    try:
        # If you have the data already loaded
        train = pd.read_csv('train.csv')
        print("✅ Data loaded successfully")
    except:
        print("⚠️ Please load your data first or modify this function")
        return
    
    # Get numerical columns
    numerical_columns = train.select_dtypes(include=[np.number]).columns
    numerical_columns = [col for col in numerical_columns if col not in ['id']]
    
    print(f"\n📊 Analyzing {len(numerical_columns)} numerical columns for outliers:")
    print(f"Columns: {list(numerical_columns)}")
    
    # Create outlier removal analysis for each numerical column
    cleaned_data_dict = {}
    
    for column in numerical_columns:
        print(f"\n{'='*50}")
        print(f"Analyzing column: {column}")
        print(f"{'='*50}")
        
        cleaned_data, original_data = create_outlier_removal_visualization(train, column)
        cleaned_data_dict[column] = cleaned_data
        
        # Ask user if they want to continue
        if column != numerical_columns[-1]:  # Not the last column
            response = input(f"\nContinue to next column? (y/n): ")
            if response.lower() != 'y':
                break
    
    # Create a comprehensive outlier summary
    print(f"\n{'='*60}")
    print("COMPREHENSIVE OUTLIER SUMMARY")
    print(f"{'='*60}")
    
    summary_data = []
    for column in numerical_columns:
        if column in cleaned_data_dict:
            original_data = train[column].dropna()
            cleaned_data = cleaned_data_dict[column]
            
            outliers_removed = len(original_data) - len(cleaned_data)
            percentage_removed = (outliers_removed / len(original_data)) * 100
            
            summary_data.append({
                'Column': column,
                'Original_Count': len(original_data),
                'Cleaned_Count': len(cleaned_data),
                'Outliers_Removed': outliers_removed,
                'Percentage_Removed': percentage_removed,
                'Original_Mean': original_data.mean(),
                'Cleaned_Mean': cleaned_data.mean(),
                'Original_Std': original_data.std(),
                'Cleaned_Std': cleaned_data.std()
            })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.round(3))
    
    # Create a summary visualization
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # Outliers removed per column
    ax1.bar(summary_df['Column'], summary_df['Outliers_Removed'], color='red', alpha=0.7)
    ax1.set_title('Number of Outliers Removed per Column')
    ax1.set_xlabel('Column')
    ax1.set_ylabel('Outliers Removed')
    ax1.tick_params(axis='x', rotation=45)
    
    # Percentage removed per column
    ax2.bar(summary_df['Column'], summary_df['Percentage_Removed'], color='orange', alpha=0.7)
    ax2.set_title('Percentage of Outliers Removed per Column')
    ax2.set_xlabel('Column')
    ax2.set_ylabel('Percentage Removed (%)')
    ax2.tick_params(axis='x', rotation=45)
    
    # Mean comparison
    x = np.arange(len(summary_df))
    width = 0.35
    ax3.bar(x - width/2, summary_df['Original_Mean'], width, label='Original', alpha=0.7)
    ax3.bar(x + width/2, summary_df['Cleaned_Mean'], width, label='Cleaned', alpha=0.7)
    ax3.set_title('Mean Comparison: Original vs Cleaned')
    ax3.set_xlabel('Columns')
    ax3.set_ylabel('Mean Value')
    ax3.set_xticks(x)
    ax3.set_xticklabels(summary_df['Column'], rotation=45)
    ax3.legend()
    
    # Std comparison
    ax4.bar(x - width/2, summary_df['Original_Std'], width, label='Original', alpha=0.7)
    ax4.bar(x + width/2, summary_df['Cleaned_Std'], width, label='Cleaned', alpha=0.7)
    ax4.set_title('Standard Deviation Comparison: Original vs Cleaned')
    ax4.set_xlabel('Columns')
    ax4.set_ylabel('Standard Deviation')
    ax4.set_xticks(x)
    ax4.set_xticklabels(summary_df['Column'], rotation=45)
    ax4.legend()
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n✅ Outlier removal analysis completed for all numerical columns!")
    print(f"📊 Total columns analyzed: {len(summary_df)}")
    print(f"🔍 Total outliers removed: {summary_df['Outliers_Removed'].sum()}")
    print(f"📈 Average percentage removed: {summary_df['Percentage_Removed'].mean():.2f}%")
    
    return cleaned_data_dict, summary_df

# Example usage:
if __name__ == "__main__":
    # Option 1: Use with sample data (like the image)
    print("Option 1: Sample data analysis (similar to the image)")
    
    # Create sample data similar to the image
    np.random.seed(42)
    n_samples = 1000
    base_data = np.random.normal(-0.3, 0.5, n_samples)
    outliers = np.array([2.0, 2.4, 2.7])
    data_with_outliers = np.concatenate([base_data, outliers])
    
    sample_df = pd.DataFrame({'Time_spent_Alone': data_with_outliers})
    
    # Analyze the sample data
    cleaned_sample, original_sample = create_outlier_removal_visualization(sample_df, 'Time_spent_Alone')
    
    # Option 2: Integrate with your personality classification pipeline
    print("\n" + "="*60)
    print("Option 2: Integrate with personality classification pipeline")
    print("="*60)
    
    # Uncomment the line below to run with your actual data
    # integrate_with_personality_pipeline()
    
    print("\n🚀 To use with your actual personality data:")
    print("1. Load your data (train.csv)")
    print("2. Call: integrate_with_personality_pipeline()")
    print("3. The function will analyze all numerical columns for outliers")
    print("4. You'll get detailed visualizations and statistics for each column") 