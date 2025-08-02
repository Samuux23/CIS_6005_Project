# ============================================================================
# OUTLIER REMOVAL BOX PLOTS - SIMILAR TO PROVIDED IMAGE
# ============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style for better visualization
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Create sample data similar to the image (you can replace this with your actual data)
np.random.seed(42)

# Generate data similar to the image
n_samples = 1000
base_data = np.random.normal(-0.3, 0.5, n_samples)  # Base distribution around -0.3

# Add outliers similar to the image
outliers = np.array([2.0, 2.4, 2.7])  # The extreme outliers from the image
data_with_outliers = np.concatenate([base_data, outliers])

# Create DataFrame
df = pd.DataFrame({
    'Time_spent_Alone': data_with_outliers
})

print("Data Statistics:")
print(f"Original data shape: {df.shape}")
print(f"Mean: {df['Time_spent_Alone'].mean():.3f}")
print(f"Std: {df['Time_spent_Alone'].std():.3f}")
print(f"Min: {df['Time_spent_Alone'].min():.3f}")
print(f"Max: {df['Time_spent_Alone'].max():.3f}")

# Calculate IQR for outlier removal
Q1 = df['Time_spent_Alone'].quantile(0.25)
Q3 = df['Time_spent_Alone'].quantile(0.75)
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

df_cleaned = df[(df['Time_spent_Alone'] >= lower_bound) & (df['Time_spent_Alone'] <= upper_bound)]

print(f"\nAfter outlier removal:")
print(f"Cleaned data shape: {df_cleaned.shape}")
print(f"Outliers removed: {len(df) - len(df_cleaned)}")
print(f"Mean: {df_cleaned['Time_spent_Alone'].mean():.3f}")
print(f"Std: {df_cleaned['Time_spent_Alone'].std():.3f}")
print(f"Min: {df_cleaned['Time_spent_Alone'].min():.3f}")
print(f"Max: {df_cleaned['Time_spent_Alone'].max():.3f}")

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
sns.boxplot(x=df['Time_spent_Alone'], ax=ax1, color=color_before, 
            width=0.6, flierprops=flierprops_before)
ax1.set_title('Box Plot of Time_spent_Alone', fontsize=12, fontweight='bold')
ax1.set_xlabel('Time_spent_Alone')
ax1.set_ylabel('Value')
ax1.grid(True, alpha=0.3)

# After outlier removal
sns.boxplot(x=df_cleaned['Time_spent_Alone'], ax=ax2, color=color_after, 
            width=0.6, flierprops=flierprops_after)
ax2.set_title('Box Plot of Time_spent_Alone\nAfter Removing Outliers', 
              fontsize=12, fontweight='bold')
ax2.set_xlabel('Time_spent_Alone')
ax2.set_ylabel('Value')
ax2.grid(True, alpha=0.3)

# Set consistent y-axis limits for better comparison
y_min = min(df['Time_spent_Alone'].min(), df_cleaned['Time_spent_Alone'].min()) - 0.2
y_max = max(df['Time_spent_Alone'].max(), df_cleaned['Time_spent_Alone'].max()) + 0.2

ax1.set_ylim(y_min, y_max)
ax2.set_ylim(y_min, y_max)

# Add overall title
fig.suptitle('Removing Outliers - Time_spent_Alone', fontsize=16, fontweight='bold', y=1.02)

# Adjust layout
plt.tight_layout()

# Show the plot
plt.show()

# Print detailed statistics for comparison
print("\n" + "="*60)
print("DETAILED COMPARISON STATISTICS")
print("="*60)

print("\nBEFORE OUTLIER REMOVAL:")
print(f"Sample size: {len(df)}")
print(f"Mean: {df['Time_spent_Alone'].mean():.3f}")
print(f"Median: {df['Time_spent_Alone'].median():.3f}")
print(f"Std: {df['Time_spent_Alone'].std():.3f}")
print(f"Q1: {df['Time_spent_Alone'].quantile(0.25):.3f}")
print(f"Q3: {df['Time_spent_Alone'].quantile(0.75):.3f}")
print(f"Min: {df['Time_spent_Alone'].min():.3f}")
print(f"Max: {df['Time_spent_Alone'].max():.3f}")

print("\nAFTER OUTLIER REMOVAL:")
print(f"Sample size: {len(df_cleaned)}")
print(f"Mean: {df_cleaned['Time_spent_Alone'].mean():.3f}")
print(f"Median: {df_cleaned['Time_spent_Alone'].median():.3f}")
print(f"Std: {df_cleaned['Time_spent_Alone'].std():.3f}")
print(f"Q1: {df_cleaned['Time_spent_Alone'].quantile(0.25):.3f}")
print(f"Q3: {df_cleaned['Time_spent_Alone'].quantile(0.75):.3f}")
print(f"Min: {df_cleaned['Time_spent_Alone'].min():.3f}")
print(f"Max: {df_cleaned['Time_spent_Alone'].max():.3f}")

print(f"\nOUTLIERS REMOVED: {len(df) - len(df_cleaned)}")
print(f"PERCENTAGE REMOVED: {((len(df) - len(df_cleaned)) / len(df) * 100):.2f}%")

# Additional visualization: Distribution comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Histogram before
ax1.hist(df['Time_spent_Alone'], bins=30, alpha=0.7, color=color_before, edgecolor='black')
ax1.set_title('Distribution Before Outlier Removal')
ax1.set_xlabel('Time_spent_Alone')
ax1.set_ylabel('Frequency')
ax1.grid(True, alpha=0.3)

# Histogram after
ax2.hist(df_cleaned['Time_spent_Alone'], bins=30, alpha=0.7, color=color_after, edgecolor='black')
ax2.set_title('Distribution After Outlier Removal')
ax2.set_xlabel('Time_spent_Alone')
ax2.set_ylabel('Frequency')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n✅ Outlier removal analysis completed!")
print("📊 The box plots show the effect of removing extreme outliers on the data distribution.")
print("🔍 The IQR method was used to identify and remove outliers beyond 1.5 * IQR from Q1 and Q3.") 