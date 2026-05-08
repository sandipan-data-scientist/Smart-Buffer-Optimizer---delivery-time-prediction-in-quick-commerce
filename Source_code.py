

# Core data manipulation
import numpy as np
import pandas as pd

# Visualization
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# Machine learning utilities
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import QuantileRegressor  # for baseline comparison

# XGBoost for our primary model
import xgboost as xgb

# SHAP for model interpretability
import shap

# Utility
import warnings
warnings.filterwarnings('ignore')  # suppress minor version warnings for clean output

# Set random seed for reproducibility across all numpy random operations
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Visual style — using a clean, readable style for a professional notebook
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('muted')
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.family'] = 'DejaVu Sans'

print("Environment ready.")
print(f"XGBoost version: {xgb.__version__}")
print(f"SHAP version: {shap.__version__}")

# %% [markdown]
# ## Step 2: Generating a Synthetic Dataset
# 
# We do not have access to real proprietary delivery data for this demo, so we will create a synthetic dataset that mimics the statistical behaviour of real last-mile delivery data.
# 
# The key idea here is that delivery time is not just a simple linear combination of inputs. Real delivery times have:
# 
# 1. **Non-linear effects**: Rain doubles the impact of traffic, not just adds to it.
# 2. **Interaction effects**: A long distance in heavy rain is not just "distance effect + rain effect"; they compound.
# 3. **Noise / randomness**: Even identical conditions do not produce the same delivery time every time. Rider behaviour, signal wait times, apartment finding — all add variability.
# 4. **Skewness**: Delivery times cannot be negative. The distribution is naturally right-skewed (most deliveries cluster around fast times, but there is a long tail of slow ones).
# 
# We will encode all of these real-world properties into our synthetic data generation.

# %%
# Number of orders to simulate
# 5000 is enough for a demo — large enough to train a good model, small enough to run fast
N = 5000

# Features

# Distance in kilometers (0.5 km to 8 km — typical urban last-mile range)
distance_km = np.random.exponential(scale=2.5, size=N).clip(0.5, 8.0)
# Using exponential distribution because most orders are nearby (mode ~1-2 km),
# with fewer orders at larger distances. This is realistic for a city app.

# Traffic congestion index (0 = empty roads, 10 = gridlock)
traffic_index = np.random.beta(a=2, b=3, size=N) * 10
# Beta distribution here gives us a left-skewed pattern: most times have moderate traffic,
# peak congestion is rarer. Multiplied by 10 to scale to 0-10 range.

# Rain intensity (0 = dry, 1 = light rain, 2 = heavy rain)
rain_intensity = np.random.choice([0, 1, 2], size=N, p=[0.60, 0.25, 0.15])
# Probability distribution: 60% dry days, 25% light rain, 15% heavy rain
# This reflects a typical semi-tropical city like Bengaluru or Mumbai

# Time of day (hour in 24-hour format) — delivery app likely operates 7am to 11pm
hour_of_day = np.random.randint(7, 23, size=N)

# Is the order during peak hours? (8-10am and 6-9pm)
is_peak_hour = ((hour_of_day >= 8) & (hour_of_day <= 10)) | \
               ((hour_of_day >= 18) & (hour_of_day <= 21))
is_peak_hour = is_peak_hour.astype(int)

# Number of items in the order (1 to 20)
# More items = more time to pick and pack at the store
items_count = np.random.randint(1, 21, size=N)

# Day of week (0=Monday ... 6=Sunday)
day_of_week = np.random.randint(0, 7, size=N)

# Is it a weekend?
is_weekend = (day_of_week >= 5).astype(int)

# Store preparation time in minutes (time from order placed to rider picks up)
# Faster stores: mean 3 min, slower stores: mean 6 min. Add some noise.
store_prep_time = np.random.gamma(shape=3, scale=1.5, size=N).clip(1, 12)
# Gamma distribution is appropriate here: prep time is always positive, mostly around 3-6 min,
# with occasional spikes (like when staff is busy)

# Rider experience score (1=new rider, 5=very experienced)
# Experienced riders navigate faster, know the locality, find apartments easily
rider_experience = np.random.choice([1, 2, 3, 4, 5], size=N, p=[0.10, 0.20, 0.35, 0.25, 0.10])

# Payment method (0=cash, 1=digital) — cash payments take extra time at the door
is_cash_payment = np.random.choice([0, 1], size=N, p=[0.30, 0.70])
# 30% still pay cash in Indian quick-commerce context

print("All features generated successfully.")
print(f"Dataset shape: {N} rows, 10 features")

# %% [markdown]
# ### Building the Target Variable: Delivery Time
# 
# Now comes the most important part of synthetic data generation, defining the **data generating process (DGP)** for our target variable `delivery_time_minutes`.
# 
# We will use a formula that captures the real-world logic:
# 
# **delivery_time = base_time + distance_effect + traffic_effect + rain_effect + preparation_effect + experience_effect + interaction_effects + noise**
# 
# The interaction effects are especially important. In real life, rain does not just add a constant to delivery time — it **amplifies** the effect of traffic. A heavy downpour on a gridlocked road is far worse than either condition alone. This is a multiplicative interaction.
# 
# Mathematically:
# 
# **interaction_rain_traffic = rain_intensity * traffic_index * 0.3**
# 
# This term will be zero when either rain or traffic is zero, and large when both are high — exactly the behaviour we want.
# 
# The noise is drawn from a **log-normal distribution** rather than a normal distribution. Why? Because delivery time errors are not symmetric. You can never have negative delay, and really bad days (accidents, wrong addresses, app crashes) create occasional very large positive errors. Log-normal captures this right-skewed noise perfectly.

# %%
#  TARGET VARIABLE: DELIVERY TIME (minutes) 

# Base delivery time: every order starts with at least ~5 minutes on average
base_time = 5.0

# Distance effect: roughly 1 min per km (urban speed ~30kmph accounting for stops)
distance_effect = distance_km * 1.2

# Traffic effect: as traffic index goes from 0 to 10, delivery slows significantly
# We use a non-linear square root to model diminishing returns at extreme congestion
# (because at gridlock, everyone is equally stuck)
traffic_effect = np.sqrt(traffic_index) * 1.5

# Rain effect: light rain adds ~2 min, heavy rain adds ~5 min
rain_effect = rain_intensity * 2.5

# Interaction: rain makes traffic much worse
# This is the most important interaction term in our model
rain_traffic_interaction = rain_intensity * traffic_index * 0.30

# Store preparation time: directly added — rider cannot leave before pack is ready
prep_effect = store_prep_time

# Rider experience: experienced riders (score=5) are ~3 min faster than new riders (score=1)
# We invert the score so higher experience means LESS time
rider_effect = (6 - rider_experience) * 0.6

# Peak hour slowdown: congestion at the store and on roads during peak hours
peak_effect = is_peak_hour * 2.0

# Items count effect: each item adds a small amount to pack time
items_effect = np.log1p(items_count) * 0.5
# log1p (which is log(1+x)) because packing 20 items vs 15 items is not as different
# as packing 5 items vs 1 item. The marginal time per item decreases with quantity.

# Cash payment adds ~1 minute at the door
cash_effect = is_cash_payment * 1.0

# Weekend tends to be faster (less traffic) but busier (more orders)
# Net effect is approximately neutral but with higher variance — modelled as small effect
weekend_effect = is_weekend * (-0.5)

# COMBINING ALL EFFECTS 
# This is the deterministic (signal) part of our data generating process
mu = (base_time + distance_effect + traffic_effect + rain_effect +
      rain_traffic_interaction + prep_effect + rider_effect +
      peak_effect + items_effect + cash_effect + weekend_effect)

# ADDING REALISTIC NOISE 
# Log-normal noise: always positive, right-skewed
# sigma=0.15 means moderate noise — the model explains most of the variation
noise = np.random.lognormal(mean=0, sigma=0.20, size=N)

# Final delivery time = deterministic signal * multiplicative noise
# Multiplicative noise is more realistic than additive: bad conditions compound
delivery_time_minutes = (mu * noise).clip(3, 45)
# Clipping at 3 minutes minimum (physically impossible to deliver faster)
# and 45 minutes maximum (orders cancelled or redelivered beyond this)

print(f"Delivery time statistics:")
print(f"  Min: {delivery_time_minutes.min():.2f} min")
print(f"  Mean: {delivery_time_minutes.mean():.2f} min")
print(f"  Median: {np.median(delivery_time_minutes):.2f} min")
print(f"  90th percentile: {np.percentile(delivery_time_minutes, 90):.2f} min")
print(f"  Max: {delivery_time_minutes.max():.2f} min")
print(f"  Std Dev: {delivery_time_minutes.std():.2f} min")

# %% [markdown]
# ### Assembling the DataFrame
# 
# Now we put all features and the target variable into a single Pandas DataFrame — the standard working structure for all downstream steps.

# %%
# Assembling all columns into one clean DataFrame
df = pd.DataFrame({
    'distance_km':        distance_km,
    'traffic_index':      traffic_index,
    'rain_intensity':     rain_intensity,
    'hour_of_day':        hour_of_day,
    'is_peak_hour':       is_peak_hour,
    'items_count':        items_count,
    'day_of_week':        day_of_week,
    'is_weekend':         is_weekend,
    'store_prep_time':    store_prep_time,
    'rider_experience':   rider_experience,
    'is_cash_payment':    is_cash_payment,
    'delivery_time_min':  delivery_time_minutes   # target variable
})

# Adding an order_id for reference; good practice even in synthetic data
df.insert(0, 'order_id', [f'ORD{str(i+1).zfill(5)}' for i in range(N)])

print("DataFrame created successfully.")
print(f"Shape: {df.shape}")
print()
df.head(10)

# %%
df.info()

# %% [markdown]
# ## Step 3: Data Cleaning and Quality Checks
# 
# Even with synthetic data, practising a proper data cleaning workflow is important. In a real project, this section catches issues like missing values, impossible values (negative distances, delivery times of 0), duplicates, and data type mismatches.
# 
# We document every check so the next person reading this notebook understands what was verified.

# %%
# CHECK 1: SHAPE AND DTYPES (cleaner version of df.info())
print("Dataset Info:")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
print()
print(df.dtypes)

# %%
#  CHECK 2: MISSING VALUES 
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100

missing_report = pd.DataFrame({
    'Missing Count': missing,
    'Missing %': missing_pct.round(2)
})

print("Missing Value Report:")
print(missing_report[missing_report['Missing Count'] > 0] if missing.sum() > 0 else "No missing values found.")

# %%
#  CHECK 3: DUPLICATE ROWS 
# Checking on feature columns only (excluding order_id which is unique by design)
feature_cols = [c for c in df.columns if c != 'order_id']
duplicates = df[feature_cols].duplicated().sum()
print(f"Duplicate rows (excluding order_id): {duplicates}")

# In real data: df = df.drop_duplicates() would handle this
# Our synthetic data is generated independently so duplicates would be coincidental

# %%
# CHECK 4: BUSINESS LOGIC CONSTRAINTS 
# These are domain-specific sanity checks. In real data, violations flag data pipeline issues.

violations = {}

# Distance must be positive
violations['negative_distance'] = (df['distance_km'] <= 0).sum()

# Traffic index must be between 0 and 10
violations['invalid_traffic'] = ((df['traffic_index'] < 0) | (df['traffic_index'] > 10)).sum()

# Rain intensity must be 0, 1, or 2
violations['invalid_rain'] = (~df['rain_intensity'].isin([0, 1, 2])).sum()

# Delivery time must be positive and reasonable (3-45 min as per our design)
violations['invalid_delivery_time'] = ((df['delivery_time_min'] < 3) | (df['delivery_time_min'] > 45)).sum()

# Rider experience must be 1-5
violations['invalid_rider_exp'] = (~df['rider_experience'].isin([1, 2, 3, 4, 5])).sum()

print("Business Logic Constraint Violations:")
for check, count in violations.items():
    status = "PASS" if count == 0 else f"FAIL ({count} rows)"
    print(f"  {check}: {status}")

# %%
#  CHECK 5: STATISTICAL SUMMARY 
# A quick look at descriptive statistics to spot anything anomalous
# (e.g., a max of 999 for items_count would immediately stand out)

print("Descriptive Statistics:")
df.drop('order_id', axis=1).describe().round(2)

# %% [markdown]
# The data passes all quality checks. No missing values, no impossible values, no duplicates. In a real project, this section would also include handling those issues — imputation strategies for missing data, capping outliers with business-defined thresholds, etc. For now we proceed to EDA.

# %% [markdown]
# ## Step 4: Exploratory Data Analysis (EDA)
# 
# Our EDA questions are:
# 1. What does the distribution of delivery time look like? Is it skewed?
# 2. Which features have the strongest linear correlation with delivery time?
# 3. How do categorical features (rain, peak hour, weekend) affect delivery time?
# 4. Are there interesting interaction effects visible in the data?

# %%
# PLOT 1: DISTRIBUTION OF DELIVERY TIME 
# This is the most fundamental EDA plot for a regression target.
# We want to understand: is it normal? skewed? multimodal?

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram with KDE (kernel density estimate) overlay
axes[0].hist(df['delivery_time_min'], bins=50, color='steelblue', alpha=0.7, edgecolor='white', density=True)
# Adding KDE manually
from scipy.stats import gaussian_kde
kde = gaussian_kde(df['delivery_time_min'])
x_range = np.linspace(df['delivery_time_min'].min(), df['delivery_time_min'].max(), 300)
axes[0].plot(x_range, kde(x_range), color='darkred', linewidth=2, label='KDE')

# Mark the mean, median, and 90th percentile
mean_val = df['delivery_time_min'].mean()
median_val = df['delivery_time_min'].median()
p90_val = df['delivery_time_min'].quantile(0.90)

axes[0].axvline(mean_val, color='orange', linestyle='--', linewidth=1.5, label=f'Mean: {mean_val:.1f} min')
axes[0].axvline(median_val, color='green', linestyle='--', linewidth=1.5, label=f'Median: {median_val:.1f} min')
axes[0].axvline(p90_val, color='red', linestyle='-', linewidth=2, label=f'90th Pct: {p90_val:.1f} min')

axes[0].set_title('Distribution of Delivery Time', fontsize=13, fontweight='bold')
axes[0].set_xlabel('Delivery Time (minutes)')
axes[0].set_ylabel('Density')
axes[0].legend(fontsize=9)

# Box plot to show quartiles and outliers
axes[1].boxplot(df['delivery_time_min'], vert=True, patch_artist=True,
                boxprops=dict(facecolor='steelblue', alpha=0.6),
                medianprops=dict(color='darkred', linewidth=2),
                flierprops=dict(marker='o', markersize=2, alpha=0.3, color='gray'))
axes[1].set_title('Box Plot of Delivery Time', fontsize=13, fontweight='bold')
axes[1].set_ylabel('Delivery Time (minutes)')
axes[1].set_xticks([])

plt.suptitle('EDA: Target Variable Analysis', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# Skewness tells us how asymmetric the distribution is
# Positive skewness means a right tail (slow deliveries pulling the mean up)
from scipy.stats import skew, kurtosis
print(f"Skewness of delivery_time_min: {skew(df['delivery_time_min']):.3f}")
print(f"Kurtosis of delivery_time_min: {kurtosis(df['delivery_time_min']):.3f}")
print()
print("Interpretation: A positive skewness confirms the right-skewed nature of delivery time.")
print("This means the mean is pulled UP by occasional very slow deliveries (the long tail).")
print("This is exactly why predicting the 90th percentile is more meaningful than predicting the mean.")

# %%
#  PLOT 2: CORRELATION HEATMAP 
# Correlation measures linear relationships between features and the target.
# It is not the final word on feature importance (XGBoost can find non-linear patterns),
# but it is a good first-pass signal.

numeric_cols = df.drop('order_id', axis=1).select_dtypes(include=[np.number]).columns
corr_matrix = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(12, 9))

# Mask the upper triangle to avoid redundancy (correlation matrix is symmetric)
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    fmt='.2f',
    cmap='RdYlGn',
    center=0,
    vmin=-1, vmax=1,
    square=True,
    linewidths=0.5,
    ax=ax,
    cbar_kws={'shrink': 0.8}
)

ax.set_title('Pearson Correlation Heatmap', fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.show()

# Extract correlations with the target variable specifically
target_corr = corr_matrix['delivery_time_min'].drop('delivery_time_min').sort_values(ascending=False)
print("Correlations with delivery_time_min (sorted):")
print(target_corr.round(3).to_string())

# %%
#  PLOT 3: DELIVERY TIME BY CATEGORICAL FEATURES 
# Box plots are the best way to compare distributions across categories.
# We want to see: does rain significantly change delivery time? Does peak hour?

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Rain intensity effect
rain_labels = {0: 'No Rain', 1: 'Light Rain', 2: 'Heavy Rain'}
df['rain_label'] = df['rain_intensity'].map(rain_labels)
rain_order = ['No Rain', 'Light Rain', 'Heavy Rain']

sns.boxplot(data=df, x='rain_label', y='delivery_time_min', order=rain_order,
            palette=['lightblue', 'cornflowerblue', 'navy'], ax=axes[0, 0])
axes[0, 0].set_title('Delivery Time by Rain Intensity', fontweight='bold')
axes[0, 0].set_xlabel('Rain Condition')
axes[0, 0].set_ylabel('Delivery Time (min)')

# Peak hour effect
peak_labels = {0: 'Off-Peak', 1: 'Peak Hour'}
df['peak_label'] = df['is_peak_hour'].map(peak_labels)

sns.boxplot(data=df, x='peak_label', y='delivery_time_min',
            palette=['lightgreen', 'tomato'], ax=axes[0, 1])
axes[0, 1].set_title('Delivery Time: Peak vs Off-Peak', fontweight='bold')
axes[0, 1].set_xlabel('Time Period')
axes[0, 1].set_ylabel('Delivery Time (min)')

# Rider experience effect
sns.boxplot(data=df, x='rider_experience', y='delivery_time_min',
            palette='YlOrRd_r', ax=axes[1, 0])
axes[1, 0].set_title('Delivery Time by Rider Experience', fontweight='bold')
axes[1, 0].set_xlabel('Rider Experience Score (1=Novice, 5=Expert)')
axes[1, 0].set_ylabel('Delivery Time (min)')

# Day of week effect — 0=Monday, 6=Sunday
day_labels = {0:'Mon', 1:'Tue', 2:'Wed', 3:'Thu', 4:'Fri', 5:'Sat', 6:'Sun'}
df['day_label'] = df['day_of_week'].map(day_labels)
day_order_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

sns.boxplot(data=df, x='day_label', y='delivery_time_min', order=day_order_labels,
            palette='pastel', ax=axes[1, 1])
axes[1, 1].set_title('Delivery Time by Day of Week', fontweight='bold')
axes[1, 1].set_xlabel('Day')
axes[1, 1].set_ylabel('Delivery Time (min)')

plt.suptitle('EDA: How Categorical Features Affect Delivery Time', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# %%
#  PLOT 4: SCATTER PLOTS FOR CONTINUOUS FEATURES 
# Scatter plots reveal the shape of the relationship between numeric features and delivery time.
# We add a LOWESS (locally weighted regression) smoothing line to show the trend without
# assuming a specific functional form.

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

continuous_features = ['distance_km', 'traffic_index', 'store_prep_time']
colors = ['steelblue', 'darkorange', 'mediumseagreen']

for ax, feat, color in zip(axes, continuous_features, colors):
    # Sample 1000 points to avoid overplotting (scatter with 5000 points becomes unreadable)
    sample = df.sample(1000, random_state=42)
    ax.scatter(sample[feat], sample['delivery_time_min'],
               alpha=0.3, s=15, color=color, label='Data points')
    
    # Add LOWESS trend line using seaborn's regplot (non-parametric fit)
    sns.regplot(data=sample, x=feat, y='delivery_time_min',
                scatter=False, lowess=True,
                line_kws={'color': 'darkred', 'linewidth': 2},
                ax=ax, label='LOWESS trend')
    
    ax.set_title(f'Delivery Time vs {feat}', fontweight='bold')
    ax.set_xlabel(feat)
    ax.set_ylabel('Delivery Time (min)')
    ax.legend(fontsize=8)

plt.suptitle('EDA: Continuous Feature Relationships (LOWESS Trend)', fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# %%
#  PLOT 5: THE CRITICAL INTERACTION — RAIN x TRAFFIC 
# This is the single most important insight for the business story.
# We will show that rain and traffic together are far worse than either alone.

fig, ax = plt.subplots(figsize=(10, 6))

rain_colors = {0: ('lightblue', 'No Rain'), 1: ('cornflowerblue', 'Light Rain'), 2: ('darkblue', 'Heavy Rain')}

for rain_val, (color, label) in rain_colors.items():
    subset = df[df['rain_intensity'] == rain_val]
    # Bin traffic index into deciles for cleaner trend lines
    subset = subset.copy()
    subset['traffic_bin'] = pd.cut(subset['traffic_index'], bins=10)
    trend = subset.groupby('traffic_bin', observed=False)['delivery_time_min'].quantile(0.90)
    trend_centers = [interval.mid for interval in trend.index]
    ax.plot(trend_centers, trend.values, color=color, linewidth=2.5, marker='o',
            markersize=5, label=label)

ax.set_title('90th Percentile Delivery Time: Rain x Traffic Interaction\n(The most important interaction for our smart buffer model)',
             fontweight='bold', fontsize=12)
ax.set_xlabel('Traffic Index (0=clear, 10=gridlock)', fontsize=11)
ax.set_ylabel('90th Percentile Delivery Time (min)', fontsize=11)
ax.legend(title='Rain Condition', fontsize=10)
ax.fill_between([7, 10], ax.get_ylim()[0] if ax.get_ylim()[0] > 0 else 0, 45,
                alpha=0.07, color='red', label='Danger zone: high traffic')

# Add annotation explaining the interaction
ax.annotate('Heavy rain + high traffic\ncreates worst-case scenarios',
            xy=(8.5, 30), xytext=(5.5, 35),
            arrowprops=dict(arrowstyle='->', color='black'),
            fontsize=9, ha='center',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', edgecolor='gray'))

plt.tight_layout()
plt.show()

print("Key insight: The gap between the three lines WIDENS as traffic increases.")
print("This confirms the interaction effect we built into the data generating process.")
print("A model that does not capture this interaction will systematically underestimate")
print("worst-case delivery times during heavy rain + high traffic conditions.")

# %% [markdown]
# ## Step 5: Feature Engineering
# 
# Feature engineering is where domain knowledge translates into model improvements. The raw features we have are good, but we can create additional features that capture patterns the model might otherwise miss; especially the interaction terms.
# 
# We will create:
# 1. The explicit **rain-traffic interaction** feature — because we know from EDA that this interaction is real and important.
# 2. **Cyclical encoding** of hour and day — these are circular features (hour 23 is adjacent to hour 0). Treating them as linear numbers would mislead the model.
# 3. **Experience-adjusted distance** — a new rider covering a long distance is worse than an experienced rider on the same route.
# 
# ### On Cyclical Encoding
# 
# For hour_of_day: if we use the raw number (7 to 22), the model sees a gap between 22 and 7 (next morning) as being "far apart". But in time-of-day patterns, 10pm is actually close to 7am in terms of traffic patterns. The standard fix is to encode time as two features using sine and cosine:
# 
# **sin_hour = sin(2 * pi * hour / 24)**
# 
# **cos_hour = cos(2 * pi * hour / 24)**
# 
# Together, these two features place each hour as a point on a unit circle, preserving the cyclic adjacency.

# %%
# Work on a copy so we do not modify the original DataFrame
df_fe = df.copy()

#  FEATURE 1: RAIN-TRAFFIC INTERACTION 
# Directly encoding the interaction we observed in EDA
# This gives the model a head-start in capturing this non-linear relationship
df_fe['rain_traffic_interaction'] = df_fe['rain_intensity'] * df_fe['traffic_index']

#  FEATURE 2: CYCLICAL ENCODING OF HOUR OF DAY 
# Maps hour 0-23 onto a unit circle using sin and cos
# So hour 23 and hour 0 are 'close' in this encoding
df_fe['hour_sin'] = np.sin(2 * np.pi * df_fe['hour_of_day'] / 24)
df_fe['hour_cos'] = np.cos(2 * np.pi * df_fe['hour_of_day'] / 24)

#  FEATURE 3: CYCLICAL ENCODING OF DAY OF WEEK 
df_fe['day_sin'] = np.sin(2 * np.pi * df_fe['day_of_week'] / 7)
df_fe['day_cos'] = np.cos(2 * np.pi * df_fe['day_of_week'] / 7)

#  FEATURE 4: EXPERIENCE-ADJUSTED DISTANCE 
# A new rider (exp=1) doing 5 km is much slower than an expert (exp=5) doing 5 km
# This feature captures that interaction
# We invert experience so that lower score = higher this feature = more delay
df_fe['distance_adjusted_for_experience'] = df_fe['distance_km'] * (6 - df_fe['rider_experience'])

#  FEATURE 5: TOTAL LOAD INDEX 
# A composite measure of how hard this specific delivery will be
# Combines distance, traffic, and rain into one "difficulty" score
df_fe['delivery_difficulty'] = (
    df_fe['distance_km'] * 0.4 +
    df_fe['traffic_index'] * 0.4 +
    df_fe['rain_intensity'] * 0.2
)

#  FEATURE 6: IS NIGHT DELIVERY? 
# Deliveries after 9pm can be slower (less support, harder navigation)
df_fe['is_night'] = (df_fe['hour_of_day'] >= 21).astype(int)

# Drop the raw columns that we have encoded cyclically (to avoid redundancy)
# We keep hour_of_day and day_of_week as ordinal features too — XGBoost can use both
# We also drop the helper label columns added during EDA
df_fe = df_fe.drop(columns=['rain_label', 'peak_label', 'day_label'], errors='ignore')

print("Feature engineering complete.")
new_features = ['rain_traffic_interaction', 'hour_sin', 'hour_cos',
                'day_sin', 'day_cos', 'distance_adjusted_for_experience',
                'delivery_difficulty', 'is_night']
print(f"New features added: {new_features}")
print(f"Total columns now: {df_fe.shape[1]}")

# %% [markdown]
# ## Step 6: Preprocessing and Train-Test Split
# 
# Before training, we need to:
# 1. **Separate features (X) from the target (y)** — standard practice.
# 2. **Split into train and test sets** — the model trains on train data only; test data is held out to simulate unseen future orders.
# 3. **Understand why we do NOT scale for XGBoost** — tree-based models like XGBoost are scale-invariant. They make decisions based on thresholds ("is traffic_index > 6.5?"), not distances between data points. Unlike linear models or neural networks, XGBoost does not require feature scaling. We will still show the scaling step for completeness but note this.
# 
# ### Train-Test Split Philosophy
# 
# We use an 80-20 split. This means 4000 orders for training, 1000 for testing. The split is random but stratified by nothing here (since delivery time is continuous). In a real time-series setting, we would split chronologically — test on the most recent data to avoid data leakage from the future. Since our synthetic data has no real timestamps, random splitting is acceptable.

# %%
# Define feature columns — exclude order_id (identifier) and delivery_time_min (target)
FEATURE_COLS = [c for c in df_fe.columns if c not in ['order_id', 'delivery_time_min']]
TARGET_COL = 'delivery_time_min'

X = df_fe[FEATURE_COLS].copy()
y = df_fe[TARGET_COL].copy()

print(f"Feature matrix shape: {X.shape}")
print(f"Target vector shape:  {y.shape}")
print(f"\nFeatures used ({len(FEATURE_COLS)} total):")
for i, col in enumerate(FEATURE_COLS, 1):
    print(f"  {i:2d}. {col}")

# %%
# Train-test split: 80% train, 20% test
# random_state=42 ensures reproducibility — same split every time we run this notebook
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_SEED
)

print(f"Training set:  {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.0f}%)")
print(f"Test set:      {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.0f}%)")
print()

# Verify the target distribution is similar in train and test
# If very different, our split may be unlucky — good practice to check
print("Target distribution check:")
print(f"  Train mean:   {y_train.mean():.2f} | Test mean:   {y_test.mean():.2f}")
print(f"  Train median: {y_train.median():.2f} | Test median: {y_test.median():.2f}")
print(f"  Train p90:    {y_train.quantile(0.9):.2f} | Test p90:    {y_test.quantile(0.9):.2f}")

# %% [markdown]
# ## Step 7: Model Selection and Mathematical Foundation
# 
# ### Why Quantile Regression?
# 
# Standard regression minimises the **Mean Squared Error (MSE)**:
# 
# **MSE = (1/n) * sum( (y_i - y_hat_i)^2 )**
# 
# Minimising MSE gives us the **conditional mean** of y given X. This is the "average" prediction.
# 
# Quantile regression minimises a different loss function called the **Pinball Loss** (also called the Check function or Quantile Loss):
# 
# For quantile q, the pinball loss for a single prediction is:
# 
# **L_q(y, y_hat) = q * (y - y_hat)  if y >= y_hat (underprediction)**
# 
# **L_q(y, y_hat) = (1 - q) * (y_hat - y)  if y < y_hat (overprediction)**
# 
# The key insight is **asymmetry**. For q=0.90:
# - Underprediction (actual > predicted) is penalised by 0.90
# - Overprediction (actual < predicted) is penalised by 0.10
# 
# The model learns to be **asymmetrically cautious** — it hates underestimating the delivery time (because that leads to a disappointed customer) much more than it hates overestimating (buffer is used up).
# 
# When we minimise this loss over a dataset, the optimal prediction converges to the **90th percentile** of the conditional distribution. This is the mathematical guarantee behind quantile regression.
# 
# ### Why XGBoost?
# 
# XGBoost (Extreme Gradient Boosting) builds an **ensemble of decision trees sequentially**, where each tree corrects the errors of the previous trees. It is the best choice here because:
# 1. It natively supports quantile regression via `objective='reg:quantile'`
# 2. It automatically handles non-linear relationships and interactions
# 3. It is fast, regularised (resistant to overfitting), and SHAP-compatible
# 4. Tree ensembles are scale-invariant — no feature scaling needed

# %%
#  BASELINE MODEL: Mean-Prediction (Simplest Possible Model) 
# Before building any complex model, we establish a baseline.
# If our model cannot beat a simple "predict the training set mean for every order",
# then our model is useless.

# Baseline for quantile: predict the 90th percentile of training set for EVERY order
baseline_p90 = y_train.quantile(0.90)
y_baseline = np.full(len(y_test), baseline_p90)

# We will use three metrics:
# 1. Pinball Loss (the correct metric for quantile regression) — lower is better
# 2. MAE (mean absolute error) — intuitive understanding of average error in minutes
# 3. Coverage (fraction of actual values below the predicted p90) — should be ~90%

def pinball_loss(y_true, y_pred, quantile=0.90):
    """
    Computes the pinball (quantile) loss.
    This is the proper scoring metric for quantile regression.
    
    For q=0.9:
    - Underprediction is penalised at rate 0.9
    - Overprediction is penalised at rate 0.1
    The asymmetry forces the model to lean towards higher predictions.
    """
    errors = np.array(y_true) - np.array(y_pred)
    loss = np.where(
        errors >= 0,
        quantile * errors,           # underprediction penalty
        (quantile - 1) * errors      # overprediction penalty (this is positive because errors<0)
    )
    return np.mean(loss)

def coverage_rate(y_true, y_pred):
    """
    For a quantile model predicting the 90th percentile,
    coverage should be ~90%: 90% of actual values should fall BELOW the prediction.
    If coverage is 70%, the model is too aggressive (under-predicts buffer).
    If coverage is 98%, the model is too conservative (over-predicts buffer, wasting resources).
    """
    return np.mean(np.array(y_true) <= np.array(y_pred))

baseline_pinball = pinball_loss(y_test, y_baseline)
baseline_mae = mean_absolute_error(y_test, y_baseline)
baseline_coverage = coverage_rate(y_test, y_baseline)

print("Baseline Model (constant p90 prediction):")
print(f"  Predicted 90th percentile: {baseline_p90:.2f} min for every order")
print(f"  Pinball Loss:  {baseline_pinball:.4f}")
print(f"  MAE:           {baseline_mae:.4f} min")
print(f"  Coverage Rate: {baseline_coverage:.3f} (target: ~0.90)")

# %% [markdown]
# ## Step 8: Training the XGBoost Quantile Model
# 
# We now train our primary model. The hyperparameters are chosen with intent:
# 
# - `objective='reg:quantile'`: Tells XGBoost to minimise the pinball loss, not MSE.
# - `quantile_alpha=0.90`: The quantile we want to predict (90th percentile).
# - `n_estimators=300`: Number of trees. More trees = more capacity but also more overfitting risk. We use early stopping to find the right number automatically.
# - `max_depth=6`: Maximum depth of each tree. Deeper trees capture more complex interactions but overfit faster. 6 is a standard starting point.
# - `learning_rate=0.05`: Step size for each tree. Lower = more conservative, requires more trees to converge, but often generalises better.
# - `subsample=0.8` and `colsample_bytree=0.8`: Stochastic training — each tree only sees 80% of data and 80% of features. This is a regularisation technique that reduces correlation between trees and improves robustness.
# - `reg_alpha` and `reg_lambda`: L1 and L2 regularisation on leaf weights. Prevents the model from memorising training data.

# %%
# ---- QUANTILE = 0.90 ----
# This is the parameter that makes this model fundamentally different from a standard regressor
QUANTILE = 0.90

# Model hyperparameters — all choices justified in the markdown above
xgb_params = {
    'objective':        'reg:quantileerror',  # quantile regression objective
    'quantile_alpha':   QUANTILE,         # 90th percentile target
    'n_estimators':     500,
    'max_depth':        6,
    'learning_rate':    0.05,
    'subsample':        0.80,
    'colsample_bytree': 0.80,
    'reg_alpha':        0.1,   # L1 regularisation — shrinks some coefficients to 0 (feature selection)
    'reg_lambda':       1.0,   # L2 regularisation — penalises large weights
    'min_child_weight': 5,     # minimum sum of weights in a leaf — prevents tiny, noisy splits
    'random_state':     RANDOM_SEED,
    'n_jobs':           -1,    # use all available CPU cores
    'tree_method':      'hist', # histogram-based tree algorithm: fast and memory-efficient
    'eval_metric':      'quantile'
}

# Instantiate the model
model_q90 = xgb.XGBRegressor(**xgb_params)

# Train with early stopping: if validation pinball loss doesn't improve for 30 rounds, stop
# This prevents overfitting and saves training time
# XGBoost's early stopping uses the eval_metric to decide when to stop
model_q90.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    verbose=50  # print progress every 50 rounds
)

print(f"\nTraining complete.")
print(f"Best iteration: {model_q90.best_iteration}" if hasattr(model_q90, 'best_iteration') else "Training complete.")

# %% [markdown]
# ## Step 9: Model Evaluation
# 
# We evaluate using three complementary metrics:
# 
# 1. **Pinball Loss** — the training objective itself. Lower is always better.
# 2. **Coverage Rate** — what fraction of actual delivery times fall below our predicted 90th percentile buffer? Ideally ~90%. Too low means we are giving customers false comfort (under-buffering). Too high means we are over-promising delivery buffers (over-buffering, which wastes rider capacity).
# 3. **MAE** — just for intuition: on average, how many minutes off is our buffer prediction?
# 
# We also visualise the **actual vs predicted** distribution to see whether our model is well-calibrated.

# %%
# Generate predictions on test set
y_pred_q90 = model_q90.predict(X_test)

# Calculate all metrics
model_pinball = pinball_loss(y_test, y_pred_q90, quantile=QUANTILE)
model_mae = mean_absolute_error(y_test, y_pred_q90)
model_coverage = coverage_rate(y_test, y_pred_q90)

# Also compute RMSE for the gap between prediction and actual
model_rmse = np.sqrt(mean_squared_error(y_test, y_pred_q90))

print("Model Performance on Test Set (N=1000 orders):")
print()
print(f"  Pinball Loss (q=0.90):  {model_pinball:.4f}   |  Baseline: {baseline_pinball:.4f}  |  Improvement: {((baseline_pinball - model_pinball)/baseline_pinball)*100:.1f}%")
print(f"  MAE (minutes):          {model_mae:.4f}   |  Baseline: {baseline_mae:.4f}")
print(f"  RMSE (minutes):         {model_rmse:.4f}")
print(f"  Coverage Rate:          {model_coverage:.3f}    |  Target: 0.900")
print()
print("Coverage interpretation:")
if abs(model_coverage - 0.90) < 0.03:
    print(f"  Coverage of {model_coverage:.3f} is within 3% of the ideal 90%. Model is well-calibrated.")
elif model_coverage < 0.90:
    print(f"  Coverage of {model_coverage:.3f} is below 90%. Model under-predicts buffer. Some customers will receive late deliveries.")
else:
    print(f"  Coverage of {model_coverage:.3f} is above 90%. Model is slightly conservative. Customers see longer ETAs than needed.")

# %%
# ---- VISUALISE: ACTUAL VS PREDICTED ----
# For a quantile model, we do NOT expect predictions to line up exactly with actuals.
# The prediction is the 90th percentile, so ~90% of actual values SHOULD be below the line.

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Scatter of actual vs predicted (sample for readability)
sample_idx = np.random.choice(len(y_test), 500, replace=False)
y_test_sample = np.array(y_test)[sample_idx]
y_pred_sample = y_pred_q90[sample_idx]

# Colour by whether actual is above predicted ("late") or below ("on-time")
is_late = y_test_sample > y_pred_sample
axes[0].scatter(y_pred_sample[~is_late], y_test_sample[~is_late],
                alpha=0.4, s=15, color='steelblue', label='On-time (actual < predicted buffer)')
axes[0].scatter(y_pred_sample[is_late], y_test_sample[is_late],
                alpha=0.6, s=20, color='tomato', label='Late (actual > predicted buffer)')
axes[0].plot([0, 40], [0, 40], 'k--', linewidth=1, label='Perfect calibration line')
axes[0].set_xlabel('Predicted 90th Pct Buffer (min)')
axes[0].set_ylabel('Actual Delivery Time (min)')
axes[0].set_title('Actual vs Predicted Buffer', fontweight='bold')
axes[0].legend(fontsize=7)

# Plot 2: Distribution of residuals (actual - predicted)
# For a 90th percentile model, we WANT negative residuals (actual < predicted)
# to be more common than positive ones — that is what coverage = 90% means
residuals = np.array(y_test) - y_pred_q90
axes[1].hist(residuals, bins=60, color='steelblue', alpha=0.7, edgecolor='white', density=True)
axes[1].axvline(0, color='red', linewidth=2, label='Zero residual')
axes[1].axvline(np.percentile(residuals, 90), color='orange', linewidth=2,
                linestyle='--', label=f'90th pct residual: {np.percentile(residuals,90):.1f}')
axes[1].set_xlabel('Residual (Actual - Predicted)')
axes[1].set_ylabel('Density')
axes[1].set_title('Residual Distribution\n(90% should be negative)', fontweight='bold')
axes[1].legend(fontsize=8)

# Add coverage annotation
pct_below_zero = (residuals < 0).mean()
axes[1].text(0.05, 0.92, f'Coverage: {pct_below_zero:.1%} of actual < predicted buffer',
             transform=axes[1].transAxes, fontsize=9,
             bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='gray'))

# Plot 3: Business metric — histogram of predicted buffers
# Shows what ETAs we would be showing customers
axes[2].hist(y_pred_q90, bins=50, color='mediumseagreen', alpha=0.7, edgecolor='white')
axes[2].axvline(np.mean(y_pred_q90), color='darkgreen', linewidth=2,
                linestyle='--', label=f'Mean buffer: {np.mean(y_pred_q90):.1f} min')
axes[2].axvline(10, color='red', linewidth=2,
                linestyle='-', label='Brand promise: 10 min')
axes[2].set_xlabel('Predicted Buffer (min) — shown to customer as ETA')
axes[2].set_ylabel('Count')
axes[2].set_title('Distribution of Smart Buffer ETAs', fontweight='bold')
axes[2].legend(fontsize=8)

plt.suptitle('Model Evaluation: XGBoost Quantile Regression (q=0.90)', fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 10: Cross-Validation for Robustness
# 
# A single train-test split can be lucky or unlucky depending on which orders end up in test. To get a more robust estimate of model performance, we use **5-fold cross-validation**.
# 
# In 5-fold CV:
# 1. The data is split into 5 equal blocks (folds)
# 2. The model is trained 5 times, each time using 4 folds for training and 1 for validation
# 3. We get 5 pinball loss scores and report the mean and standard deviation
# 
# A low standard deviation across folds means the model is stable - it does not perform very differently on different subsets of the data.

# %%
# 5-fold cross-validation on the full dataset
kfold = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

cv_pinball_scores = []
cv_coverage_scores = []

for fold, (train_idx, val_idx) in enumerate(kfold.split(X, y), 1):
    # Split data
    X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
    y_fold_train, y_fold_val = y.iloc[train_idx], y.iloc[val_idx]
    
    # Train a fresh model on this fold
    fold_model = xgb.XGBRegressor(**{**xgb_params, 'n_estimators': 300})
    fold_model.fit(X_fold_train, y_fold_train, verbose=False)
    
    # Predict and evaluate
    fold_preds = fold_model.predict(X_fold_val)
    fold_pinball = pinball_loss(y_fold_val, fold_preds, quantile=QUANTILE)
    fold_coverage = coverage_rate(y_fold_val, fold_preds)
    
    cv_pinball_scores.append(fold_pinball)
    cv_coverage_scores.append(fold_coverage)
    print(f"  Fold {fold}: Pinball Loss = {fold_pinball:.4f} | Coverage = {fold_coverage:.3f}")

print()
print(f"Cross-Validation Summary (5 folds):")
print(f"  Pinball Loss:  {np.mean(cv_pinball_scores):.4f} (+/- {np.std(cv_pinball_scores):.4f})")
print(f"  Coverage Rate: {np.mean(cv_coverage_scores):.3f} (+/- {np.std(cv_coverage_scores):.3f})")
print()
print("A small standard deviation (+/-) confirms the model is stable across different data slices.")

# %% [markdown]
# ## Step 11: Model Interpretability with SHAP
# 
# Building an accurate model is only half the job. The other half is being able to **explain** the model to operations teams, product managers, and business stakeholders who need to trust and act on its predictions.
# 
# ### What is SHAP?
# 
# SHAP stands for **SHapley Additive exPlanations**. It is grounded in cooperative game theory. The core idea: treat each feature as a "player" in a game, and the model's prediction as the "payout". SHAP computes how much each feature contributed to the prediction compared to the average prediction.
# 
# Formally, the SHAP value for feature i is the average marginal contribution of feature i across all possible subsets of other features.
# 
# For our purposes, what matters practically:
# - **Positive SHAP value**: this feature pushed the delivery time buffer UP (added time to prediction)
# - **Negative SHAP value**: this feature pushed the delivery time buffer DOWN (reduced predicted time)
# - **Large magnitude**: this feature had a big effect on this specific prediction
# 
# The SHAP summary plot shows all of this at once — which features matter most AND how they affect the prediction.

# %%
# SHAP explainer — TreeExplainer is the fast, exact SHAP implementation for tree models
# It works directly with the tree structure, so it is much faster than KernelSHAP
explainer = shap.TreeExplainer(model_q90)

# Compute SHAP values for the test set
# Each row of shap_values corresponds to one prediction
# Each column corresponds to one feature's contribution to that prediction
print("Computing SHAP values for test set...")
shap_values = explainer.shap_values(X_test)

print(f"SHAP values shape: {shap_values.shape}")
print(f"  Rows = number of test samples ({shap_values.shape[0]})")
print(f"  Columns = number of features ({shap_values.shape[1]})")
print()
print(f"Expected value (base rate prediction): {explainer.expected_value:.2f} minutes")
print("This is the model's prediction when it has no feature information — the average buffer.")

# %%
#  SHAP SUMMARY PLOT 
# This is the most important interpretability chart in this project.
#
# Reading the chart:
# - Each row is one feature (sorted by importance — most impactful at top)
# - Each point is one test order
# - X-axis position = SHAP value (how much this feature pushed the prediction up or down)
# - Colour = feature value for that order (red = high value, blue = low value)
#
# What to look for:
# - store_prep_time: high prep time (red) pushes prediction UP — makes sense
# - rain_traffic_interaction: high interaction (red) pushes UP — the compound weather+traffic effect
# - rider_experience: high experience (red, score=5) pushes DOWN — faster rider = lower buffer

plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_values,
    X_test,
    feature_names=FEATURE_COLS,
    plot_type='dot',  # 'dot' is more informative than 'bar' — shows distribution
    max_display=15,   # show top 15 features
    show=False        # we want to customise the plot before showing
)

plt.title('SHAP Summary Plot: Feature Impact on 90th Percentile Delivery Buffer\n(Features pushing prediction into the "danger zone")',
          fontsize=12, fontweight='bold', pad=15)
plt.xlabel('SHAP Value (Impact on 90th Percentile Buffer Prediction)', fontsize=10)
plt.tight_layout()
plt.show()

# %%
#  SHAP BAR CHART: GLOBAL FEATURE IMPORTANCE 
# This gives us a cleaner ranking: which features matter most OVERALL?
# We use mean absolute SHAP value — average impact regardless of direction

mean_abs_shap = np.abs(shap_values).mean(axis=0)
feature_importance_df = pd.DataFrame({
    'feature': FEATURE_COLS,
    'mean_abs_shap': mean_abs_shap
}).sort_values('mean_abs_shap', ascending=True)  # ascending for horizontal bar chart

fig, ax = plt.subplots(figsize=(10, 7))

colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(feature_importance_df)))
bars = ax.barh(feature_importance_df['feature'],
               feature_importance_df['mean_abs_shap'],
               color=colors, edgecolor='white', linewidth=0.5)

# Add value labels on bars
for bar, val in zip(bars, feature_importance_df['mean_abs_shap']):
    ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', ha='left', fontsize=8)

ax.set_xlabel('Mean |SHAP Value| (average impact on model output in minutes)', fontsize=10)
ax.set_title('Global Feature Importance (SHAP)\nFeatures Ranked by Average Impact on 90th Percentile Buffer',
             fontsize=12, fontweight='bold')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.show()

print("Top 5 features driving the 90th percentile delivery buffer:")
top5 = feature_importance_df.tail(5)[::-1].reset_index(drop=True)
for i, row in top5.iterrows():
    print(f"  {i+1}. {row['feature']}: avg impact = {row['mean_abs_shap']:.3f} min on prediction")

# %%
#  SHAP WATERFALL PLOT: SINGLE ORDER EXPLANATION 
# This explains one specific prediction in detail.
# Very useful for operations: "why did this particular order get a 20-minute buffer?"

# Let us find an interesting example: an order predicted to have a high 90th pct buffer
# (i.e., a "danger zone" delivery)
high_buffer_idx = np.argmax(y_pred_q90)
actual_time = np.array(y_test)[high_buffer_idx]
predicted_buffer = y_pred_q90[high_buffer_idx]

print(f"Explaining the highest-buffer order in the test set:")
print(f"  Actual delivery time: {actual_time:.1f} minutes")
print(f"  Predicted 90th pct buffer: {predicted_buffer:.1f} minutes")
print(f"  This order's feature values:")
order_features = X_test.iloc[high_buffer_idx]
for feat, val in order_features.items():
    print(f"    {feat}: {val:.3f}")

print()

# Create SHAP Explanation object for waterfall plot
shap_explanation = shap.Explanation(
    values=shap_values[high_buffer_idx],
    base_values=explainer.expected_value,
    data=X_test.iloc[high_buffer_idx].values,
    feature_names=FEATURE_COLS
)

plt.figure(figsize=(10, 7))
shap.waterfall_plot(shap_explanation, max_display=12, show=False)
plt.title('SHAP Waterfall: Why This Order Got a High Buffer?\n(Reading: each bar shows how one feature pushed the prediction up or down)',
          fontsize=11, fontweight='bold')
plt.tight_layout()
plt.show()

# %%
#  SHAP DEPENDENCE PLOT: RAIN x TRAFFIC INTERACTION 
# SHAP dependence plots show how a feature's SHAP value changes across its range,
# and can reveal interaction effects by colour-coding a second feature.

# This is the key chart for the business story:
# "Rain and traffic together push deliveries into the danger zone"

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Dependence plot for traffic_index, coloured by rain_intensity
# The interaction effect: same traffic index has HIGHER SHAP values when rain is heavy (red dots)
shap.dependence_plot(
    'traffic_index',
    shap_values,
    X_test,
    feature_names=FEATURE_COLS,
    interaction_index='rain_intensity',  # colour by rain
    ax=axes[0],
    show=False
)
axes[0].set_title('SHAP Dependence: Traffic Index\n(Colour = Rain Intensity — the rain-traffic interaction)',
                  fontweight='bold', fontsize=10)
axes[0].set_ylabel('SHAP Value (impact on buffer in minutes)')

# Dependence plot for store_prep_time — this is always a direct contributor
shap.dependence_plot(
    'store_prep_time',
    shap_values,
    X_test,
    feature_names=FEATURE_COLS,
    interaction_index='items_count',  # colour by order size
    ax=axes[1],
    show=False
)
axes[1].set_title('SHAP Dependence: Store Prep Time\n(Colour = Items Count)',
                  fontweight='bold', fontsize=10)
axes[1].set_ylabel('SHAP Value (impact on buffer in minutes)')

plt.suptitle('SHAP Dependence Plots: How Key Features Push Delivery into the Danger Zone',
             fontsize=12, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 12: Comparing Quantile vs Mean Regression
# 
# To really drive home why quantile regression matters for this use case, let us train a standard mean-predicting regressor (XGBoost with MSE objective) and compare the two models' behaviour on customers.
# 
# The comparison we care about: **what percentage of customers receive their order within the promised time?**
# 
# If we use the mean prediction as the promised time, ~50% of customers will be late. If we use the 90th percentile prediction, ~90% will be on-time. This is the entire business case.

# %%
# Train a standard mean-predicting XGBoost model for comparison

mean_params = {
    'objective': 'reg:squarederror',
    'n_estimators': 500,
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.80,
    'colsample_bytree': 0.80,
    'reg_alpha': 0.1,
    'reg_lambda': 1.0,
    'min_child_weight': 5,
    'random_state': 42,
    'n_jobs': -1,
    'tree_method': 'hist',
    'eval_metric': 'rmse'
}

model_mean = xgb.XGBRegressor(**mean_params)
model_mean.fit(X_train, y_train, verbose=False)
y_pred_mean = model_mean.predict(X_test)

# Key comparison: coverage rate
mean_coverage = coverage_rate(y_test, y_pred_mean)
q90_coverage = coverage_rate(y_test, y_pred_q90)

print("Business Impact Comparison:")
print()
print(f"  Mean Model (standard XGBoost):")
print(f"    Average promised ETA: {y_pred_mean.mean():.1f} min")
print(f"    Orders delivered on time: {mean_coverage*100:.1f}%")
print(f"    Disappointed customers per 1000 orders: {(1-mean_coverage)*1000:.0f}")
print()
print(f"  Quantile Model (Smart Buffer, q=0.90):")
print(f"    Average promised ETA: {y_pred_q90.mean():.1f} min")
print(f"    Orders delivered on time: {q90_coverage*100:.1f}%")
print(f"    Disappointed customers per 1000 orders: {(1-q90_coverage)*1000:.0f}")
print()
satisfied_improvement = (q90_coverage - mean_coverage) * 1000
print(f"  The Smart Buffer model satisfies {satisfied_improvement:.0f} more customers per 1000 orders")
print(f"  by adding only {y_pred_q90.mean() - y_pred_mean.mean():.1f} extra minutes to the promised ETA.")

# %%
#  VISUALISE: SIDE-BY-SIDE COMPARISON 

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Plot 1: Predicted ETA distributions side by side
axes[0].hist(y_pred_mean, bins=50, alpha=0.6, color='steelblue',
             edgecolor='white', label=f'Mean Model (avg ETA: {y_pred_mean.mean():.1f} min)',
             density=True)
axes[0].hist(y_pred_q90, bins=50, alpha=0.6, color='tomato',
             edgecolor='white', label=f'Smart Buffer q=0.90 (avg ETA: {y_pred_q90.mean():.1f} min)',
             density=True)
axes[0].set_xlabel('Promised Delivery Time to Customer (min)')
axes[0].set_ylabel('Density')
axes[0].set_title('Distribution of Promised ETAs:\nMean Model vs Smart Buffer', fontweight='bold')
axes[0].legend(fontsize=9)

# Plot 2: On-time delivery rate by predicted ETA bucket
# For each predicted time bucket, what fraction of actual deliveries were on time?
results_df = pd.DataFrame({
    'actual': np.array(y_test),
    'pred_mean': y_pred_mean,
    'pred_q90': y_pred_q90
})

# Bin by quantile model predictions (the smart buffer)
results_df['buffer_bin'] = pd.cut(results_df['pred_q90'], bins=8)
on_time_by_bin = results_df.groupby('buffer_bin', observed=False).apply(
    lambda g: (g['actual'] <= g['pred_q90']).mean()
).reset_index()
on_time_by_bin.columns = ['buffer_bin', 'on_time_rate']
on_time_by_bin['bin_label'] = on_time_by_bin['buffer_bin'].astype(str)

bar_colors = ['tomato' if v < 0.85 else 'steelblue' for v in on_time_by_bin['on_time_rate']]
axes[1].bar(range(len(on_time_by_bin)), on_time_by_bin['on_time_rate'],
            color=bar_colors, edgecolor='white', linewidth=0.5)
axes[1].axhline(0.90, color='green', linewidth=2, linestyle='--', label='Target: 90% on-time')
axes[1].axhline(0.50, color='orange', linewidth=1.5, linestyle=':', label='Mean model baseline: ~50%')
axes[1].set_xticks(range(len(on_time_by_bin)))
axes[1].set_xticklabels([b.split(',')[0].replace('(','') + '-' +
                          b.split(',')[1].replace(']','').strip()
                          for b in on_time_by_bin['bin_label']], rotation=45, fontsize=7)
axes[1].set_ylabel('On-Time Delivery Rate')
axes[1].set_xlabel('Smart Buffer Prediction Bucket (min)')
axes[1].set_title('On-Time Rate by Smart Buffer Bucket', fontweight='bold')
axes[1].legend(fontsize=9)
axes[1].set_ylim(0, 1.05)

plt.suptitle('Business Impact: Mean Prediction vs Smart Buffer (Quantile Regression)',
             fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 13: Summary, Conclusions, and Next Steps
# 

# %%
#  FINAL SUMMARY TABLE 

summary_data = {
    'Metric': [
        'Model Type',
        'Target Quantile',
        'Training Set Size',
        'Test Set Size',
        'Number of Features',
        'CV Pinball Loss (mean)',
        'CV Pinball Loss (std)',
        'Test Pinball Loss',
        'Test Coverage Rate',
        'Baseline Pinball Loss',
        'Improvement over Baseline',
        'Customer On-Time Rate (mean model)',
        'Customer On-Time Rate (smart buffer)'
    ],
    'Value': [
        'XGBoost Quantile Regression',
        '90th Percentile',
        f'{X_train.shape[0]}',
        f'{X_test.shape[0]}',
        f'{len(FEATURE_COLS)}',
        f'{np.mean(cv_pinball_scores):.4f}',
        f'{np.std(cv_pinball_scores):.4f}',
        f'{model_pinball:.4f}',
        f'{model_coverage:.3f} (target: 0.900)',
        f'{baseline_pinball:.4f}',
        f'{((baseline_pinball - model_pinball)/baseline_pinball)*100:.1f}%',
        f'{mean_coverage*100:.1f}%',
        f'{q90_coverage*100:.1f}%'
    ]
}

summary_df = pd.DataFrame(summary_data)
print("Project Summary")
print(summary_df.to_string(index=False))

# %% [markdown]
# ## Conclusion
# 
# ### What is Built here
# 
# I built a Smart Buffer Optimizer, an XGBoost Quantile Regression model (q=0.90) that predicts the 90th percentile delivery time for any given order based on its conditions.
# 
# Unlike a standard regression model that predicts the average, this model predicts a **reliability-aware buffer**: "There is a 90% chance this order will arrive within X minutes." When X is shown to the customer as the promised ETA, approximately 9 in 10 customers receive their order on time or early.
# 
# ### What the Model Learned
# 
# From SHAP analysis, the top drivers of high delivery buffers (the "danger zone") are:
# 1. Store prep time — the single biggest controllable factor in delivery delay
# 2. Distance — longer routes need bigger buffers
# 3. The rain-traffic interaction — bad weather on congested roads compounds into worst-case scenarios
# 4. Rider experience — novice riders need meaningfully larger buffers than experienced ones
# 5. Traffic index — even without rain, high congestion inflates the 90th percentile substantially
# 
# ### Business Recommendation
# 
# The model suggests the most impactful operational intervention is **reducing store prep time** — because it is both the highest-impact feature and the most controllable one (unlike weather or traffic). Operations can target stores with high average prep times for process improvement.
# 
# ### Limitations of this model
# 
# 1. This project uses synthetic data. Real deployment requires validation on actual historical orders.
# 2. The model is not recalibrated over time. As rider behaviour, city density, and product range change, model performance will drift. Periodic retraining is essential.
# 3. We did not tune hyperparameters formally (no grid search or Bayesian optimisation). In production, this would be done rigorously.
# 4. The 90th percentile is a design choice. A more conservative app might target the 95th percentile; a more aggressive one might use the 85th. This is a business decision that the model can support but not make.
# 
# ### What I Would Do Next
# 
# 1. Hyperparameter tuning with Optuna (Bayesian optimisation) for better model performance
# 2. Temporal cross-validation — splitting train/test by time, not randomly
# 3. Building a monitoring dashboard to track coverage rate in production (if coverage drops below 85%, trigger retraining)
# 4. Exploring isotonic regression for post-hoc calibration of the coverage rate
# 5. Adding weather API data and live traffic data as real-time features


