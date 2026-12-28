import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Generate simulated daily COVID-style data for 4 states (reproducible)
np.random.seed(42)
dates = pd.date_range('2021-03-01', periods=180)
states = ['Delhi', 'Maharashtra', 'Kerala', 'Karnataka']

rows = []
for i, state in enumerate(states):
    base = 800 + i * 400
    t = np.arange(len(dates))
    # Two waves: a peak around day 60 and a smaller one around day 140
    wave1 = 6000 * np.exp(-((t - 60) ** 2) / (2 * 15 ** 2))
    wave2 = 2500 * np.exp(-((t - 140) ** 2) / (2 * 12 ** 2))
    cases = (base + wave1 * (1 + i * 0.3) + wave2 + np.random.normal(0, 150, len(t))).clip(50)
    for d, c in zip(dates, cases):
        rows.append({'Date': d, 'State': state, 'NewCases': int(c)})

df = pd.DataFrame(rows)

print("=== COVID Dataset (Simulated) ===")
print(f"Total Records: {len(df)}")
print(f"States: {states}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nTotal cases by state:")
print(df.groupby('State')['NewCases'].sum().sort_values(ascending=False))
# 7-day rolling average to smooth daily noise
df['Rolling7'] = df.groupby('State')['NewCases'].transform(lambda x: x.rolling(7).mean())

# Chart 1 - Trend lines with rolling average
plt.figure(figsize=(12, 6))
for state in states:
    s = df[df['State'] == state]
    plt.plot(s['Date'], s['Rolling7'], label=state, linewidth=2)
plt.title('Daily New Cases (7-day Rolling Average)')
plt.xlabel('Date')
plt.ylabel('New Cases')
plt.legend()
plt.tight_layout()
plt.savefig('covid_trends.png')
plt.show()
plt.close()

# Chart 2 - Total cases by state
totals = df.groupby('State')['NewCases'].sum().sort_values(ascending=False)
plt.figure(figsize=(8, 5))
totals.plot(kind='bar', color='tomato')
plt.title('Total Cases by State')
plt.xlabel('State')
plt.ylabel('Total Cases')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('covid_totals.png')
plt.show()
plt.close()

# Peak day for each state
print("\n=== Peak Day by State ===")
for state in states:
    s = df[df['State'] == state]
    peak = s.loc[s['NewCases'].idxmax()]
    print(f"{state}: {peak['NewCases']} cases on {peak['Date'].date()}")

# Weekly summary
df['Week'] = df['Date'].dt.to_period('W')
weekly = df.groupby('Week')['NewCases'].sum()
print(f"\nWorst week overall: {weekly.idxmax()} with {weekly.max():,} cases")