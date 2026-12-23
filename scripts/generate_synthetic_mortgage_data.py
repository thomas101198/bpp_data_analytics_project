#!/usr/bin/env python3
"""Generate fabricated mortgage reporting data for a DQ research prototype.

Run from anywhere: python /path/to/project/generate_synthetic_mortgage_data.py
Place this script in the project root. Outputs go to data/output/ beside it.
Dependencies: numpy, pandas (Python 3.9+). No network or real data inputs.

Design notes:
- 2022-01 to 2024-12, with 2022-2023 as a suggested reference period.
- The account CSV is a clean synthetic base, including pre-2022 accounts.
  Monthly baseline metrics use the accounts opened by each snapshot month-end.
  Balances, product and LTV bands are fixed account attributes (no repayments,
  redemptions or product switches modelled). Monthly activity and arrears are
  simulated account-level states; the account CSV retains final clean arrears.
- All rates, LTV values and proportions are fractions (0.82 = 82%). The LTV
  measure is a band-midpoint proxy, not an independently observed exact LTV.
- Reporting anomalies are injected AFTER aggregation, never into the base.
- The manifest is event-level ground truth, including normal seasonal events.
  For anomaly detection, seasonal_false_alarm is a NEGATIVE label; all other
  anomaly types are positives. Unlisted metric-months are normal.
- The should_* columns are design expectations, NOT computed detector results.
  Fixed-rule expectations assume relative MoM +/-15% for counts/rates/product
  shares and a separate required-field/non-null check for the missing value.
  A learned method is expected to use a clean historical reference, seasonal
  adjustment, a category-distribution test, and missing-data handling as needed.
  Early drift points may not be individually detectable; evaluate episode-level
  detection delay as well as point-level scores. No DQ checks are run here.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ACCOUNTS = 20_000
N_PREHISTORY = 12_000
MONTHS = pd.date_range('2022-01-01', periods=36, freq='MS')
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "output"

REGIONS = ['North England', 'Midlands', 'London', 'South England', 'Scotland', 'Wales']
REGION_PROBS = [0.22, 0.19, 0.18, 0.25, 0.10, 0.06]
PRODUCTS = ['Fixed', 'Tracker', 'SVR']
PRODUCT_PROBS = [0.62, 0.25, 0.13]
LTV_BANDS = ['0-60%', '60-75%', '75-85%', '85-95%']
LTV_MIDPOINT = dict(zip(LTV_BANDS, [0.30, 0.675, 0.80, 0.90]))
ARREARS_STATUSES = ['Up-to-date', '1-2 months', '3+ months']
CHANNELS = ['Branch', 'Online', 'Broker']
# Strong March rebound, spring peak, December trough. Repeats every year.
VOLUME_SEASON = np.array([0.86, 0.90, 1.12, 1.18, 1.15, 1.08,
                          1.00, 0.98, 1.04, 0.98, 0.89, 0.78])
# A modest reporting activity dip in winter, not an anomaly.
ACTIVE_SEASON = np.array([-0.012, -0.006, 0.003, 0.007, 0.008, 0.005,
                          0.002, 0.000, 0.003, 0.000, -0.006, -0.014])

LOG_COLUMNS = ['run_id', 'month', 'metric_name', 'rule_type', 'status',
               'rows_checked', 'rows_failed', 'threshold_used', 'run_timestamp']
MANIFEST_COLUMNS = ['month', 'metric_name', 'anomaly_type', 'description',
                    'should_fixed_rule_catch', 'should_learned_method_catch']


def proportion_column(prefix, category):
    """Create predictable column names for category proportions."""
    return f'{prefix}_{category.lower().replace(" ", "_")}_prop'


def allocate_counts(rng):
    """Allocate the exact post-2021 account total across the 36 months."""
    trend = 1.0 + 0.005 * np.arange(len(MONTHS))
    noise = rng.uniform(-0.012, 0.012, len(MONTHS))
    weights = VOLUME_SEASON[MONTHS.month.to_numpy() - 1] * trend * (1 + noise)
    quotas = (N_ACCOUNTS - N_PREHISTORY) * weights / weights.sum()
    counts = np.floor(quotas).astype(int)
    # Largest-remainder allocation keeps the total exact without changing shape.
    remaining = N_ACCOUNTS - N_PREHISTORY - counts.sum()
    order = np.argsort(-(quotas - counts), kind='stable')
    counts[order[:remaining]] += 1
    return counts


def make_account_base(rng):
    """Make fictional IDs and attributes, with a pre-existing mortgage book."""
    counts = allocate_counts(rng)
    pre_start = pd.Timestamp('2012-01-01')
    pre_end = MONTHS[0]
    pre_dates = pre_start + pd.to_timedelta(
        rng.integers(0, (pre_end - pre_start).days, N_PREHISTORY), unit='D')
    dates = [pre_dates.to_numpy()]
    for month, count in zip(MONTHS, counts):
        dates.append((month + pd.to_timedelta(
            rng.integers(0, month.days_in_month, count), unit='D')).to_numpy())
    open_dates = np.sort(np.concatenate(dates))

    accounts = pd.DataFrame({
        'account_id': [f'SYN-MTG-{i:06d}' for i in range(1, N_ACCOUNTS + 1)],
        'open_date': open_dates,
        'region': rng.choice(REGIONS, N_ACCOUNTS, p=REGION_PROBS),
        'product_subtype': rng.choice(PRODUCTS, N_ACCOUNTS, p=PRODUCT_PROBS),
        'balance': np.round(np.clip(rng.lognormal(np.log(155_000), 0.42,
                                                   N_ACCOUNTS), 35_000, 650_000), 2),
        'ltv_band': rng.choice(LTV_BANDS, N_ACCOUNTS, p=[0.12, 0.35, 0.35, 0.18]),
        # Populated with the final clean monthly state in aggregate_history().
        'arrears_status': 'Up-to-date',
        'channel': rng.choice(CHANNELS, N_ACCOUNTS, p=[0.18, 0.32, 0.50]),
    })
    return accounts


def aggregate_history(accounts, rng):
    """Aggregate clean account-level monthly snapshots (no DQ logic)."""
    rows = []
    ltv_proxy = accounts['ltv_band'].map(LTV_MIDPOINT).to_numpy()
    balances = accounts['balance'].to_numpy()
    product = accounts['product_subtype'].to_numpy()
    region = accounts['region'].to_numpy()
    opened = accounts['open_date'].to_numpy(dtype='datetime64[ns]')

    for i, month in enumerate(MONTHS):
        next_month = month + pd.offsets.MonthBegin(1)
        eligible = opened < next_month.to_datetime64()
        new = eligible & (opened >= month.to_datetime64())
        n = int(eligible.sum())
        calendar_index = month.month - 1

        # Each in-scope account receives a simulated monthly active flag and
        # arrears status. Independent reporting states keep the definition clear.
        p_active = 0.826 + ACTIVE_SEASON[calendar_index] + rng.normal(0, 0.002)
        active = rng.random(n) < p_active
        p_arrears = 0.030 + rng.normal(0, 0.0005)
        u = rng.random(n)
        statuses = np.where(u < p_arrears * 0.30, ARREARS_STATUSES[2],
                            np.where(u < p_arrears, ARREARS_STATUSES[1],
                                     ARREARS_STATUSES[0]))
        if i == len(MONTHS) - 1:
            accounts.loc[eligible, 'arrears_status'] = statuses

        row = {
            'month': month,
            'new_mortgages_count': int(new.sum()),
            # Denominator for category-distribution tests and rate context.
            'accounts_count': n,
            'balance_sum': round(float(balances[eligible].sum()), 2),
            'avg_ltv': float(ltv_proxy[eligible].mean()),
            'active_rate': float(active.mean()),
            'arrears_rate': float((statuses != ARREARS_STATUSES[0]).mean()),
        }
        for value in PRODUCTS:
            row[proportion_column('product', value)] = float((product[eligible] == value).mean())
        for value in REGIONS:
            row[proportion_column('region', value)] = float((region[eligible] == value).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index('month')


def inject_anomalies(clean):
    """Create reported metrics and their pre-specified ground-truth manifest."""
    reported = clean.copy(deep=True)
    labels = []

    def label(month, metric, kind, description, fixed, learned):
        labels.append({'month': pd.Timestamp(month), 'metric_name': metric,
                       'anomaly_type': kind, 'description': description,
                       'should_fixed_rule_catch': fixed,
                       'should_learned_method_catch': learned})

    # C: normal recurring spring rebounds. These are intentionally NOT corrupted.
    # Mark the two reference-period examples and the held-out March 2024 event.
    for year in (2022, 2023, 2024):
        month = pd.Timestamp(f'{year}-03-01')
        label(month, 'new_mortgages_count', 'seasonal_false_alarm',
              'Normal recurring March rebound after the winter trough; '
              'not a data defect.', True, False)

    # A: persistent definition-change analogue, onset in April 2024. A 22%
    # relative reduction breaches the fixed +/-15% rate band at onset; the
    # following months retain normal seasonal movements at the shifted level.
    for step, month in enumerate(pd.date_range('2024-04-01', '2024-12-01', freq='MS')):
        reported.at[month, 'active_rate'] = clean.at[month, 'active_rate'] * 0.78
        label(month, 'active_rate', 'level_shift',
              ('Definition-change onset: ' if step == 0 else 'Persistent shifted definition: ')
              + 'reported active rate is 22% below its clean value.', step == 0, True)

    # E: a missing per-month field. CSV headers are global, so an empty cell
    # represents a missing source field in this monthly snapshot.
    missing_month = pd.Timestamp('2024-06-01')
    reported.at[missing_month, 'avg_ltv'] = np.nan
    label(missing_month, 'avg_ltv', 'missing_column',
          'Required avg_ltv field missing in this monthly snapshot; represented by a null.',
          True, True)

    # B: six consecutive, relative +10% increases anchored to the June value.
    # This is a controlled reporting drift, not genuine deterioration in the base.
    previous = float(reported.at[pd.Timestamp('2024-06-01'), 'arrears_rate'])
    for step, month in enumerate(pd.date_range('2024-07-01', '2024-12-01', freq='MS'), 1):
        previous *= 1.10
        reported.at[month, 'arrears_rate'] = previous
        label(month, 'arrears_rate', 'slow_drift',
              f'Drift month {step}/6: reported arrears rate rises 10% relative to prior month.',
              False, True)

    # D: progressively reallocate reported product shares over five months.
    # Each step moves 2.4 percentage points from Fixed and 0.5 from SVR into
    # Tracker. Joint shares remain a valid composition; final total change is
    # large enough for a distribution-based test to be a useful candidate.
    # A relative +/-15% per-share band is not expected to catch any single step.
    changes = {'Fixed': -0.024, 'Tracker': 0.029, 'SVR': -0.005}
    for step, month in enumerate(pd.date_range('2024-08-01', '2024-12-01', freq='MS'), 1):
        for category, delta in changes.items():
            col = proportion_column('product', category)
            reported.at[month, col] = clean.at[month, col] + step * delta
            label(month, col, 'category_drift',
                  f'Joint product mix drift {step}/5: {category} share shifted '
                  f'{100 * step * delta:+.1f} percentage points from clean mix.', False, True)

    manifest = (pd.DataFrame(labels, columns=MANIFEST_COLUMNS)
                .sort_values(['month', 'metric_name', 'anomaly_type'])
                .reset_index(drop=True))
    return reported.reset_index(), manifest


def main():
    # Independent RNG streams prevent unrelated random draws in one stage from
    # changing the other stage's random sequence. Both derive from one seed.
    account_seed, history_seed = np.random.SeedSequence(SEED).spawn(2)
    accounts = make_account_base(np.random.default_rng(account_seed))
    clean = aggregate_history(accounts, np.random.default_rng(history_seed))
    metrics, manifest = inject_anomalies(clean)
    dq_log = pd.DataFrame(columns=LOG_COLUMNS)  # intentionally header-only

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Explicit formatting keeps exports stable across reruns in one environment.
    datasets = {
        'mortgage_accounts.csv': accounts,
        'monthly_metrics.csv': metrics,
        'dq_run_log.csv': dq_log,
        'anomalies_manifest.csv': manifest,
    }
    # Keep account balances at currency precision; rates at eight decimals.
    for name, frame in datasets.items():
        export = frame.copy()
        if 'balance' in export:
            export['balance'] = export['balance'].map(lambda x: f'{x:.2f}')
        if 'balance_sum' in export:
            export['balance_sum'] = export['balance_sum'].map(lambda x: f'{x:.2f}')
        export.to_csv(OUTPUT_DIR / name, index=False, date_format='%Y-%m-%d',
                      float_format='%.8f', na_rep='', encoding='utf-8', lineterminator='\n')
        print(f'{name}: {len(frame):,} rows, {len(frame.columns)} columns')

    print(f'\nSeed: {SEED}; output: {OUTPUT_DIR}')
    print('Manifest events (seasonal_false_alarm is normal, not a defect):')
    for kind, group in manifest.groupby('anomaly_type', sort=False):
        months = ', '.join(group['month'].dt.strftime('%Y-%m').unique())
        print(f'  {kind}: {months} ({len(group)} metric-month labels)')
    print('No DQ rules executed; dq_run_log.csv contains headers only.')


if __name__ == '__main__':
    main()
