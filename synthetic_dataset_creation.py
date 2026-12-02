import pandas as pd
import numpy as np

# Set seed for reproducible results
np.random.seed(42)
n_samples = 10  # 10 rows

# Build explicitly typed arrays/series for each of the 50 columns
data = {
    'Index': pd.Series(np.arange(1, n_samples + 1), dtype='int64'),
    'Address': [f"0x{''.join(np.random.choice(list('0123456789abcdef'), 40))}" for _ in range(n_samples)],
    'FLAG': pd.Series(np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3]), dtype='int64'),
    'Avg_min_between_sent_tnx': pd.Series(np.round(np.random.exponential(scale=1500.0, size=n_samples), 2), dtype='float64'),
    'Avg_min_between_received_tnx': pd.Series(np.round(np.random.exponential(scale=2000.0, size=n_samples), 2), dtype='float64'),
    'Time_Diff_between_first_and_last_(Mins)': pd.Series(np.round(np.random.uniform(10, 500000, size=n_samples), 2), dtype='float64'),
    'Sent_tnx': pd.Series(np.random.randint(0, 500, size=n_samples), dtype='int64'),
    'Received_Tnx': pd.Series(np.random.randint(0, 500, size=n_samples), dtype='int64'),
    'Number_of_Created_Contracts': pd.Series(np.random.choice([0, 1, 2, 5], size=n_samples, p=[0.85, 0.1, 0.03, 0.02]), dtype='int64'),
    'Unique_Received_From_Addresses': pd.Series(np.random.randint(0, 100, size=n_samples), dtype='int64'),
    'Unique_Sent_To_Addresses': pd.Series(np.random.randint(0, 100, size=n_samples), dtype='int64'),
    'min_value_received': pd.Series(np.round(np.random.uniform(0.01, 100.0, size=n_samples), 4), dtype='float64'),
    'max_value_received': pd.Series(np.round(np.random.uniform(100.0, 10000.0, size=n_samples), 4), dtype='float64'),
    'avg_val_received': pd.Series(np.round(np.random.uniform(1.0, 1000.0, size=n_samples), 4), dtype='float64'),
    'min_val_sent': pd.Series(np.round(np.random.uniform(0.01, 50.0, size=n_samples), 4), dtype='float64'),
    'max_val_sent': pd.Series(np.round(np.random.uniform(50.0, 5000.0, size=n_samples), 4), dtype='float64'),
    'avg_val_sent': pd.Series(np.round(np.random.uniform(1.0, 500.0, size=n_samples), 4), dtype='float64'),
    'min_value_sent_to_contract': pd.Series(np.zeros(n_samples), dtype='float64'),
    'max_val_sent_to_contract': pd.Series(np.zeros(n_samples), dtype='float64'),
    'avg_value_sent_to_contract': pd.Series(np.zeros(n_samples), dtype='float64'),
    'total_transactions_(including_tnx_to_create_contract)': pd.Series(np.random.randint(1, 1000, size=n_samples), dtype='int64'),
    'total_Ether_sent': pd.Series(np.round(np.random.uniform(0.0, 50000.0, size=n_samples), 4), dtype='float64'),
    'total_ether_received': pd.Series(np.round(np.random.uniform(0.0, 50000.0, size=n_samples), 4), dtype='float64'),
    'total_ether_sent_contracts': pd.Series(np.round(np.random.uniform(0.0, 1000.0, size=n_samples), 4), dtype='float64'),
    'total_ether_balance': pd.Series(np.round(np.random.uniform(0.0, 1000.0, size=n_samples), 4), dtype='float64'),
    'Total_ERC20_tnxs': pd.Series(np.random.randint(0, 200, size=n_samples), dtype='int64'),
    'ERC20_total_Ether_received': pd.Series(np.round(np.random.uniform(0.0, 100000.0, size=n_samples), 4), dtype='float64'),
    'ERC20_total_ether_sent': pd.Series(np.round(np.random.uniform(0.0, 100000.0, size=n_samples), 4), dtype='float64'),
    'ERC20_total_Ether_sent_contract': pd.Series(np.round(np.random.uniform(0.0, 1000.0, size=n_samples), 4), dtype='float64'),
    'ERC20_uniq_sent_addr': pd.Series(np.random.randint(0, 50, size=n_samples), dtype='int64'),
    'ERC20_uniq_rec_addr': pd.Series(np.random.randint(0, 50, size=n_samples), dtype='int64'),
    'ERC20_uniq_sent_addr.1': pd.Series(np.random.randint(0, 50, size=n_samples), dtype='int64'),
    'ERC20_uniq_rec_contract_addr': pd.Series(np.random.randint(0, 50, size=n_samples), dtype='int64'),
    'ERC20_avg_time_between_sent_tnx': pd.Series(np.zeros(n_samples), dtype='float64'),
    'ERC20_avg_time_between_rec_tnx': pd.Series(np.zeros(n_samples), dtype='float64'),
    'ERC20_avg_time_between_rec_2_tnx': pd.Series(np.zeros(n_samples), dtype='float64'),
    'ERC20_avg_time_between_contract_tnx': pd.Series(np.zeros(n_samples), dtype='float64'),
    'ERC20_min_val_rec': pd.Series(np.round(np.random.uniform(0.0, 50.0, size=n_samples), 4), dtype='float64'),
    'ERC20_max_val_rec': pd.Series(np.round(np.random.uniform(50.0, 10000.0, size=n_samples), 4), dtype='float64'),
    'ERC20_avg_val_rec': pd.Series(np.round(np.random.uniform(1.0, 1000.0, size=n_samples), 4), dtype='float64'),
    'ERC20_min_val_sent': pd.Series(np.round(np.random.uniform(0.0, 50.0, size=n_samples), 4), dtype='float64'),
    'ERC20_max_val_sent': pd.Series(np.round(np.random.uniform(50.0, 10000.0, size=n_samples), 4), dtype='float64'),
    'ERC20_avg_val_sent': pd.Series(np.round(np.random.uniform(1.0, 1000.0, size=n_samples), 4), dtype='float64'),
    'ERC20_min_val_sent_contract': pd.Series(np.zeros(n_samples), dtype='float64'),
    'ERC20_max_val_sent_contract': pd.Series(np.zeros(n_samples), dtype='float64'),
    'ERC20_avg_val_sent_contract': pd.Series(np.zeros(n_samples), dtype='float64'),
    'ERC20_uniq_sent_token_name': pd.Series(np.random.randint(0, 10, size=n_samples), dtype='int64'),
    'ERC20_uniq_rec_token_name': pd.Series(np.random.randint(0, 10, size=n_samples), dtype='int64'),
    'ERC20_most_sent_token_type': pd.Series(np.random.choice(['USDT', 'USDC', 'DAI', 'WBTC', 'UNI', 'LINK', 'None'], size=n_samples), dtype='str'),
    'ERC20_most_rec_token_type': pd.Series(np.random.choice(['USDT', 'USDC', 'DAI', 'WBTC', 'UNI', 'LINK', 'None'], size=n_samples), dtype='str')
}

# Create DataFrame and explicitly write to file
df_synthetic = pd.DataFrame(data)

# Export using openpyxl engine
with pd.ExcelWriter('synthetic_testing_clean_10.xlsx', engine='openpyxl') as writer:
    df_synthetic.to_excel(writer, index=False, sheet_name='Sheet1')

print("Successfully generated clean 10-row dataset!")