import matplotlib.pyplot as plt
import seaborn as sns

def plot_distribution(series, title, xlabel, ylabel, bins=50, log_scale=False):
    """
    Plots a histogram distribution for a given pandas Series.
    """
    plt.figure(figsize=(10, 5))
    sns.histplot(series, bins=bins, kde=False)
    
    if log_scale:
        plt.yscale('log')
        plt.ylabel(f'{ylabel} (Log Scale)')
    else:
        plt.ylabel(ylabel)
        
    plt.title(title)
    plt.xlabel(xlabel)
    plt.show()

def plot_missing_values(df, title="Missing Values per Column"):
    """
    Plots a bar chart of missing values in a DataFrame.
    """
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    
    if missing.empty:
        print("No missing values found!")
        return
        
    plt.figure(figsize=(10, 5))
    sns.barplot(x=missing.index, y=missing.values, palette="viridis")
    plt.title(title)
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.show()
