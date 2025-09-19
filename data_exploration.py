Data Exploration and Analysis
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import Counter
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

print("CORD-19 Data Analysis")
print("====================")
print()

# Part 1: Data Loading and Basic Exploration
print("Part 1: Data Loading and Basic Exploration")
print("-" * 40)

def create_sample_data():
    """
    Creates sample data that mimics the CORD-19 dataset structure
    This is for demonstration purposes when the actual dataset isn't available
    """
    np.random.seed(42)
    
    # Sample journals
    journals = [
        "Nature", "Science", "Cell", "The Lancet", "NEJM", "PLOS ONE", 
        "BMJ", "Journal of Virology", "Nature Medicine", "Science Translational Medicine",
        "Proceedings of the National Academy of Sciences", "Cell Host & Microbe",
        "Nature Communications", "eLife", "mBio", "Vaccine", "Antiviral Research"
    ]
    
    # Sample sources
    sources = ["PMC", "Medline", "bioRxiv", "medRxiv", "ArXiv", "WHO"]
    
    # Keywords for generating realistic titles
    covid_keywords = [
        "COVID-19", "SARS-CoV-2", "coronavirus", "pandemic", "vaccine", 
        "treatment", "epidemiology", "transmission", "variants", "immunity",
        "antiviral", "clinical trial", "public health", "diagnosis", "prevention"
    ]
    
    # Generate sample data
    n_papers = 10000
    data = {
        'cord_uid': [f'cord_{i:06d}' for i in range(n_papers)],
        'title': [
            f"{np.random.choice(covid_keywords)} {np.random.choice(['study', 'analysis', 'research', 'investigation'])}: " +
            np.random.choice([
                "Vaccine efficacy and safety analysis", 
                "Treatment protocols for severe cases", 
                "Epidemiological study of transmission patterns",
                "Genomic analysis of viral variants", 
                "Clinical trials of therapeutic interventions", 
                "Public health measures effectiveness",
                "Antiviral drug development research", 
                "Diagnostic method validation", 
                "Long COVID effects and management",
                "Community transmission dynamics study"
            ]) for i in range(n_papers)
        ],
        'abstract': [
            f"Background: This study investigates {np.random.choice(covid_keywords).lower()} related research. " +
            f"Methods: We analyzed data from {np.random.randint(100, 10000)} subjects using statistical methods. " +
            f"Results: Our findings show significant correlations and provide new insights. " +
            f"Conclusions: These results contribute to our understanding of SARS-CoV-2 and COVID-19 management."
            for i in range(n_papers)
        ],
        'journal': np.random.choice(journals, n_papers, p=np.random.dirichlet(np.ones(len(journals)))),
        'authors': [
            '; '.join([f"Author{j}_{i}, {np.random.choice(['MD', 'PhD', 'MD PhD'])}" 
                      for j in range(np.random.randint(1, 8))]) 
            for i in range(n_papers)
        ],
        'source_x': np.random.choice(sources, n_papers),
        'publish_time': pd.date_range(
            start='2019-12-01', 
            end='2023-12-31', 
            periods=n_papers
        )
    }
    
    df = pd.DataFrame(data)
    
    # Add some missing values to simulate real data issues
    missing_abstract_indices = np.random.choice(df.index, size=int(0.15 * n_papers), replace=False)
    df.loc[missing_abstract_indices, 'abstract'] = np.nan
    
    missing_journal_indices = np.random.choice(df.index, size=int(0.08 * n_papers), replace=False)
    df.loc[missing_journal_indices, 'journal'] = np.nan
    
    missing_author_indices = np.random.choice(df.index, size=int(0.05 * n_papers), replace=False)
    df.loc[missing_author_indices, 'authors'] = np.nan
    
    return df

# Load the data (using sample data for demonstration)
print("Loading dataset...")
try:
    # Try to load real CORD-19 data
    df = pd.read_csv('metadata.csv')
    print("✓ Loaded real CORD-19 metadata.csv")
except FileNotFoundError:
    # Use sample data if real data not available
    df = create_sample_data()
    print("✓ Generated sample data (CORD-19 structure)")

print(f"Dataset loaded successfully!")
print()

# Basic data exploration
print("Basic Data Information:")
print(f"Dataset shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
print()

print("First 5 rows:")
print(df.head())
print()

print("Column information:")
print(df.info())
print()

print("Data types:")
for col in df.columns:
    print(f"  {col}: {df[col].dtype}")
print()

# Part 2: Data Cleaning and Preparation
print("\nPart 2: Data Cleaning and Preparation")
print("-" * 40)

print("Missing values analysis:")
missing_values = df.isnull().sum()
missing_percentages = (df.isnull().sum() / len(df)) * 100

missing_summary = pd.DataFrame({
    'Column': missing_values.index,
    'Missing Count': missing_values.values,
    'Missing Percentage': missing_percentages.values
}).sort_values('Missing Count', ascending=False)

print(missing_summary[missing_summary['Missing Count'] > 0])
print()

# Clean and prepare data
print("Cleaning and preparing data...")
df_clean = df.copy()

# Convert publish_time to datetime
if not pd.api.types.is_datetime64_any_dtype(df_clean['publish_time']):
    df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')

# Extract year from publication date
df_clean['year'] = df_clean['publish_time'].dt.year
df_clean['month'] = df_clean['publish_time'].dt.month

# Create word counts for text analysis
def safe_word_count(text):
    if pd.isna(text):
        return 0
    return len(str(text).split())

df_clean['title_word_count'] = df_clean['title'].apply(safe_word_count)
df_clean['abstract_word_count'] = df_clean['abstract'].apply(safe_word_count)

# Remove rows with critical missing information
df_clean = df_clean.dropna(subset=['title', 'year'])

print(f"✓ Cleaned dataset shape: {df_clean.shape[0]:,} rows × {df_clean.shape[1]} columns")
print(f"✓ Removed {df.shape[0] - df_clean.shape[0]:,} rows with missing critical information")
print()

# Part 3: Data Analysis and Visualizations
print("\nPart 3: Data Analysis and Visualizations")
print("-" * 40)

# 1. Publications over time
print("1. Analyzing publications over time...")
yearly_counts = df_clean['year'].value_counts().sort_index()
print(f"Publication years range: {yearly_counts.index.min()} - {yearly_counts.index.max()}")
print(f"Peak year: {yearly_counts.idxmax()} with {yearly_counts.max():,} publications")

# Plot publications over time
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
yearly_counts.plot(kind='line', marker='o', linewidth=2, markersize=6)
plt.title('Publications by Year', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Number of Publications')
plt.grid(True, alpha=0.3)

# Monthly distribution for recent years (if applicable)
plt.subplot(1, 2, 2)
recent_years = df_clean[df_clean['year'] >= 2020]['month'].value_counts().sort_index()
recent_years.plot(kind='bar', color='coral', alpha=0.7)
plt.title('Monthly Distribution (2020+)', fontsize=14, fontweight='bold')
plt.xlabel('Month')
plt.ylabel('Number of Publications')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
print()

# 2. Top journals analysis
print("2. Analyzing top journals...")
top_journals = df_clean['journal'].value_counts().head(15)
print("Top 10 journals by publication count:")
for i, (journal, count) in enumerate(top_journals.head(10).items(), 1):
    print(f"  {i:2d}. {journal}: {count:,} papers")

# Plot top journals
plt.figure(figsize=(14, 8))
plt.subplot(2, 1, 1)
top_journals.plot(kind='barh', color='skyblue', alpha=0.8)
plt.title('Top 15 Journals by Publication Count', fontsize=14, fontweight='bold')
plt.xlabel('Number of Publications')

# Journal diversity over time
plt.subplot(2, 1, 2)
journal_diversity = df_clean.groupby('year')['journal'].nunique()
journal_diversity.plot(kind='line', marker='s', color='green', linewidth=2)
plt.title('Journal Diversity Over Time', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Number of Unique Journals')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
print()

# 3. Source analysis
print("3. Analyzing data sources...")
source_counts = df_clean['source_x'].value_counts()
print("Publications by source:")
for source, count in source_counts.items():
    print(f"  {source}: {count:,} papers ({count/len(df_clean)*100:.1f}%)")

# Plot source distribution
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
source_counts.plot(kind='pie', autopct='%1.1f%%', startangle=90)
plt.title('Distribution by Source', fontsize=14, fontweight='bold')
plt.ylabel('')

plt.subplot(1, 2, 2)
source_counts.plot(kind='bar', color='lightgreen', alpha=0.7)
plt.title('Publications by Source', fontsize=14, fontweight='bold')
plt.xlabel('Source')
plt.ylabel('Number of Publications')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
print()

# 4. Text analysis
print("4. Performing text analysis...")

def get_word_frequency(text_series, top_n=20, min_length=3):
    """Extract word frequency from text series"""
    # Combine all text
    text = ' '.join(text_series.dropna().astype(str).str.lower())
    
    # Extract words (remove punctuation and numbers)
    words = re.findall(r'\b[a-z]+\b', text)
    
    # Remove common stop words
    stop_words = {
        'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
        'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
        'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
        'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
        'their', 'them', 'his', 'her', 'its', 'our', 'your', 'from', 'up', 'out', 'if',
        'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below'
    }
    
    # Filter words
    filtered_words = [word for word in words 
                     if word not in stop_words and len(word) >= min_length]
    
    return Counter(filtered_words).most_common(top_n)

# Analyze title words
print("Most frequent words in titles:")
title_words = get_word_frequency(df_clean['title'], top_n=15)
for i, (word, count) in enumerate(title_words, 1):
    print(f"  {i:2d}. {word}: {count:,} occurrences")

# Plot word frequencies
plt.figure(figsize=(14, 10))

plt.subplot(2, 2, 1)
words, counts = zip(*title_words)
plt.barh(range(len(words)), counts, color='lightcoral')
plt.yticks(range(len(words)), words)
plt.xlabel('Frequency')
plt.title('Most Common Words in Titles', fontweight='bold')
plt.gca().invert_yaxis()

# Abstract word analysis (if available)
if df_clean['abstract'].notna().sum() > 0:
    abstract_words = get_word_frequency(df_clean['abstract'], top_n=15)
    words_abs, counts_abs = zip(*abstract_words)
    
    plt.subplot(2, 2, 2)
    plt.barh(range(len(words_abs)), counts_abs, color='lightblue')
    plt.yticks(range(len(words_abs)), words_abs)
    plt.xlabel('Frequency')
    plt.title('Most Common Words in Abstracts', fontweight='bold')
    plt.gca().invert_yaxis()

# Text length analysis
plt.subplot(2, 2, 3)
df_clean['title_word_count'].hist(bins=30, alpha=0.7, color='gold')
plt.xlabel('Title Word Count')