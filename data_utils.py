# data_utils.py
# Utility functions for CORD-19 data analysis

import pandas as pd
import numpy as np
import re
from collections import Counter
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    """Class for loading and handling CORD-19 dataset"""
    
    @staticmethod
    def load_cord19_data(file_path='data/metadata.csv', sample_size=None):
        """
        Load CORD-19 metadata from CSV file
        
        Args:
            file_path (str): Path to metadata.csv file
            sample_size (int): Optional sample size for large datasets
            
        Returns:
            pandas.DataFrame: Loaded dataset
        """
        try:
            df = pd.read_csv(file_path)
            print(f"✓ Successfully loaded {len(df):,} papers from {file_path}")
            
            if sample_size and len(df) > sample_size:
                df = df.sample(n=sample_size, random_state=42)
                print(f"✓ Sampled {sample_size:,} papers for analysis")
                
            return df
            
        except FileNotFoundError:
            print(f"⚠ File not found: {file_path}")
            print("💡 Generating sample data instead...")
            return DataLoader.generate_sample_data(sample_size or 10000)
    
    @staticmethod
    def generate_sample_data(n_papers=10000):
        """
        Generate sample data that mimics CORD-19 structure
        
        Args:
            n_papers (int): Number of papers to generate
            
        Returns:
            pandas.DataFrame: Sample dataset
        """
        np.random.seed(42)
        
        # Realistic journal names
        journals = [
            "Nature", "Science", "Cell", "The Lancet", "New England Journal of Medicine",
            "PLOS ONE", "BMJ", "Journal of Virology", "Nature Medicine", 
            "Science Translational Medicine", "Proceedings of the National Academy of Sciences",
            "Cell Host & Microbe", "Nature Communications", "eLife", "mBio", "Vaccine",
            "Antiviral Research", "Journal of Infectious Diseases", "Clinical Infectious Diseases",
            "The Lancet Infectious Diseases", "Emerging Infectious Diseases"
        ]
        
        # Data sources
        sources = ["PMC", "Medline", "bioRxiv", "medRxiv", "ArXiv", "WHO", "CZI"]
        
        # COVID-19 related keywords for realistic titles
        covid_keywords = [
            "COVID-19", "SARS-CoV-2", "coronavirus", "pandemic", "vaccine", 
            "treatment", "epidemiology", "transmission", "variants", "immunity",
            "antiviral", "clinical trial", "public health", "diagnosis", "prevention",
            "lockdown", "social distancing", "mask", "ventilator", "ICU"
        ]
        
        # Research themes
        themes = [
            "vaccine efficacy and safety", "treatment protocols", "epidemiological modeling",
            "genomic sequencing", "clinical outcomes", "public health interventions",
            "antiviral drug development", "diagnostic testing", "long COVID effects",
            "transmission dynamics", "variant analysis", "immune response",
            "hospital management", "mental health impacts", "economic effects"
        ]
        
        # Generate realistic data
        data = {
            'cord_uid': [f'cord-{i:06d}' for i in range(n_papers)],
            'title': [
                f"{np.random.choice(covid_keywords)} {np.random.choice(['study of', 'analysis of', 'research on', 'investigation into'])}"
                f" {np.random.choice(themes)}: "
                f"{np.random.choice(['A', 'An']) + ' ' if np.random.random() < 0.3 else ''}"
                f"{np.random.choice(['systematic review', 'meta-analysis', 'cohort study', 'randomized trial', 'observational study', 'case series'])}"
                for i in range(n_papers)
            ],
            'abstract': [
                f"Background: {np.random.choice(['This study', 'We', 'Researchers'])} investigated "
                f"{np.random.choice(covid_keywords).lower()} related to {np.random.choice(themes)}. "
                f"Methods: Data from {np.random.randint(50, 10000)} {np.random.choice(['patients', 'subjects', 'participants', 'samples'])} "
                f"were analyzed using {np.random.choice(['statistical', 'computational', 'epidemiological', 'clinical'])} methods. "
                f"Results: {np.random.choice(['Significant', 'Notable', 'Important'])} findings include "
                f"{np.random.choice(['improved outcomes', 'reduced transmission', 'effective treatment', 'strong correlation', 'clear association'])}. "
                f"Conclusions: These results {np.random.choice(['contribute to', 'advance', 'improve'])} our understanding of "
                f"{np.random.choice(['SARS-CoV-2', 'COVID-19', 'pandemic response', 'public health measures'])}."
                for i in range(n_papers)
            ],
            'journal': np.random.choice(journals, n_papers, p=np.random.dirichlet(np.ones(len(journals)))),
            'authors': [
                '; '.join([
                    f"{np.random.choice(['Smith', 'Johnson', 'Brown', 'Davis', 'Wilson', 'Miller', 'Taylor', 'Anderson', 'Thomas', 'Jackson'])}, "
                    f"{np.random.choice(['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'J', 'K'])}.{np.random.choice(['A', 'B', 'C', 'D', 'E'])}"
                    for j in range(np.random.randint(1, 8))
                ]) for i in range(n_papers)
            ],
            'source_x': np.random.choice(sources, n_papers),
            'publish_time': [
                datetime(2019, 12, 1) + timedelta(
                    days=np.random.exponential(200)  # More papers in recent times
                ) for _ in range(n_papers)
            ]
        }
        
        df = pd.DataFrame(data)
        
        # Ensure dates are within reasonable range
        max_date = datetime(2023, 12, 31)
        df.loc[df['publish_time'] > max_date, 'publish_time'] = max_date
        
        # Add realistic missing values
        missing_abstract = np.random.choice(df.index, size=int(0.12 * n_papers), replace=False)
        df.loc[missing_abstract, 'abstract'] = np.nan
        
        missing_journal = np.random.choice(df.index, size=int(0.06 * n_papers), replace=False)
        df.loc[missing_journal, 'journal'] = np.nan
        
        missing_authors = np.random.choice(df.index, size=int(0.03 * n_papers), replace=False)
        df.loc[missing_authors, 'authors'] = np.nan
        
        print(f"✓ Generated {n_papers:,} sample papers with realistic COVID-19 research data")
        return df

class DataCleaner:
    """Class for cleaning and preparing CORD-19 data"""
    
    @staticmethod
    def clean_dataset(df, drop_missing_title=True, drop_missing_date=True):
        """
        Clean and prepare dataset for analysis
        
        Args:
            df (pandas.DataFrame): Raw dataset
            drop_missing_title (bool): Remove rows with missing titles
            drop_missing_date (bool): Remove rows with missing dates
            
        Returns:
            pandas.DataFrame: Cleaned dataset
        """
        df_clean = df.copy()
        original_size = len(df_clean)
        
        # Convert publish_time to datetime
        if not pd.api.types.is_datetime64_any_dtype(df_clean['publish_time']):
            df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
        
        # Extract temporal features
        df_clean['year'] = df_clean['publish_time'].dt.year
        df_clean['month'] = df_clean['publish_time'].dt.month
        df_clean['day_of_year'] = df_clean['publish_time'].dt.dayofyear
        
        # Create text-based features
        df_clean['title_word_count'] = df_clean['title'].fillna('').apply(DataCleaner._count_words)
        df_clean['abstract_word_count'] = df_clean['abstract'].fillna('').apply(DataCleaner._count_words)
        df_clean['author_count'] = df_clean['authors'].fillna('').apply(DataCleaner._count_authors)
        
        # Handle missing values
        if drop_missing_title:
            df_clean = df_clean.dropna(subset=['title'])
        
        if drop_missing_date:
            df_clean = df_clean.dropna(subset=['publish_time', 'year'])
        
        # Remove invalid years
        current_year = datetime.now().year
        df_clean = df_clean[(df_clean['year'] >= 1990) & (df_clean['year'] <= current_year)]
        
        # Clean text fields
        df_clean['title'] = df_clean['title'].str.strip()
        df_clean['journal'] = df_clean['journal'].str.strip()
        
        print(f"✓ Data cleaning completed:")
        print(f"  • Original size: {original_size:,} papers")
        print(f"  • Cleaned size: {len(df_clean):,} papers")
        print(f"  • Removed: {original_size - len(df_clean):,} papers ({((original_size - len(df_clean))/original_size)*100:.1f}%)")
        
        return df_clean
    
    @staticmethod
    def _count_words(text):
        """Count words in text string"""
        if pd.isna(text) or text == '':
            return 0
        return len(str(text).split())
    
    @staticmethod
    def _count_authors(author_string):
        """Count authors from author string"""
        if pd.isna(author_string) or author_string == '':
            return 0
        return len(author_string.split(';'))

class TextAnalyzer:
    """Class for text analysis operations"""
    
    @staticmethod
    def get_word_frequency(text_series, top_n=20, min_length=3, remove_covid_terms=False):
        """
        Get word frequency from text series
        
        Args:
            text_series (pandas.Series): Series of text data
            top_n (int): Number of top words to return
            min_length (int): Minimum word length
            remove_covid_terms (bool): Remove common COVID-19 terms
            
        Returns:
            list: List of tuples (word, frequency)
        """
        # Combine all text
        text = ' '.join(text_series.dropna().astype(str).str.lower())
        
        # Extract words using regex
        words = re.findall(r'\b[a-z]+\b', text)
        
        # Standard stop words
        stop_words = {
            'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
            'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has',
            'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
            'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
            'their', 'them', 'his', 'her', 'its', 'our', 'your', 'from', 'up', 'out', 'if',
            'about', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'between',
            'can', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such',
            'only', 'own', 'same', 'so', 'than', 'too', 'very', 'just', 'now', 'also'
        }
        
        # COVID-19 specific terms (optional removal)
        if remove_covid_terms:
            covid_stop_words = {
                'covid', 'coronavirus', 'sars', 'cov', 'pandemic', 'virus', 'disease',
                'patients', 'study', 'analysis', 'research', 'clinical', 'trial'
            }
            stop_words.update(covid_stop_words)
        
        # Filter words
        filtered_words = [
            word for word in words 
            if word not in stop_words 
            and len(word) >= min_length 
            and not word.isdigit()
        ]
        
        return Counter(filtered_words).most_common(top_n)
    
    @staticmethod
    def extract_keywords(text_series, method='frequency', top_n=10):
        """
        Extract keywords from text using different methods
        
        Args:
            text_series (pandas.Series): Series of text data
            method (str): Extraction method ('frequency', 'tfidf')
            top_n (int): Number of keywords to extract
            
        Returns:
            list: List of keywords
        """
        if method == 'frequency':
            word_freq = TextAnalyzer.get_word_frequency(text_series, top_n=top_n)
            return [word for word, freq in word_freq]
        
        elif method == 'tfidf':
            try:
                from sklearn.feature_extraction.text import TfidfVectorizer
                
                # Prepare documents
                documents = text_series.dropna().astype(str).tolist()
                
                # Create TF-IDF vectors
                vectorizer = TfidfVectorizer(
                    max_features=top_n * 3,
                    stop_words='english',
                    ngram_range=(1, 2),  # Include bigrams
                    min_df=2,  # Ignore terms that appear in less than 2 documents
                    max_df=0.95  # Ignore terms that appear in more than 95% of documents
                )
                
                tfidf_matrix = vectorizer.fit_transform(documents)
                feature_names = vectorizer.get_feature_names_out()
                
                # Get average TF-IDF scores
                mean_scores = np.array(tfidf_matrix.mean(axis=0)).flatten()
                
                # Get top keywords
                top_indices = mean_scores.argsort()[-top_n:][::-1]
                keywords = [feature_names[i] for i in top_indices]
                
                return keywords
                
            except ImportError:
                print("⚠ scikit-learn not available, falling back to frequency method")
                return TextAnalyzer.extract_keywords(text_series, method='frequency', top_n=top_n)
        
        else:
            raise ValueError("Method must be 'frequency' or 'tfidf'")

class DataAnalyzer:
    """Class for statistical analysis operations"""
    
    @staticmethod
    def analyze_temporal_patterns(df, date_col='publish_time', freq='M'):
        """
        Analyze temporal patterns in the data
        
        Args:
            df (pandas.DataFrame): Dataset
            date_col (str): Date column name
            freq (str): Frequency for grouping ('D', 'M', 'Y')
            
        Returns:
            pandas.DataFrame: Temporal analysis results
        """
        df_temp = df.copy()
        df_temp['period'] = df_temp[date_col].dt.to_period(freq)
        
        # Basic temporal statistics
        temporal_stats = df_temp.groupby('period').agg({
            'cord_uid': 'count',
            'title_word_count': 'mean',
            'abstract_word_count': 'mean',
            'author_count': 'mean'
        }).rename(columns={'cord_uid': 'publication_count'})
        
        return temporal_stats
    
    @staticmethod
    def analyze_journal_impact(df, min_papers=10):
        """
        Analyze journal publishing patterns
        
        Args:
            df (pandas.DataFrame): Dataset
            min_papers (int): Minimum papers per journal for analysis
            
        Returns:
            pandas.DataFrame: Journal analysis results
        """
        journal_stats = df.groupby('journal').agg({
            'cord_uid': 'count',
            'title_word_count': 'mean',
            'abstract_word_count': 'mean',
            'author_count': 'mean',
            'year': ['min', 'max']
        })
        
        # Flatten column names
        journal_stats.columns = ['_'.join(col).strip() for col in journal_stats.columns]
        journal_stats = journal_stats.rename(columns={'cord_uid_count': 'paper_count'})
        
        # Filter journals with minimum papers
        journal_stats = journal_stats[journal_stats['paper_count'] >= min_papers]
        
        # Calculate additional metrics
        journal_stats['years_active'] = journal_stats['year_max'] - journal_stats['year_min'] + 1
        journal_stats['papers_per_year'] = journal_stats['paper_count'] / journal_stats['years_active']
        
        return journal_stats.sort_values('paper_count', ascending=False)
    
    @staticmethod
    def analyze_collaboration_patterns(df):
        """
        Analyze author collaboration patterns
        
        Args:
            df (pandas.DataFrame): Dataset
            
        Returns:
            dict: Collaboration analysis results
        """
        collaboration_stats = {
            'total_papers': len(df),
            'papers_with_authors': df['author_count'].gt(0).sum(),
            'single_author_papers': df['author_count'].eq(1).sum(),
            'multi_author_papers': df['author_count'].gt(1).sum(),
            'avg_authors_per_paper': df['author_count'].mean(),
            'median_authors_per_paper': df['author_count'].median(),
            'max_authors_per_paper': df['author_count'].max(),
            'collaboration_rate': df['author_count'].gt(1).mean()
        }
        
        # Author count distribution
        author_distribution = df['author_count'].value_counts().sort_index()
        collaboration_stats['author_count_distribution'] = author_distribution.to_dict()
        
        return collaboration_stats
    
    @staticmethod
    def generate_summary_report(df):
        """
        Generate comprehensive summary report
        
        Args:
            df (pandas.DataFrame): Dataset
            
        Returns:
            dict: Summary report
        """
        report = {
            'dataset_overview': {
                'total_papers': len(df),
                'date_range': f"{df['publish_time'].min().strftime('%Y-%m-%d')} to {df['publish_time'].max().strftime('%Y-%m-%d')}",
                'unique_journals': df['journal'].nunique(),
                'data_sources': df['source_x'].nunique(),
                'years_covered': df['year'].nunique()
            },
            'content_analysis': {
                'avg_title_length': df['title_word_count'].mean(),
                'avg_abstract_length': df[df['abstract_word_count'] > 0]['abstract_word_count'].mean() if df['abstract_word_count'].sum() > 0 else 0,
                'papers_with_abstracts': df['abstract_word_count'].gt(0).sum(),
                'abstract_completion_rate': df['abstract_word_count'].gt(0).mean()
            },
            'temporal_patterns': {
                'peak_year': df['year'].value_counts().idxmax(),
                'peak_year_count': df['year'].value_counts().max(),
                'most_recent_papers': df[df['year'] == df['year'].max()].shape[0],
                'publication_trend': 'increasing' if df['year'].value_counts().sort_index().iloc[-1] > df['year'].value_counts().sort_index().iloc[0] else 'decreasing'
            },
            'publication_patterns': {
                'top_journal': df['journal'].value_counts().index[0] if len(df) > 0 else None,
                'top_journal_count': df['journal'].value_counts().iloc[0] if len(df) > 0 else 0,
                'primary_source': df['source_x'].value_counts().index[0],
                'source_diversity': df['source_x'].nunique()
            }
        }
        
        return report

def create_sample_config():
    """
    Create sample configuration for the application
    
    Returns:
        dict: Configuration dictionary
    """
    config = {
        'data': {
            'file_path': 'data/metadata.csv',
            'sample_size': 10000,
            'use_cache': True
        },
        'analysis': {
            'min_word_length': 3,
            'top_words': 20,
            'min_journal_papers': 10,
            'remove_covid_terms': False
        },
        'visualization': {
            'figure_size': (12, 8),
            'color_palette': 'husl',
            'dpi': 300
        },
        'streamlit': {
            'page_title': 'CORD-19 Data Explorer',
            'page_icon': '🦠',
            'layout': 'wide'
        }
    }
    return config

# Example usage and testing functions
def test_data_utilities():
    """Test the data utility functions"""
    print("Testing Data Utilities")
    print("=" * 50)
    
    # Test data loading
    print("\n1. Testing Data Loading...")
    loader = DataLoader()
    df = loader.generate_sample_data(1000)
    print(f"Generated {len(df)} sample papers")
    
    # Test data cleaning
    print("\n2. Testing Data Cleaning...")
    cleaner = DataCleaner()
    df_clean = cleaner.clean_dataset(df)
    print(f"Cleaned dataset has {len(df_clean)} papers")
    
    # Test text analysis
    print("\n3. Testing Text Analysis...")
    analyzer = TextAnalyzer()
    word_freq = analyzer.get_word_frequency(df_clean['title'], top_n=10)
    print("Top 10 words in titles:")
    for word, freq in word_freq:
        print(f"  {word}: {freq}")
    
    # Test data analysis
    print("\n4. Testing Data Analysis...")
    data_analyzer = DataAnalyzer()
    summary = data_analyzer.generate_summary_report(df_clean)
    print(f"Analysis complete. Dataset covers {summary['dataset_overview']['years_covered']} years")
    
    print("\n✓ All tests completed successfully!")

if __name__ == "__main__":
    test_data_utilities()
            '