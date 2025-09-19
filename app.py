import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
from datetime import datetime
import numpy as np
from wordcloud import WordCloud
import plotly.express as px
import plotly.graph_objects as go

# Set page config
st.set_page_config(
    page_title="CORD-19 Data Explorer",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_sample_data():
    """Create sample data that mimics the CORD-19 dataset structure"""
    np.random.seed(42)
    
    # Sample journals
    journals = [
        "Nature", "Science", "Cell", "The Lancet", "NEJM", "PLOS ONE", 
        "BMJ", "Journal of Virology", "Nature Medicine", "Science Translational Medicine",
        "Proceedings of the National Academy of Sciences", "Cell Host & Microbe",
        "Nature Communications", "eLife", "mBio"
    ]
    
    # Sample sources
    sources = ["PMC", "Medline", "bioRxiv", "medRxiv", "ArXiv", "WHO"]
    
    # Generate sample data
    n_papers = 5000
    data = {
        'cord_uid': [f'cord_{i:06d}' for i in range(n_papers)],
        'title': [
            f"COVID-19 research study {i}: " + np.random.choice([
                "Vaccine efficacy analysis", "Treatment protocols", "Epidemiological study",
                "Genomic analysis", "Clinical trials", "Public health measures",
                "Antiviral research", "Diagnostic methods", "Long COVID effects",
                "Transmission dynamics"
            ]) for i in range(n_papers)
        ],
        'abstract': [
            f"This study investigates COVID-19 related research topic {i}. " +
            "We analyzed data from multiple sources and found significant results. " +
            "Our findings contribute to the understanding of SARS-CoV-2." 
            for i in range(n_papers)
        ],
        'journal': np.random.choice(journals, n_papers),
        'authors': [
            '; '.join([f"Author{j}_{i}" for j in range(np.random.randint(1, 6))]) 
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
    
    # Add some missing values to simulate real data
    missing_indices = np.random.choice(df.index, size=int(0.1 * n_papers), replace=False)
    df.loc[missing_indices, 'abstract'] = np.nan
    
    missing_journal_indices = np.random.choice(df.index, size=int(0.05 * n_papers), replace=False)
    df.loc[missing_journal_indices, 'journal'] = np.nan
    
    return df

def clean_data(df):
    """Clean and prepare the data for analysis"""
    # Create a copy
    df_clean = df.copy()
    
    # Convert publish_time to datetime if it's not already
    if not pd.api.types.is_datetime64_any_dtype(df_clean['publish_time']):
        df_clean['publish_time'] = pd.to_datetime(df_clean['publish_time'], errors='coerce')
    
    # Extract year
    df_clean['year'] = df_clean['publish_time'].dt.year
    
    # Create abstract word count
    df_clean['abstract_word_count'] = df_clean['abstract'].fillna('').apply(
        lambda x: len(str(x).split()) if pd.notna(x) else 0
    )
    
    # Create title word count
    df_clean['title_word_count'] = df_clean['title'].fillna('').apply(
        lambda x: len(str(x).split()) if pd.notna(x) else 0
    )
    
    return df_clean

def get_word_frequency(text_series, top_n=20):
    """Get word frequency from a text series"""
    # Combine all text
    text = ' '.join(text_series.dropna().astype(str))
    
    # Simple word extraction (remove common words)
    words = re.findall(r'\b\w+\b', text.lower())
    stop_words = {'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 
                  'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 
                  'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might',
                  'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they'}
    
    words = [word for word in words if word not in stop_words and len(word) > 2]
    
    return Counter(words).most_common(top_n)

def main():
    # Header
    st.markdown('<h1 class="main-header">🦠 CORD-19 Data Explorer</h1>', unsafe_allow_html=True)
    st.markdown("### Simple exploration of COVID-19 research papers")
    st.markdown("---")
    
    # Load data
    with st.spinner("Loading data..."):
        df = load_sample_data()
        df_clean = clean_data(df)
    
    # Sidebar for filters
    st.sidebar.header("📊 Filters & Controls")
    
    # Year range slider
    min_year, max_year = int(df_clean['year'].min()), int(df_clean['year'].max())
    year_range = st.sidebar.slider(
        "Select year range",
        min_year, max_year,
        (min_year, max_year),
        help="Filter papers by publication year"
    )
    
    # Journal filter
    available_journals = sorted(df_clean['journal'].dropna().unique())
    selected_journals = st.sidebar.multiselect(
        "Select journals",
        available_journals,
        default=available_journals[:5],
        help="Choose specific journals to analyze"
    )
    
    # Source filter
    available_sources = sorted(df_clean['source_x'].unique())
    selected_sources = st.sidebar.multiselect(
        "Select sources",
        available_sources,
        default=available_sources,
        help="Choose data sources"
    )
    
    # Filter data
    filtered_df = df_clean[
        (df_clean['year'] >= year_range[0]) & 
        (df_clean['year'] <= year_range[1]) &
        (df_clean['journal'].isin(selected_journals) if selected_journals else True) &
        (df_clean['source_x'].isin(selected_sources))
    ]
    
    # Main content
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Papers", len(filtered_df), delta=None)
    
    with col2:
        st.metric("Unique Journals", filtered_df['journal'].nunique(), delta=None)
    
    with col3:
        st.metric("Year Range", f"{year_range[1] - year_range[0] + 1} years", delta=None)
    
    with col4:
        avg_abstract_length = filtered_df['abstract_word_count'].mean()
        st.metric("Avg Abstract Length", f"{avg_abstract_length:.0f} words", delta=None)
    
    st.markdown("---")
    
    # Data Quality Overview
    st.header("📈 Data Quality Overview")
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Missing Values")
        missing_data = df.isnull().sum()
        missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
        
        if len(missing_data) > 0:
            fig, ax = plt.subplots(figsize=(10, 6))
            missing_data.plot(kind='bar', ax=ax, color='coral')
            plt.title('Missing Values by Column')
            plt.xticks(rotation=45)
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.success("No missing values found!")
    
    with col2:
        st.subheader("Dataset Information")
        st.write(f"**Shape:** {df.shape[0]:,} rows × {df.shape[1]} columns")
        st.write(f"**Date Range:** {df_clean['publish_time'].min().strftime('%Y-%m-%d')} to {df_clean['publish_time'].max().strftime('%Y-%m-%d')}")
        st.write(f"**Unique Journals:** {df['journal'].nunique()}")
        st.write(f"**Data Sources:** {', '.join(df['source_x'].unique())}")
    
    # Visualizations
    st.header("📊 Data Visualizations")
    
    # Publications over time
    st.subheader("Publications Over Time")
    yearly_counts = filtered_df.groupby('year').size().reset_index(name='count')
    
    fig = px.line(yearly_counts, x='year', y='count', 
                  title='Number of Publications by Year',
                  markers=True)
    fig.update_layout(xaxis_title="Year", yaxis_title="Number of Publications")
    st.plotly_chart(fig, use_container_width=True)
    
    # Top journals
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Top Publishing Journals")
        top_journals = filtered_df['journal'].value_counts().head(10)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        top_journals.plot(kind='barh', ax=ax, color='skyblue')
        plt.title('Top 10 Journals by Publication Count')
        plt.xlabel('Number of Publications')
        plt.tight_layout()
        st.pyplot(fig)
    
    with col2:
        st.subheader("Publications by Source")
        source_counts = filtered_df['source_x'].value_counts()
        
        fig = px.pie(values=source_counts.values, names=source_counts.index,
                     title='Distribution of Papers by Source')
        st.plotly_chart(fig, use_container_width=True)
    
    # Word analysis
    st.subheader("Title Word Analysis")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Most Common Words in Titles**")
        word_freq = get_word_frequency(filtered_df['title'], top_n=15)
        word_df = pd.DataFrame(word_freq, columns=['Word', 'Frequency'])
        
        fig = px.bar(word_df, x='Frequency', y='Word', orientation='h',
                     title='Top 15 Words in Paper Titles')
        fig.update_layout(yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.write("**Word Cloud of Titles**")
        if len(filtered_df) > 0:
            try:
                # Create word cloud
                text = ' '.join(filtered_df['title'].dropna().astype(str))
                if text.strip():
                    wordcloud = WordCloud(width=400, height=300, 
                                        background_color='white',
                                        max_words=50).generate(text)
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis('off')
                    plt.tight_layout()
                    st.pyplot(fig)
                else:
                    st.info("No text available for word cloud")
            except Exception as e:
                st.info("Word cloud generation requires wordcloud package. Showing word frequency instead.")
                st.dataframe(word_df)
        else:
            st.info("No data available for visualization")
    
    # Abstract length analysis
    st.subheader("Abstract Length Analysis")
    if filtered_df['abstract_word_count'].sum() > 0:
        fig, ax = plt.subplots(figsize=(12, 6))
        filtered_df['abstract_word_count'].hist(bins=30, ax=ax, color='lightgreen', alpha=0.7)
        plt.title('Distribution of Abstract Word Counts')
        plt.xlabel('Word Count')
        plt.ylabel('Frequency')
        plt.axvline(filtered_df['abstract_word_count'].mean(), color='red', linestyle='--', 
                   label=f'Mean: {filtered_df["abstract_word_count"].mean():.1f}')
        plt.legend()
        plt.tight_layout()
        st.pyplot(fig)
    else:
        st.info("No abstract data available for analysis")
    
    # Sample data viewer
    st.header("📋 Sample Data")
    st.subheader("Raw Data Sample")
    
    # Display options
    show_columns = st.multiselect(
        "Select columns to display:",
        df_clean.columns.tolist(),
        default=['title', 'journal', 'year', 'source_x', 'abstract_word_count']
    )
    
    sample_size = st.slider("Number of rows to display:", 5, 100, 10)
    
    if show_columns:
        sample_data = filtered_df[show_columns].head(sample_size)
        st.dataframe(sample_data, use_container_width=True)
    
    # Summary statistics
    st.subheader("Summary Statistics")
    numeric_cols = filtered_df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        st.dataframe(filtered_df[numeric_cols].describe(), use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("### 🔍 Key Findings")
    st.write(f"""
    - **Total papers analyzed:** {len(filtered_df):,}
    - **Most active journal:** {filtered_df['journal'].value_counts().index[0] if len(filtered_df) > 0 else 'N/A'}
    - **Peak publication year:** {yearly_counts.loc[yearly_counts['count'].idxmax(), 'year'] if len(yearly_counts) > 0 else 'N/A'}
    - **Average abstract length:** {filtered_df['abstract_word_count'].mean():.1f} words
    """)
    
    st.markdown("---")
    st.markdown("*This application demonstrates data analysis and visualization techniques using the CORD-19 dataset structure.*")

if __name__ == "__main__":
    main()