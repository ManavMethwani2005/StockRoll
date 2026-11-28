"""
News & Sentiment Analysis Engine
Scrapes Indian financial news and performs sentiment analysis
Supports: Moneycontrol, Economic Times, LiveMint, BSE/NSE announcements
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import re
from enum import Enum
import feedparser
from bs4 import BeautifulSoup
import hashlib

logger = logging.getLogger(__name__)


class SentimentLabel(Enum):
    """Sentiment classification"""
    VERY_POSITIVE = 1.0
    POSITIVE = 0.75
    NEUTRAL = 0.5
    NEGATIVE = 0.25
    VERY_NEGATIVE = 0.0


@dataclass
class NewsItem:
    """Represents a news article"""
    title: str
    content: str
    source: str
    url: str
    timestamp: datetime
    symbol: str
    sentiment_score: float  # 0-1
    sentiment_label: SentimentLabel
    impact_level: str  # 'low', 'medium', 'high'
    summary: str
    keywords: List[str]


class NewsSourceConfig:
    """Configuration for news sources"""
    
    MONEYCONTROL_FEEDS = {
        'NSE': 'https://www.moneycontrol.com/rss/cnxit.xml',
        'Markets': 'https://www.moneycontrol.com/rss/marketsindex.xml',
    }
    
    ECONOMIC_TIMES_FEEDS = {
        'Markets': 'https://economictimes.indiatimes.com/markets/rss.xml',
        'Stocks': 'https://economictimes.indiatimes.com/stock-market/rss.xml',
    }
    
    LIVEMINT_FEEDS = {
        'Markets': 'https://www.livemint.com/rss/markets.xml',
        'Stock Market': 'https://www.livemint.com/rss/stock-market.xml',
    }
    
    BSE_ANNOUNCEMENTS = 'https://www.bseindia.com/xml/bsedata/corporateactions.xml'
    NSE_ANNOUNCEMENTS = 'https://www.nseindia.com/regulations/announcements.xml'


class SentimentAnalyzer:
    """
    Sentiment analysis for Indian financial news
    Uses lexicon-based approach + transformer models (optional)
    """
    
    # Indian stock market specific sentiment words
    POSITIVE_WORDS = {
        'surge', 'rally', 'gain', 'up', 'rise', 'jump', 'soar', 'bullish',
        'strength', 'recovery', 'profit', 'earnings', 'beat', 'upgrade',
        'target', 'momentum', 'outperform', 'growth', 'expansion', 'acquisition',
        'positive', 'strong', 'robust', 'excellent', 'success', 'breakthrough',
        'approval', 'record', 'ipo', 'buyback', 'dividend', 'merger',
        'improvement', 'optimistic', 'confidence', 'rally', 'victory',
        'बुलिश', 'लाभ', 'बढ़ोतरी', 'सकारात्मक',  # Hindi words
    }
    
    NEGATIVE_WORDS = {
        'crash', 'fall', 'drop', 'down', 'decline', 'loss', 'bearish',
        'weakness', 'concern', 'risk', 'downgrade', 'miss', 'cut',
        'warning', 'penalty', 'fraud', 'scandal', 'stress', 'pressure',
        'negative', 'weak', 'poor', 'collapse', 'bankruptcy', 'default',
        'debt', 'loss', 'rejection', 'delay', 'suspension', 'investigation',
        'pessimistic', 'uncertainty', 'volatile', 'crisis', 'slump',
        'मंदी', 'नुकसान', 'गिरावट', 'नकारात्मक',  # Hindi words
    }
    
    IMPACT_MULTIPLIERS = {
        'nifty': 2.0,
        'sensex': 2.0,
        'rbi': 2.5,
        'central bank': 2.5,
        'regulatory': 2.0,
        'merger': 1.8,
        'acquisition': 1.8,
        'fraud': 2.0,
        'investigation': 1.8,
        'earnings': 1.5,
        'dividend': 1.3,
    }
    
    def __init__(self, use_transformer: bool = False):
        """
        Args:
            use_transformer: If True, use HuggingFace transformer (requires transformers package)
        """
        self.use_transformer = use_transformer
        
        if use_transformer:
            try:
                from transformers import AutoTokenizer, AutoModelForSequenceClassification
                
                # Using FinBERT for financial sentiment
                model_name = "ProsusAI/finbert"
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
                self.device = "cpu"  # Use CPU for now
                logger.info("✓ Loaded FinBERT transformer model")
            except Exception as e:
                logger.warning(f"Could not load transformer: {str(e)}")
                self.use_transformer = False
    
    def analyze_sentiment(self, text: str) -> Tuple[float, SentimentLabel]:
        """
        Analyze sentiment of text
        
        Args:
            text: Text to analyze
        
        Returns:
            (sentiment_score: 0-1, sentiment_label: SentimentLabel)
        """
        text_lower = text.lower()
        
        if self.use_transformer:
            try:
                return self._analyze_with_transformer(text)
            except Exception as e:
                logger.warning(f"Transformer analysis failed, falling back: {str(e)}")
                self.use_transformer = False
        
        return self._analyze_with_lexicon(text_lower)
    
    def _analyze_with_lexicon(self, text: str) -> Tuple[float, SentimentLabel]:
        """
        Lexicon-based sentiment analysis
        """
        words = text.split()
        
        positive_count = sum(1 for word in words if word in self.POSITIVE_WORDS)
        negative_count = sum(1 for word in words if word in self.NEGATIVE_WORDS)
        
        total_sentiment = positive_count - negative_count
        
        if len(words) > 0:
            sentiment_score = (total_sentiment / len(words) + 1) / 2  # Normalize to 0-1
        else:
            sentiment_score = 0.5
        
        sentiment_score = np.clip(sentiment_score, 0, 1)
        
        # Classify
        if sentiment_score >= 0.65:
            label = SentimentLabel.POSITIVE
        elif sentiment_score >= 0.55:
            label = SentimentLabel.NEUTRAL
        elif sentiment_score < 0.35:
            label = SentimentLabel.NEGATIVE
        else:
            label = SentimentLabel.NEUTRAL
        
        return sentiment_score, label
    
    def _analyze_with_transformer(self, text: str) -> Tuple[float, SentimentLabel]:
        """
        Transformer-based sentiment analysis using FinBERT
        """
        import torch
        
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True)
        outputs = self.model(**inputs)
        
        scores = torch.softmax(outputs.logits, dim=1)
        sentiment = scores.argmax(dim=1).item()
        score_value = scores[0, sentiment].item()
        
        # FinBERT: 0=negative, 1=neutral, 2=positive
        if sentiment == 2:  # Positive
            sentiment_score = 0.75 + (0.25 * score_value)
        elif sentiment == 0:  # Negative
            sentiment_score = 0.25 * score_value
        else:  # Neutral
            sentiment_score = 0.5
        
        sentiment_score = np.clip(sentiment_score, 0, 1)
        
        if sentiment_score >= 0.65:
            label = SentimentLabel.POSITIVE
        elif sentiment_score < 0.35:
            label = SentimentLabel.NEGATIVE
        else:
            label = SentimentLabel.NEUTRAL
        
        return sentiment_score, label
    
    def calculate_impact_level(self, text: str, sentiment_score: float) -> str:
        """
        Determine impact level (low/medium/high) based on keywords
        """
        text_lower = text.lower()
        
        multiplier = 1.0
        for keyword, mult in self.IMPACT_MULTIPLIERS.items():
            if keyword in text_lower:
                multiplier = max(multiplier, mult)
        
        # Adjust based on sentiment intensity
        if sentiment_score < 0.3 or sentiment_score > 0.7:
            multiplier *= 1.3
        
        if multiplier >= 1.8:
            return 'high'
        elif multiplier >= 1.3:
            return 'medium'
        else:
            return 'low'


class NewsAggregator:
    """
    Aggregates news from multiple Indian financial sources
    """
    
    def __init__(self, sentiment_analyzer: Optional[SentimentAnalyzer] = None):
        self.sentiment_analyzer = sentiment_analyzer or SentimentAnalyzer()
        self.news_cache = {}
        
        # Stock symbol mapping
        self.symbol_keywords = {
            'RELIANCE.NS': ['reliance', 'ril', 'ril inds'],
            'TCS.NS': ['tcs', 'tata consultancy', 'tata consulting'],
            'HDFCBANK.NS': ['hdfc bank', 'hdfc', 'hdfc ltd'],
            'INFY.NS': ['infosys', 'infy'],
            'ICICIBANK.NS': ['icici bank', 'icici'],
            'WIPRO.NS': ['wipro'],
            'SBIN.NS': ['sbi', 'state bank', 'state bank of india'],
            'MARUTI.NS': ['maruti', 'maruti suzuki'],
            'TATAMOTORS.NS': ['tata motors', 'tatamotors'],
            'AXISBANK.NS': ['axis bank', 'axis'],
        }
    
    def fetch_rss_feed(self, url: str, max_articles: int = 50) -> List[Dict]:
        """
        Fetch articles from RSS feed with proper headers
        """
        try:
            logger.info(f"Fetching RSS feed: {url}")
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            }
            resp = requests.get(url, headers=headers, timeout=6)
            feed = feedparser.parse(resp.content)
            
            articles = []
            for entry in feed.entries[:max_articles]:
                source_name = 'Financial News'
                if hasattr(entry, 'source') and isinstance(entry.source, dict):
                    source_name = entry.source.get('title', 'Financial News')
                elif hasattr(entry, 'source') and hasattr(entry.source, 'title'):
                    source_name = entry.source.title
                elif 'moneycontrol' in url.lower():
                    source_name = 'Moneycontrol'
                elif 'economictimes' in url.lower():
                    source_name = 'Economic Times'
                elif 'livemint' in url.lower():
                    source_name = 'LiveMint'

                article = {
                    'title': entry.get('title', ''),
                    'content': entry.get('summary', '') or entry.get('description', ''),
                    'url': entry.get('link', ''),
                    'published': entry.get('published', '') or datetime.now().strftime('%d %b %Y, %H:%M'),
                    'source': source_name
                }
                articles.append(article)
            
            logger.info(f"✓ Fetched {len(articles)} articles from feed")
            return articles
        
        except Exception as e:
            logger.warning(f"Error fetching RSS feed {url}: {str(e)}")
            return []
    
    def fetch_google_news(self, query: str, max_articles: int = 25) -> List[Dict]:
        """Fetch targeted real news from Google News RSS for Indian stocks"""
        encoded_query = requests.utils.quote(query)
        url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"
        return self.fetch_rss_feed(url, max_articles)

    def fetch_moneycontrol_news(self, max_articles: int = 30) -> List[Dict]:
        """Fetch news from Moneycontrol RSS"""
        all_articles = []
        for feed_name, url in NewsSourceConfig.MONEYCONTROL_FEEDS.items():
            articles = self.fetch_rss_feed(url, max_articles)
            all_articles.extend([
                {**art, 'source': f'Moneycontrol-{feed_name}'}
                for art in articles
            ])
        return all_articles
    
    def fetch_economic_times_news(self, max_articles: int = 30) -> List[Dict]:
        """Fetch news from Economic Times RSS"""
        all_articles = []
        for feed_name, url in NewsSourceConfig.ECONOMIC_TIMES_FEEDS.items():
            articles = self.fetch_rss_feed(url, max_articles)
            all_articles.extend([
                {**art, 'source': f'EconomicTimes-{feed_name}'}
                for art in articles
            ])
        return all_articles
    
    def fetch_livemint_news(self, max_articles: int = 30) -> List[Dict]:
        """Fetch news from LiveMint RSS"""
        all_articles = []
        for feed_name, url in NewsSourceConfig.LIVEMINT_FEEDS.items():
            articles = self.fetch_rss_feed(url, max_articles)
            all_articles.extend([
                {**art, 'source': f'LiveMint-{feed_name}'}
                for art in articles
            ])
        return all_articles
    
    def identify_relevant_stocks(self, text: str) -> List[str]:
        """
        Identify which stocks are mentioned in the text
        """
        text_lower = text.lower()
        mentioned_stocks = []
        
        for symbol, keywords in self.symbol_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    mentioned_stocks.append(symbol)
                    break
        
        return mentioned_stocks
    
    def extract_key_phrases(self, text: str, max_phrases: int = 5) -> List[str]:
        """
        Extract key phrases from text
        """
        stop_words = {'the', 'a', 'and', 'or', 'is', 'in', 'of', 'to', 'for',
                      'stock', 'said', 'says', 'market', 'investor', 'per', 'on'}
        words = text.lower().split()
        phrases = [w for w in words if w not in stop_words and len(w) > 3]
        return phrases[:max_phrases]
    
    def aggregate_news(self, hours_back: int = 24) -> List[NewsItem]:
        """
        Fetch and process news from Google News India and live financial feeds
        """
        all_articles = []
        
        logger.info("Aggregating live Indian market news...")
        # Live Google News for Indian markets
        all_articles.extend(self.fetch_google_news("Indian stock market Nifty Sensex", max_articles=25))
        all_articles.extend(self.fetch_livemint_news(max_articles=15))
        all_articles.extend(self.fetch_moneycontrol_news(max_articles=15))
        
        processed_news = []
        seen_hashes = set()
        
        for article in all_articles:
            title = article.get('title', '')
            content = article.get('content', '')
            if not title:
                continue
            
            article_hash = hashlib.md5(title.encode()).hexdigest()
            if article_hash in seen_hashes:
                continue
            seen_hashes.add(article_hash)
            
            combined_text = f"{title} {content}"
            sentiment_score, sentiment_label = self.sentiment_analyzer.analyze_sentiment(combined_text)
            impact_level = self.sentiment_analyzer.calculate_impact_level(combined_text, sentiment_score)
            related_stocks = self.identify_relevant_stocks(combined_text)
            keywords = self.extract_key_phrases(combined_text)
            
            stock_symbol = related_stocks[0] if related_stocks else 'MARKET'
            
            news_item = NewsItem(
                title=title,
                content=content[:500],
                source=article.get('source', 'Financial News'),
                url=article.get('url', ''),
                timestamp=datetime.now(),
                symbol=stock_symbol,
                sentiment_score=sentiment_score,
                sentiment_label=sentiment_label,
                impact_level=impact_level,
                summary=f"{title[:100]}...",
                keywords=keywords
            )
            processed_news.append(news_item)
        
        logger.info(f"✓ Processed {len(processed_news)} news items")
        return processed_news
    
    def get_stock_sentiment(self, symbol: str, days_back: int = 7) -> Dict:
        """
        Get aggregate real sentiment and news for a specific stock
        """
        company_names = {
            'RELIANCE.NS': 'Reliance Industries',
            'TCS.NS': 'Tata Consultancy Services TCS',
            'HDFCBANK.NS': 'HDFC Bank',
            'INFY.NS': 'Infosys',
            'ICICIBANK.NS': 'ICICI Bank',
            'HINDUNILVR.NS': 'Hindustan Unilever',
            'ITC.NS': 'ITC Ltd',
            'LT.NS': 'Larsen Toubro',
            'SBIN.NS': 'State Bank of India SBI',
            'BHARTIARTL.NS': 'Bharti Airtel',
            'BAJAJFINSV.NS': 'Bajaj Finserv',
            'BAJFINANCE.NS': 'Bajaj Finance',
            'WIPRO.NS': 'Wipro',
            'MARUTI.NS': 'Maruti Suzuki',
            'SUNPHARMA.NS': 'Sun Pharma',
            'ASIANPAINT.NS': 'Asian Paints',
            'NESTLEIND.NS': 'Nestle India',
            'POWERGRID.NS': 'Power Grid',
            'JSWSTEEL.NS': 'JSW Steel',
            'TITAN.NS': 'Titan Company',
            'M&M.NS': 'Mahindra Mahindra',
            'M&MFIN.NS': 'Mahindra Financial Services',
            'TATAMOTORS.NS': 'Tata Motors',
        }
        clean_sym = symbol.replace('.NS', '').replace('.BO', '')
        name = company_names.get(symbol, clean_sym)
        query = f"{name} share price OR {clean_sym} stock NSE"
        
        raw_articles = self.fetch_google_news(query, max_articles=15)
        
        # If specific query returned 0, fallback to general market news mentioning the stock
        if not raw_articles:
            raw_articles = self.fetch_google_news(f"{clean_sym} NSE India", max_articles=10)
            
        stock_news = []
        scores = []
        impact_counts = {'low': 0, 'medium': 0, 'high': 0}
        
        for art in raw_articles:
            title = art.get('title', '')
            content = art.get('content', '')
            combined = f"{title} {content}"
            score, label = self.sentiment_analyzer.analyze_sentiment(combined)
            impact = self.sentiment_analyzer.calculate_impact_level(combined, score)
            
            scores.append(score)
            impact_counts[impact] = impact_counts.get(impact, 0) + 1
            
            stock_news.append({
                'title': title,
                'source': art.get('source', 'Financial News'),
                'published': art.get('published', ''),
                'url': art.get('url', ''),
                'sentiment': label.name,
                'sentiment_score': float(score),
                'impact': impact.upper(),
            })
            
        if not stock_news:
            return {
                'symbol': symbol,
                'sentiment_score': 0.5,
                'sentiment_label': 'NEUTRAL',
                'news_count': 0,
                'positive_count': 0,
                'neutral_count': 0,
                'negative_count': 0,
                'impact_level_distribution': {},
                'latest_news': []
            }
            
        avg_score = float(np.mean(scores))
        if avg_score >= 0.6:
            overall_label = 'POSITIVE'
        elif avg_score <= 0.4:
            overall_label = 'NEGATIVE'
        else:
            overall_label = 'NEUTRAL'
            
        pos_cnt = sum(1 for n in stock_news if n['sentiment'] == 'POSITIVE')
        neu_cnt = sum(1 for n in stock_news if n['sentiment'] == 'NEUTRAL')
        neg_cnt = sum(1 for n in stock_news if n['sentiment'] == 'NEGATIVE')
        
        return {
            'symbol': symbol,
            'sentiment_score': round(avg_score, 2),
            'sentiment_label': overall_label,
            'news_count': len(stock_news),
            'positive_count': pos_cnt,
            'neutral_count': neu_cnt,
            'negative_count': neg_cnt,
            'impact_level_distribution': impact_counts,
            'latest_news': stock_news[:8]
        }


# Example usage
if __name__ == "__main__":
    print("=== News & Sentiment Analysis Demo ===\n")
    
    # Initialize
    sentiment_analyzer = SentimentAnalyzer(use_transformer=False)
    news_agg = NewsAggregator(sentiment_analyzer)
    
    # Test sentiment analysis
    test_texts = [
        "Reliance Industries surged 5% after beating earnings expectations",
        "TCS shares fell sharply on weak outlook for IT spending",
        "HDFC Bank granted approval for acquisition of regional bank",
        "ICICI Bank investigation into fraud allegations continues",
    ]
    
    print("=== Sentiment Analysis Tests ===")
    for text in test_texts:
        score, label = sentiment_analyzer.analyze_sentiment(text)
        impact = sentiment_analyzer.calculate_impact_level(text, score)
        print(f"\nText: {text}")
        print(f"Sentiment: {label.name} ({score:.2f})")
        print(f"Impact: {impact}")
    
    # Fetch and analyze news
    print("\n\n=== Fetching Real News ===")
    print("Aggregating latest news from Indian financial sources...")
    # This would fetch real news from RSS feeds (commented for demo)
    # news_items = news_agg.aggregate_news()
    # print(f"✓ Fetched {len(news_items)} relevant news items")
