"""
Indian Stock Data Pipeline
Fetches historical and real-time data from NSE/BSE stocks
Handles market timings, holidays, and multiple data sources
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz
from typing import List, Dict, Optional, Tuple
import requests
from functools import lru_cache
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# IST timezone
IST = pytz.timezone('Asia/Kolkata')


class IndianMarketCalendar:
    """
    Manages NSE market holidays and trading hours
    Source: NSE official calendar
    """
    
    # NSE 2024-2025 holidays (can be updated)
    HOLIDAYS = [
        # 2024
        '2024-01-26',  # Republic Day
        '2024-03-08',  # Maha Shivaratri
        '2024-03-25',  # Holi
        '2024-03-29',  # Good Friday
        '2024-04-11',  # Eid ul-Fitr
        '2024-04-17',  # Ram Navami
        '2024-04-21',  # Mahavir Jayanti
        '2024-05-23',  # Buddha Purnima
        '2024-07-17',  # Muharram
        '2024-08-15',  # Independence Day
        '2024-08-26',  # Janmashtami
        '2024-09-16',  # Milad un-Nabi
        '2024-10-02',  # Gandhi Jayanti
        '2024-10-12',  # Dussehra
        '2024-10-31',  # Diwali
        '2024-11-01',  # Diwali (Day 2)
        '2024-11-15',  # Guru Nanak Jayanti
        '2024-12-25',  # Christmas
        # 2025
        '2025-01-26',  # Republic Day
        '2025-03-14',  # Holi
        '2025-04-11',  # Good Friday
        '2025-05-23',  # Buddha Purnima
        '2025-08-15',  # Independence Day
        '2025-10-02',  # Gandhi Jayanti
        '2025-11-05',  # Diwali
    ]
    
    MARKET_OPEN = 9  # 9:15 AM but we use 9 for buffer
    MARKET_CLOSE = 16  # 3:30 PM
    
    @classmethod
    def is_trading_day(cls, date: datetime) -> bool:
        """Check if given date is a trading day"""
        date_str = date.strftime('%Y-%m-%d')
        
        # Check if it's a weekend
        if date.weekday() >= 5:  # Saturday = 5, Sunday = 6
            return False
        
        # Check if it's a holiday
        if date_str in cls.HOLIDAYS:
            return False
        
        return True
    
    @classmethod
    def get_last_trading_day(cls, date: Optional[datetime] = None) -> datetime:
        """Get the last trading day before given date"""
        if date is None:
            date = datetime.now(IST)
        
        date = date.replace(hour=0, minute=0, second=0, microsecond=0)
        
        while not cls.is_trading_day(date):
            date -= timedelta(days=1)
        
        return date
    
    @classmethod
    def is_market_hours(cls, dt: Optional[datetime] = None) -> bool:
        """Check if current/given time is within market hours"""
        if dt is None:
            dt = datetime.now(IST)
        
        # Convert to IST if needed
        if dt.tzinfo is None:
            dt = IST.localize(dt)
        else:
            dt = dt.astimezone(IST)
        
        # Check if trading day
        if not cls.is_trading_day(dt):
            return False
        
        # Check time (9:15 AM to 3:30 PM)
        market_open = dt.replace(hour=9, minute=15, second=0, microsecond=0)
        market_close = dt.replace(hour=15, minute=30, second=0, microsecond=0)
        
        return market_open <= dt <= market_close


class StockDataPipeline:
    """
    Fetches and processes stock data from multiple sources
    Provides OHLCV data for NSE/BSE listed stocks
    """
    
    # Major NSE indices and stocks
    NIFTY_50_STOCKS = [
        'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS',
        'HINDUNILVR.NS', 'ITC.NS', 'LT.NS', 'SBIN.NS', 'BHARTIARTL.NS',
        'MARUTI.NS', 'BAJAJ-AUTO.NS', 'NESTLEIND.NS', 'POWERGRID.NS',
        'HCLTECH.NS', 'WIPRO.NS', 'TATAMOTORS.NS', 'M&M.NS', 'SUNPHARMA.NS',
        'ASIANPAINT.NS', 'TITAN.NS', 'JSWSTEEL.NS', 'COALINDIA.NS',
        'SHRIRAMFIN.NS', 'ADANIPORTS.NS', 'ADANIGREEN.NS', 'ADANIENT.NS',
        'APOLLOHOSP.NS', 'AXISBANK.NS', 'BAJAJFINSV.NS', 'BANKNIFTY.NS',
        'BPCL.NS', 'CIPLA.NS', 'DIVISLAB.NS', 'EICHERMOT.NS', 'GAIL.NS',
        'GRASIM.NS', 'HEROMOTOCO.NS', 'HINDUSTAN.NS', 'INDIGO.NS', 'IOC.NS',
        'JBCHEPHARM.NS', 'KOTAKBANK.NS', 'LTT.NS', 'NMDC.NS', 'NTPC.NS',
        'ONGC.NS', 'SBILIFE.NS', 'TATASTEEL.NS', 'TECHM.NS', 'UPL.NS',
    ]
    
    BANK_NIFTY_STOCKS = [
        'HDFCBANK.NS', 'ICICIBANK.NS', 'AXISBANK.NS', 'KOTAKBANK.NS',
        'SBIN.NS', 'INDUSIND.NS', 'FEDERALBNK.NS', 'IDFCBANK.NS',
    ]
    
    def __init__(self, cache_dir: str = '/tmp/stock_data_cache'):
        self.cache_dir = cache_dir
        self.calendar = IndianMarketCalendar()
        
    def fetch_historical_data(
        self,
        symbol: str,
        period: str = '1y',
        interval: str = '1d'
    ) -> Optional[pd.DataFrame]:
        """
        Fetch historical OHLCV data for a stock
        
        Args:
            symbol: Stock symbol with exchange (e.g., 'RELIANCE.NS')
            period: Time period ('1d', '5d', '1mo', '3mo', '6mo', '1y', 'max')
            interval: Data frequency ('1m', '5m', '15m', '30m', '1h', '1d', '1wk')
        
        Returns:
            DataFrame with OHLCV data or None if failed
        """
        try:
            logger.info(f"Fetching historical data for {symbol} ({period}, {interval})")
            
            data = yf.download(
                symbol,
                period=period,
                interval=interval,
                progress=False,
                threads=True
            )
            
            if data.empty:
                logger.warning(f"No data returned for {symbol}")
                return None
            
            # Ensure consistent column names
            data.columns = [str(col).lower() if isinstance(col, str) else str(col[0]).lower() for col in data.columns]
            
            # Add IST timezone to index
            if data.index.tz is None:
                data.index = data.index.tz_localize('UTC').tz_convert(IST)
            else:
                data.index = data.index.tz_convert(IST)
            
            # Filter out non-trading days (skip if calendar check fails)
            try:
                data = data[pd.Series(data.index.date).apply(
                    lambda x: self.calendar.is_trading_day(pd.Timestamp(x))
                ).values]
            except Exception as e:
                logger.warning(f"Could not filter by trading days: {e}. Using all data.")
            
            # Remove zero volume bars
            if 'volume' in data.columns:
                data = data[data['volume'] > 0]
            
            logger.info(f"✓ Downloaded {len(data)} records for {symbol}")
            return data
        
        except Exception as e:
            logger.error(f"✗ Error fetching {symbol}: {str(e)}")
            return None
    
    def fetch_intraday_data(
        self,
        symbol: str,
        interval: str = '5m',
        days_back: int = 5
    ) -> Optional[pd.DataFrame]:
        """
        Fetch intraday data for technical analysis
        
        Args:
            symbol: Stock symbol with exchange
            interval: '1m', '5m', '15m', '30m', '60m'
            days_back: Number of days to fetch
        
        Returns:
            Intraday OHLCV DataFrame
        """
        try:
            data = yf.download(
                symbol,
                period=f'{days_back}d',
                interval=interval,
                progress=False
            )
            
            if data.empty:
                return None
            
            data.columns = [str(col).lower() if isinstance(col, str) else str(col[0]).lower() for col in data.columns]
            
            if data.index.tz is None:
                data.index = data.index.tz_localize('UTC').tz_convert(IST)
            else:
                data.index = data.index.tz_convert(IST)
            
            return data
        
        except Exception as e:
            logger.error(f"Error fetching intraday {symbol}: {str(e)}")
            return None
    
    def fetch_bulk_data(
        self,
        symbols: List[str],
        period: str = '1y',
        interval: str = '1d'
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple stocks
        
        Returns:
            Dictionary {symbol: DataFrame}
        """
        results = {}
        
        for symbol in symbols:
            data = self.fetch_historical_data(symbol, period, interval)
            if data is not None:
                results[symbol] = data
        
        logger.info(f"✓ Successfully fetched {len(results)}/{len(symbols)} stocks")
        return results
    
    def get_latest_price(self, symbol: str) -> Optional[Dict[str, float]]:
        """
        Get the latest available price for a stock
        
        Returns:
            {'open': float, 'high': float, 'low': float, 'close': float, 'volume': int}
        """
        try:
            data = yf.download(symbol, period='1d', progress=False)
            
            if data.empty:
                return None
            
            latest = data.iloc[-1]
            
            return {
                'open': float(latest['Open']),
                'high': float(latest['High']),
                'low': float(latest['Low']),
                'close': float(latest['Close']),
                'volume': int(latest['Volume']),
                'timestamp': data.index[-1].tz_convert(IST)
            }
        
        except Exception as e:
            logger.error(f"Error getting latest price for {symbol}: {str(e)}")
            return None
    
    def get_nifty_50_data(self, period: str = '1y') -> Dict[str, pd.DataFrame]:
        """Fetch data for all NIFTY 50 stocks"""
        return self.fetch_bulk_data(self.NIFTY_50_STOCKS, period)
    
    def get_bank_nifty_data(self, period: str = '1y') -> Dict[str, pd.DataFrame]:
        """Fetch data for all BANK NIFTY stocks"""
        return self.fetch_bulk_data(self.BANK_NIFTY_STOCKS, period)
    
    def get_index_data(self, period: str = '1y') -> Dict[str, pd.DataFrame]:
        """Fetch major index data (NIFTY 50, BANK NIFTY, NIFTY IT, etc.)"""
        indices = {
            'NIFTY 50': '^NSEBANK',  # Placeholder, use direct NSE
            'BANK NIFTY': 'BANKNIFTY.NS',
        }
        
        results = {}
        for name, symbol in indices.items():
            data = self.fetch_historical_data(symbol, period)
            if data is not None:
                results[name] = data
        
        return results
    
    def resample_data(
        self,
        data: pd.DataFrame,
        freq: str = 'D'
    ) -> pd.DataFrame:
        """
        Resample OHLCV data to different frequency
        
        Args:
            data: Input DataFrame with OHLCV
            freq: Frequency ('D', 'W', 'M', 'H', etc.)
        
        Returns:
            Resampled DataFrame
        """
        resampled = pd.DataFrame()
        
        if 'open' in data.columns:
            resampled['open'] = data['open'].resample(freq).first()
            resampled['high'] = data['high'].resample(freq).max()
            resampled['low'] = data['low'].resample(freq).min()
            resampled['close'] = data['close'].resample(freq).last()
            resampled['volume'] = data['volume'].resample(freq).sum()
        
        return resampled.dropna()
    
    def validate_data(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate data quality
        
        Returns:
            (is_valid, list_of_issues)
        """
        issues = []
        
        # Check for required columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in data.columns:
                issues.append(f"Missing column: {col}")
        
        # Check for missing values
        missing = data.isnull().sum()
        if missing.any():
            issues.append(f"Missing values: {missing[missing > 0].to_dict()}")
        
        # Check for data anomalies
        if (data['high'] < data['low']).any():
            issues.append("High < Low in some rows")
        
        if (data['low'] > data['close']).any() or (data['high'] < data['close']).any():
            issues.append("Close outside High-Low range")
        
        # Check for negative prices
        if (data[['open', 'high', 'low', 'close']] < 0).any().any():
            issues.append("Negative prices detected")
        
        # Check for zero volumes (warning only)
        if (data['volume'] <= 0).any():
            pass  # Non-fatal warning
        
        is_valid = len(issues) == 0
        
        if not is_valid:
            logger.warning(f"Data validation issues: {issues}")
        
        return is_valid, issues


class DataPreprocessor:
    """
    Cleans and preprocesses raw stock data for ML modeling
    """
    
    @staticmethod
    def handle_missing_values(
        data: pd.DataFrame,
        method: str = 'forward_fill'
    ) -> pd.DataFrame:
        """
        Handle missing values in price data
        
        Args:
            method: 'forward_fill', 'interpolate', 'drop'
        """
        if method == 'forward_fill':
            return data.fillna(method='ffill').fillna(method='bfill')
        elif method == 'interpolate':
            return data.interpolate(method='linear')
        elif method == 'drop':
            return data.dropna()
        
        return data
    
    @staticmethod
    def remove_outliers(data: pd.DataFrame, column: str, std_dev: float = 3.0) -> pd.DataFrame:
        """
        Remove outliers using z-score method
        
        Args:
            column: Column to check for outliers
            std_dev: Number of standard deviations (default 3)
        """
        if column not in data.columns:
            return data
        
        mean = data[column].mean()
        std = data[column].std()
        
        mask = (data[column] - mean).abs() <= (std_dev * std)
        return data[mask].copy()
    
    @staticmethod
    def calculate_returns(data: pd.DataFrame, periods: List[int] = [1]) -> pd.DataFrame:
        """
        Calculate returns for different periods
        
        Args:
            periods: List of periods (e.g., [1, 5, 20] for 1-day, 5-day, 20-day returns)
        
        Returns:
            DataFrame with returns columns added
        """
        for period in periods:
            data[f'return_{period}d'] = data['close'].pct_change(period) * 100
        
        return data
    
    @staticmethod
    def normalize_features(
        data: pd.DataFrame,
        columns: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Normalize features to [0, 1] range
        
        Returns:
            (normalized_data, scaling_params)
        """
        if columns is None:
            columns = ['open', 'high', 'low', 'close', 'volume']
        
        scaling_params = {}
        normalized = data.copy()
        
        for col in columns:
            if col in normalized.columns:
                min_val = normalized[col].min()
                max_val = normalized[col].max()
                
                scaling_params[col] = {'min': min_val, 'max': max_val}
                
                if max_val - min_val != 0:
                    normalized[col] = (normalized[col] - min_val) / (max_val - min_val)
        
        return normalized, scaling_params


# Example usage and testing
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = StockDataPipeline()
    
    # Test 1: Fetch data for a single stock
    print("\n=== Test 1: Fetch RELIANCE data ===")
    reliance = pipeline.fetch_historical_data('RELIANCE.NS', period='3mo', interval='1d')
    if reliance is not None:
        print(reliance.head())
        print(f"Shape: {reliance.shape}")
    
    # Test 2: Check market status
    print("\n=== Test 2: Market Status ===")
    print(f"Is today a trading day? {IndianMarketCalendar.is_trading_day(datetime.now(IST))}")
    print(f"Are we in market hours? {IndianMarketCalendar.is_market_hours()}")
    print(f"Last trading day: {IndianMarketCalendar.get_last_trading_day()}")
    
    # Test 3: Fetch bulk data
    print("\n=== Test 3: Bulk Data Fetch ===")
    symbols = ['RELIANCE.NS', 'TCS.NS', 'INFY.NS']
    bulk_data = pipeline.fetch_bulk_data(symbols, period='1mo')
    print(f"Successfully fetched: {list(bulk_data.keys())}")
    
    # Test 4: Data validation
    print("\n=== Test 4: Data Validation ===")
    if reliance is not None:
        is_valid, issues = pipeline.validate_data(reliance)
        print(f"Data valid: {is_valid}")
        if issues:
            print(f"Issues: {issues}")
    
    # Test 5: Preprocessing
    print("\n=== Test 5: Data Preprocessing ===")
    if reliance is not None:
        prep = DataPreprocessor()
        processed = prep.calculate_returns(reliance, periods=[1, 5, 20])
        print(processed[['close', 'return_1d', 'return_5d', 'return_20d']].head())
