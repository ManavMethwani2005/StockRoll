"""
Feature Engineering Module
Generates technical indicators, volume analysis, and sector correlations
for Indian stock market prediction
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from enum import Enum

logger = logging.getLogger(__name__)


class TrendStrength(Enum):
    """Trend strength classification"""
    VERY_STRONG_UPTREND = 5
    STRONG_UPTREND = 4
    MODERATE_UPTREND = 3
    NEUTRAL = 2
    MODERATE_DOWNTREND = 1
    STRONG_DOWNTREND = 0


class TechnicalIndicators:
    """
    Calculate technical indicators commonly used in Indian markets
    """
    
    @staticmethod
    def moving_average(data: pd.Series, period: int = 20) -> pd.Series:
        """Simple Moving Average (SMA)"""
        return data.rolling(window=period).mean()
    
    @staticmethod
    def exponential_moving_average(data: pd.Series, period: int = 20) -> pd.Series:
        """Exponential Moving Average (EMA)"""
        return data.ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def rsi(data: pd.Series, period: int = 14) -> pd.Series:
        """
        Relative Strength Index (RSI)
        Values: 0-100
        Interpretation: >70 overbought, <30 oversold
        """
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    @staticmethod
    def macd(data: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        MACD (Moving Average Convergence Divergence)
        
        Returns:
            (MACD line, Signal line, Histogram)
        """
        ema_fast = data.ewm(span=fast, adjust=False).mean()
        ema_slow = data.ewm(span=slow, adjust=False).mean()
        
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        
        return macd_line, signal_line, histogram
    
    @staticmethod
    def bollinger_bands(data: pd.Series, period: int = 20, std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Bollinger Bands
        
        Returns:
            (upper_band, middle_band, lower_band)
        """
        middle = data.rolling(window=period).mean()
        std = data.rolling(window=period).std()
        
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        return upper, middle, lower
    
    @staticmethod
    def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """
        Average True Range (ATR)
        Measures volatility
        """
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = true_range.rolling(window=period).mean()
        
        return atr
    
    @staticmethod
    def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
        """
        Average Directional Index (ADX)
        Measures trend strength (0-100)
        >25: Strong trend, <20: Weak trend
        """
        # Calculate directional movements
        plus_dm = high.diff()
        minus_dm = -low.diff()
        
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)
        
        # Calculate true range
        tr1 = high - low
        tr2 = abs(high - close.shift(1))
        tr3 = abs(low - close.shift(1))
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        # Calculate DI+, DI-
        tr_sum = true_range.rolling(period).sum()
        di_plus = 100 * (plus_dm.rolling(period).sum() / tr_sum)
        di_minus = 100 * (minus_dm.rolling(period).sum() / tr_sum)
        
        # Calculate ADX
        di_diff = abs(di_plus - di_minus)
        di_sum = di_plus + di_minus
        
        dx = 100 * (di_diff / di_sum)
        adx = dx.rolling(period).mean()
        
        return adx
    
    @staticmethod
    def stochastic(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14, smooth: int = 3) -> Tuple[pd.Series, pd.Series]:
        """
        Stochastic Oscillator
        
        Returns:
            (%K line, %D line - signal)
        """
        lowest_low = low.rolling(window=period).min()
        highest_high = high.rolling(window=period).max()
        
        k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low))
        d_percent = k_percent.rolling(window=smooth).mean()
        
        return k_percent, d_percent
    
    @staticmethod
    def vpt(close: pd.Series, volume: pd.Series) -> pd.Series:
        """
        Volume Price Trend (VPT)
        Combines price changes with volume
        """
        pct_change = close.pct_change()
        vpt = (volume * pct_change).cumsum()
        
        return vpt
    
    @staticmethod
    def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
        """
        On-Balance Volume (OBV)
        Accumulates volume based on price movement
        """
        obv = pd.Series(0, index=close.index)
        obv.iloc[0] = volume.iloc[0]
        
        for i in range(1, len(close)):
            if close.iloc[i] > close.iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] + volume.iloc[i]
            elif close.iloc[i] < close.iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] - volume.iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i-1]
        
        return obv


class VolumeAnalysis:
    """
    Volume-based features important for Indian markets
    """
    
    @staticmethod
    def volume_sma(volume: pd.Series, period: int = 20) -> pd.Series:
        """Average volume"""
        return volume.rolling(window=period).mean()
    
    @staticmethod
    def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
        """Current volume relative to average"""
        avg_volume = volume.rolling(window=period).mean()
        return volume / avg_volume
    
    @staticmethod
    def volume_spike_score(volume: pd.Series, period: int = 20, threshold: float = 1.5) -> pd.Series:
        """
        Score volume spikes
        Signals unusual trading activity
        """
        avg_vol = volume.rolling(window=period).mean()
        ratio = volume / avg_vol
        
        # Score: 0-10
        spike_score = np.minimum(ratio / threshold * 10, 10)
        
        return spike_score
    
    @staticmethod
    def delivery_concentration(close: pd.Series, volume: pd.Series) -> pd.Series:
        """
        Estimate delivery (institutional) vs intraday trading
        High delivery = strong conviction
        
        Approximation: Using volume with price trend
        """
        direction = close.pct_change().apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0))
        concentration = (direction * volume).rolling(20).mean()
        
        return concentration


class SectorAnalysis:
    """
    Sector-level analysis for Indian stock market
    """
    
    # Sector groupings (NSE classifications)
    SECTORS = {
        'Banking': ['HDFCBANK.NS', 'ICICIBANK.NS', 'AXISBANK.NS', 'KOTAKBANK.NS', 'SBIN.NS'],
        'IT': ['TCS.NS', 'INFY.NS', 'WIPRO.NS', 'HCLTECH.NS', 'TECHM.NS'],
        'Pharma': ['SUNPHARMA.NS', 'CIPLA.NS', 'DIVISLAB.NS', 'JBCHEPHARM.NS'],
        'Auto': ['MARUTI.NS', 'TATAMOTORS.NS', 'BAJAJ-AUTO.NS', 'EICHERMOT.NS', 'HEROMOTOCO.NS'],
        'FMCG': ['HINDUNILVR.NS', 'ITC.NS', 'NESTLEIND.NS', 'BRITANNIA.NS'],
        'Metals & Mining': ['TATASTEEL.NS', 'JSWSTEEL.NS', 'NMDC.NS', 'COALINDIA.NS'],
        'Energy': ['RELIANCE.NS', 'BPCL.NS', 'ONGC.NS', 'GAIL.NS', 'IOC.NS'],
        'Infra': ['LT.NS', 'POWERGRID.NS', 'ADANIPORTS.NS'],
        'Real Estate': ['DLF.NS', 'MAHINDRALOG.NS'],
        'Telecom': ['BHARTIARTL.NS', 'IDEA.NS'],
    }
    
    @staticmethod
    def sector_momentum(sector_data: Dict[str, pd.DataFrame], period: int = 20) -> Dict[str, float]:
        """
        Calculate momentum for each sector
        
        Args:
            sector_data: {sector_name: [prices]}
            period: lookback period
        
        Returns:
            {sector_name: momentum_score}
        """
        momenta = {}
        
        for sector, prices in sector_data.items():
            if len(prices) > period:
                momentum = (prices.iloc[-1] - prices.iloc[-period-1]) / prices.iloc[-period-1]
                momenta[sector] = momentum * 100
            else:
                momenta[sector] = 0
        
        return momenta
    
    @staticmethod
    def sector_correlation(sector_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Calculate correlations between sectors
        
        Returns:
            Correlation matrix
        """
        prices = pd.DataFrame({
            sector: prices
            for sector, prices in sector_data.items()
        })
        
        returns = prices.pct_change()
        return returns.corr()
    
    @staticmethod
    def sector_rotation_signal(sector_momenta: Dict[str, float]) -> Dict[str, str]:
        """
        Identify sector rotation opportunities
        
        Returns:
            {sector: 'BUY' | 'SELL' | 'HOLD'}
        """
        avg_momentum = np.mean(list(sector_momenta.values()))
        
        signals = {}
        for sector, momentum in sector_momenta.items():
            if momentum > avg_momentum + 5:
                signals[sector] = 'BUY'
            elif momentum < avg_momentum - 5:
                signals[sector] = 'SELL'
            else:
                signals[sector] = 'HOLD'
        
        return signals


class FeatureEngineer:
    """
    Main feature engineering pipeline
    Combines all indicators into a feature matrix for ML models
    """
    
    def __init__(self):
        self.indicators = TechnicalIndicators()
        self.volume = VolumeAnalysis()
        self.sector = SectorAnalysis()
    
    def generate_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Generate complete feature set for a stock
        
        Args:
            data: DataFrame with OHLCV
        
        Returns:
            DataFrame with all features
        """
        features = data.copy()
        
        # Price-based features
        features['sma_20'] = self.indicators.moving_average(data['close'], 20)
        features['sma_50'] = self.indicators.moving_average(data['close'], 50)
        features['sma_200'] = self.indicators.moving_average(data['close'], 200)
        
        features['ema_12'] = self.indicators.exponential_moving_average(data['close'], 12)
        features['ema_26'] = self.indicators.exponential_moving_average(data['close'], 26)
        
        # Momentum indicators
        features['rsi_14'] = self.indicators.rsi(data['close'], 14)
        features['rsi_7'] = self.indicators.rsi(data['close'], 7)
        
        macd, signal, histogram = self.indicators.macd(data['close'])
        features['macd'] = macd
        features['macd_signal'] = signal
        features['macd_histogram'] = histogram
        
        k_percent, d_percent = self.indicators.stochastic(data['high'], data['low'], data['close'])
        features['stoch_k'] = k_percent
        features['stoch_d'] = d_percent
        
        # Volatility indicators
        upper, middle, lower = self.indicators.bollinger_bands(data['close'], 20, 2)
        features['bb_upper'] = upper
        features['bb_middle'] = middle
        features['bb_lower'] = lower
        
        # Calculate BB width as % of close
        features['bb_width'] = ((upper - lower) / middle * 100).fillna(0)
        
        features['atr_14'] = self.indicators.atr(data['high'], data['low'], data['close'], 14)
        features['adx_14'] = self.indicators.adx(data['high'], data['low'], data['close'], 14)
        
        # Volume features
        features['obv'] = self.indicators.obv(data['close'], data['volume'])
        features['vpt'] = self.indicators.vpt(data['close'], data['volume'])
        
        features['volume_sma'] = self.volume.volume_sma(data['volume'], 20)
        features['volume_ratio'] = self.volume.volume_ratio(data['volume'], 20)
        features['volume_spike'] = self.volume.volume_spike_score(data['volume'], 20)
        
        # Price movement features
        features['daily_return'] = data['close'].pct_change() * 100
        features['daily_volatility'] = features['daily_return'].rolling(20).std()
        
        features['high_low_range'] = (data['high'] - data['low']) / data['close'] * 100
        features['close_position'] = (data['close'] - data['low']) / (data['high'] - data['low'])
        
        # Trend features
        features['price_above_sma20'] = (data['close'] > features['sma_20']).astype(int)
        features['price_above_sma50'] = (data['close'] > features['sma_50']).astype(int)
        features['price_above_sma200'] = (data['close'] > features['sma_200']).astype(int)
        
        # SMA slopes
        features['sma20_slope'] = features['sma_20'].diff()
        features['sma50_slope'] = features['sma_50'].diff()
        
        # Multi-period returns
        for period in [1, 5, 10, 20]:
            features[f'return_{period}d'] = data['close'].pct_change(period) * 100
        
        return features
    
    def create_lagged_features(
        self,
        features: pd.DataFrame,
        lags: List[int] = [1, 2, 3, 5, 10]
    ) -> pd.DataFrame:
        """
        Create lagged features for time series modeling
        
        Args:
            features: Feature DataFrame
            lags: Number of lags to create
        
        Returns:
            DataFrame with lagged features
        """
        lagged = features.copy()
        
        # Select numeric columns (exclude date/time)
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        
        for lag in lags:
            for col in numeric_cols:
                lagged[f'{col}_lag{lag}'] = features[col].shift(lag)
        
        return lagged.dropna()
    
    def create_target_variable(
        self,
        data: pd.DataFrame,
        forecast_horizon: int = 5
    ) -> pd.Series:
        """
        Create target variable for supervised learning
        
        Args:
            data: Price DataFrame
            forecast_horizon: Days ahead to predict
        
        Returns:
            Series with labels: 1 (bullish), 0 (bearish), 0.5 (neutral)
        """
        future_return = data['close'].shift(-forecast_horizon).pct_change(forecast_horizon) * 100
        
        # Classify: >2% gain = bullish, <-2% loss = bearish
        target = pd.Series(0.5, index=data.index)  # Default neutral
        target[future_return > 2] = 1    # Bullish
        target[future_return < -2] = 0   # Bearish
        
        return target
    
    def remove_outliers_iqr(self, features: pd.DataFrame, iqr_multiplier: float = 1.5) -> pd.DataFrame:
        """
        Remove outliers using IQR method
        """
        numeric_cols = features.select_dtypes(include=[np.number]).columns
        
        filtered = features.copy()
        
        for col in numeric_cols:
            Q1 = filtered[col].quantile(0.25)
            Q3 = filtered[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - (iqr_multiplier * IQR)
            upper_bound = Q3 + (iqr_multiplier * IQR)
            
            filtered = filtered[
                (filtered[col] >= lower_bound) & (filtered[col] <= upper_bound)
            ]
        
        return filtered


# Example usage
if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/home/claude/backend')
    
    from core.data_pipeline import StockDataPipeline
    
    print("=== Feature Engineering Demo ===\n")
    
    # Fetch data
    pipeline = StockDataPipeline()
    data = pipeline.fetch_historical_data('RELIANCE.NS', period='6mo')
    
    if data is not None:
        # Generate features
        engineer = FeatureEngineer()
        features = engineer.generate_features(data)
        
        print("Generated Features:")
        print(features.tail())
        
        # Show available features
        print(f"\nTotal features: {len(features.columns)}")
        print(f"Columns: {list(features.columns)}")
        
        # Create target variable
        target = engineer.create_target_variable(data, forecast_horizon=5)
        print(f"\nTarget variable distribution:")
        print(f"Bullish (1): {(target == 1).sum()}")
        print(f"Neutral (0.5): {(target == 0.5).sum()}")
        print(f"Bearish (0): {(target == 0).sum()}")
